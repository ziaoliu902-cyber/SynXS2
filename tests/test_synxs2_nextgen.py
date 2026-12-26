# -*- coding: utf-8 -*-
"""
Unit & integration tests for the 3 next-generation SynXS 2.1 breakthroughs:
  1. ScaleSpaceWarpedMCR (shift + Fourier broadening + mechanistic ODE reaction networks)
  2. Multi-ring Harmonic (m=0,1,2) sample-wobble vs XEC-anisotropic stress decoupling
  3. TorchCSRIntegrator (CUDA sparse-CSR kHz integrator with exact pyFAI parity)
"""

from __future__ import annotations

import os
import sys
import unittest

os.environ["PYFAI_OPENCL"] = "False"

import numpy as np
import pyFAI
import torch

pyFAI.use_opencl = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from synxs2.agent_api import MCPStdioServer, SynXSAgentAPI
from synxs2.cli import build_parser
from synxs2.io import load_geometry, load_mask
from synxs2.reciprocal import (
    cubic_xec_factor,
    decouple_harmonic_wobble_and_stress,
    reintegrate_cake_wobble_corrected,
)
from synxs2.reduction import Cake2DResult, TorchCSRIntegrator
from synxs2.streaming import run_gpu_batch_stream_replay
from synxs2.unmixing import (
    ScaleSpaceWarpedMCR,
    WarpedDifferentiableMCR,
    solve_kinetic_ode_network,
)

POPC_PONI = r"D:\SYNXS\popc\calib.poni"
POPC_MASK = r"D:\SYNXS\popc\mask.edf"
POPC_DIR = r"D:\SYNXS\popc\popc"


def _make_ai(dist: float = 0.5, poni1: float = 0.05, poni2: float = 0.05, wl: float = 0.71e-10):
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    return AzimuthalIntegrator(dist=dist, poni1=poni1, poni2=poni2, pixel1=172e-6, pixel2=172e-6, wavelength=wl)


class TestGPUCSRIntegrator(unittest.TestCase):
    def test_float64_exact_parity_with_pyfai(self):
        ai = _make_ai()
        img = np.random.default_rng(3).poisson(35.0, size=(200, 220)).astype(np.float64)
        ref = ai.integrate1d(
            img, 120, unit="q_A^-1", method=("bbox", "csr", "cython"),
            correctSolidAngle=True, polarization_factor=0.95, error_model="poisson",
        )
        integ = TorchCSRIntegrator(ai, img.shape, npt=120, polarization_factor=0.95, correct_solid_angle=True, dtype=torch.float64)
        br = integ.integrate_batch(img[None, :, :], enable_gpu_zinger=False)
        rel_i = np.max(np.abs(br.intensity[0] - ref.intensity) / np.maximum(np.abs(ref.intensity), 1e-12))
        rel_s = np.max(np.abs(br.sigma_i[0] - ref.sigma) / np.maximum(np.abs(ref.sigma), 1e-12))
        self.assertLess(rel_i, 1e-6)
        self.assertLess(rel_s, 1e-6)

    def test_float32_parity_and_static_mask(self):
        ai = _make_ai()
        rng = np.random.default_rng(5)
        mask = np.zeros((180, 180), dtype=bool)
        mask[0:15, :] = True
        mask[80:95, 80:95] = True
        img = rng.poisson(30.0, size=(180, 180)).astype(np.float32)
        img[mask] = 99999.0  # must be ignored by static mask
        ref = ai.integrate1d(
            img, 100, unit="q_A^-1", mask=mask, method=("bbox", "csr", "cython"),
            correctSolidAngle=True, polarization_factor=0.95, error_model="poisson",
        )
        integ = TorchCSRIntegrator(ai, img.shape, npt=100, static_mask=mask, dtype=torch.float32)
        res = integ.integrate_single(img, source_name="masked_test")
        rel_i = np.max(np.abs(res.intensity - ref.intensity) / np.maximum(np.abs(ref.intensity), 1e-12))
        self.assertLess(rel_i, 1e-4)
        self.assertEqual(res.metadata["mask_status"], "applied")

    def test_gpu_batch_radial_zinger_rejection(self):
        ai = _make_ai(dist=0.35, poni1=0.02, poni2=0.02)
        rng = np.random.default_rng(7)
        stack = rng.poisson(20.0, size=(4, 160, 160)).astype(np.float32)
        stack[1, 50, 70] = 50000.0
        stack[3, 120, 40] = 45000.0
        integ = TorchCSRIntegrator(ai, (160, 160), npt=80, n_radial_bins=40, dtype=torch.float32)
        br_clean = integ.integrate_batch(stack, enable_gpu_zinger=True, zinger_sigma_thresh=5.5, zinger_min_excess=20.0)
        br_raw = integ.integrate_batch(stack, enable_gpu_zinger=False)
        self.assertGreaterEqual(int(br_clean.n_zingers[1]), 1)
        self.assertGreaterEqual(int(br_clean.n_zingers[3]), 1)
        self.assertLess(float(np.max(br_clean.intensity[1])), 25.0)
        self.assertLess(float(np.max(br_clean.intensity[1])), float(np.max(br_raw.intensity[1])) * 0.30)

    def test_gpu_integrator_preserves_negative_values(self):
        ai = _make_ai()
        img = np.full((100, 100), -2.5, dtype=np.float32)
        integ = TorchCSRIntegrator(ai, (100, 100), npt=40, dtype=torch.float32)
        res_unclipped = integ.integrate_single(img, clip_negative=False)
        res_clipped = integ.integrate_single(img, clip_negative=True)
        self.assertLess(float(np.median(res_unclipped.intensity)), -2.0)
        self.assertGreaterEqual(float(np.min(res_clipped.intensity)), 0.0)

    def test_gpu_kernel_fps_and_real_popc_subset(self):
        if not (os.path.exists(POPC_PONI) and os.path.isdir(POPC_DIR)):
            self.skipTest("POPC missing")
        ai = load_geometry(POPC_PONI)
        mask = load_mask(POPC_MASK) if os.path.exists(POPC_MASK) else None
        rep = run_gpu_batch_stream_replay(
            POPC_DIR, ai, static_mask=mask, npt=260, batch_size=32, io_workers=4, max_frames=32, n_kernel_iters=10
        )
        self.assertEqual(rep["n_files"], 32)
        self.assertGreater(rep["end_to_end_fps"], 10.0)
        self.assertGreater(rep["gpu_kernel_fps"], 100.0)

    def test_gpu_shape_mismatch_raises(self):
        ai = _make_ai()
        integ = TorchCSRIntegrator(ai, (100, 100), npt=40)
        with self.assertRaises(ValueError):
            integ.integrate_batch(np.ones((2, 80, 80), dtype=np.float32))


class TestScaleSpaceWarpedMCR(unittest.TestCase):
    def test_ode_network_probability_conservation(self):
        t = torch.linspace(0.0, 1.0, 25, dtype=torch.float64)
        for net, rates in [
            ("sequential_ABC", torch.tensor([3.0, 1.5], dtype=torch.float64)),
            ("reversible_ABC", torch.tensor([3.0, 0.8, 1.2], dtype=torch.float64)),
            ("parallel_ABC", torch.tensor([2.0, 1.0], dtype=torch.float64)),
        ]:
            C = solve_kinetic_ode_network(t, net, rates)
            self.assertEqual(C.shape, (25, 3))
            np.testing.assert_allclose(C.sum(dim=1).numpy(), np.ones(25), atol=1e-10)
            self.assertGreaterEqual(float(C.min()), 0.0)

    def test_ode_network_invalid_raises(self):
        with self.assertRaises(ValueError):
            solve_kinetic_ode_network(torch.linspace(0, 1, 5), "unknown_net", torch.tensor([1.0, 1.0]))

    def test_scale_space_beats_shift_only_under_broadening(self):
        rng = np.random.default_rng(19)
        T, Nq = 14, 220
        q = np.linspace(2.2, 4.8, Nq)
        u = np.log(q)
        # Single phase undergoing continuous grain growth (peak narrows by ~3x) + strain shift
        sig_t = np.linspace(0.032, 0.011, T)
        eps_t = np.linspace(0.0, 0.018, T)
        Y = np.zeros((T, Nq))
        for t in range(T):
            u1 = np.log(2.80 / (1.0 + eps_t[t]))
            u2 = np.log(3.23 / (1.0 + eps_t[t]))
            Y[t] = (
                (0.02 / sig_t[t]) * np.exp(-0.5 * ((u - u1) / sig_t[t]) ** 2)
                + (0.01 / sig_t[t]) * np.exp(-0.5 * ((u - u2) / sig_t[t]) ** 2)
                + 0.05
            )
        Y += rng.normal(0.0, 0.01, size=Y.shape)
        w_shift = WarpedDifferentiableMCR(n_components=1, n_adam=180, n_lbfgs=40, device="auto").fit(q, np.maximum(Y, 1e-6))
        w_scale = ScaleSpaceWarpedMCR(n_components=1, enable_broadening=True, n_adam=260, n_lbfgs=60, device="auto").fit(q, np.maximum(Y, 1e-6))
        self.assertGreater(w_scale.r2, w_shift.r2 + 0.01)
        self.assertGreater(w_scale.r2, 0.992)
        # Broadening must decrease over time as grains coarsen
        self.assertGreater(w_scale.broadening_sigma_u[0, 0], w_scale.broadening_sigma_u[-1, 0])

    def test_k3_sequential_ode_breaks_rotational_ambiguity(self):
        rng = np.random.default_rng(23)
        T, Nq = 20, 200
        q = np.linspace(1.5, 4.5, Nq)
        t = np.linspace(0.0, 40.0, T)
        k1_true, k2_true = 0.09, 0.045
        t_norm = torch.tensor(t / 40.0, dtype=torch.float64)
        C_true = solve_kinetic_ode_network(t_norm, "sequential_ABC", torch.tensor([k1_true * 40.0, k2_true * 40.0], dtype=torch.float64)).numpy()
        S_true = np.vstack([
            np.exp(-0.5 * ((q - 2.1) / 0.14) ** 2) + 0.4 * np.exp(-0.5 * ((q - 3.0) / 0.16) ** 2),
            np.exp(-0.5 * ((q - 2.6) / 0.14) ** 2) + 0.5 * np.exp(-0.5 * ((q - 3.5) / 0.16) ** 2),
            np.exp(-0.5 * ((q - 3.2) / 0.14) ** 2) + 0.4 * np.exp(-0.5 * ((q - 4.0) / 0.16) ** 2),
        ]) + 0.04
        Y = C_true @ S_true + rng.normal(0.0, 0.008, size=(T, Nq))
        res = ScaleSpaceWarpedMCR(
            n_components=3, enable_broadening=False, kinetic_network="sequential_ABC",
            hard_kinetics=True, n_adam=320, n_lbfgs=60, device="auto",
        ).fit(q, np.maximum(Y, 1e-6), t_coords=t)
        self.assertGreater(res.r2, 0.995)
        self.assertAlmostEqual(float(np.max(res.concentrations_C[:, 1])), float(np.max(C_true[:, 1])), delta=0.05)
        self.assertAlmostEqual(res.kinetic_params["k1"], k1_true, delta=0.015)
        self.assertAlmostEqual(res.kinetic_params["k2"], k2_true, delta=0.015)

    def test_ode_wrong_k_raises(self):
        q = np.linspace(1.0, 3.0, 50)
        Y = np.ones((5, 50))
        with self.assertRaises(ValueError):
            ScaleSpaceWarpedMCR(n_components=2, kinetic_network="sequential_ABC").fit(q, Y)


class TestHarmonicWobbleStress(unittest.TestCase):
    def test_cubic_xec_factor_anisotropy_ordering(self):
        u_iso = cubic_xec_factor((2, 0, 0), zener_anisotropy=1.0)
        self.assertAlmostEqual(u_iso, 1.0, places=6)
        u_200 = cubic_xec_factor((2, 0, 0), zener_anisotropy=2.8)
        u_111 = cubic_xec_factor((1, 1, 1), zener_anisotropy=2.8)
        self.assertGreater(u_200, u_111)  # Pd [200] is elastically softer than [111]

    def test_decouple_multiring_wobble_and_stress_recovery(self):
        q = np.linspace(2.5, 3.55, 420)
        chi = np.linspace(-180.0, 180.0, 180, endpoint=False)
        chi_rad = np.radians(chi)
        q111, q200 = 2.796, 3.229
        u111 = cubic_xec_factor((1, 1, 1), 2.8)
        u200 = cubic_xec_factor((2, 0, 0), 2.8)
        # Inject HUGE m=1 wobble (0.010 A^-1) + subtle true m=2 stress (e2c=0.0020, e2s=-0.0010)
        b1c_t, b1s_t = 0.008, -0.006
        e2c_t, e2s_t = 0.0020, -0.0010
        wl = 0.168746
        c3_111 = np.cos(2.0 * np.arcsin(q111 * wl / (4.0 * np.pi))) ** 3
        c3_200 = np.cos(2.0 * np.arcsin(q200 * wl / (4.0 * np.pi))) ** 3
        p111 = q111 + c3_111 * (b1c_t * np.cos(chi_rad) + b1s_t * np.sin(chi_rad)) - q111 * u111 * (e2c_t * np.cos(2 * chi_rad) + e2s_t * np.sin(2 * chi_rad))
        p200 = q200 + c3_200 * (b1c_t * np.cos(chi_rad) + b1s_t * np.sin(chi_rad)) - q200 * u200 * (e2c_t * np.cos(2 * chi_rad) + e2s_t * np.sin(2 * chi_rad))

        I2d = (
            120.0 * np.exp(-0.5 * ((q[None, :] - p111[:, None]) / 0.022) ** 2)
            + 80.0 * np.exp(-0.5 * ((q[None, :] - p200[:, None]) / 0.024) ** 2)
            + 5.0
            + np.random.default_rng(31).normal(0.0, 0.4, size=(chi.size, q.size))
        )
        cake = Cake2DResult(q=q, chi_deg=chi, intensity_2d=I2d, unit="q_A^-1", mask_status="none")
        res = decouple_harmonic_wobble_and_stress(
            cake, ring_targets=[q111, q200], hkl_list=[(1, 1, 1), (2, 0, 0)],
            dist_m=0.5, wavelength_A=wl, zener_anisotropy=2.8, sector_group=3,
        )
        self.assertGreater(res.r2_harmonic_m12, 0.99)
        self.assertLess(res.r2_naive_m2, 0.55)
        self.assertAlmostEqual(res.b1c, b1c_t, delta=5e-4)
        self.assertAlmostEqual(res.b1s, b1s_t, delta=5e-4)
        self.assertAlmostEqual(res.e2c, e2c_t, delta=3e-4)
        self.assertAlmostEqual(res.e2s, e2s_t, delta=3e-4)
        self.assertIsNotNone(res.wobble_offset_um)

        # Verify calibrant_e2 subtraction zeroes out the instrumental m=2 baseline
        res_zero = decouple_harmonic_wobble_and_stress(
            cake, ring_targets=[q111, q200], hkl_list=[(1, 1, 1), (2, 0, 0)],
            dist_m=0.5, wavelength_A=wl, zener_anisotropy=2.8, sector_group=3,
            calibrant_e2=(res.e2c, res.e2s),
        )
        self.assertAlmostEqual(res_zero.delta_sigma_purified_mpa, 0.0, places=6)
        self.assertAlmostEqual(res_zero.r2_harmonic_m12, res.r2_harmonic_m12, places=6)

        # Verify wobble-corrected 1D re-integration sharpens peak (higher peak max!)
        reint = reintegrate_cake_wobble_corrected(cake, res, wavelength_A=wl)
        self.assertGreater(float(np.nanmax(reint["I_corrected_1d"])), float(np.nanmax(reint["I_raw_1d"])))

    def test_empty_ring_targets_raises(self):
        cake = Cake2DResult(q=np.linspace(1, 3, 20), chi_deg=np.linspace(-180, 180, 20), intensity_2d=np.ones((20, 20)), unit="q_A^-1", mask_status="none")
        with self.assertRaises(ValueError):
            decouple_harmonic_wobble_and_stress(cake, ring_targets=[])


class TestNextGenCLIMCP(unittest.TestCase):
    def test_cli_25_and_mcp_21_registered(self):
        parser = build_parser()
        sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
        self.assertEqual(len(sub_actions[0].choices), 25)
        api = SynXSAgentAPI()
        srv = MCPStdioServer(api)
        r = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertEqual(len(r["result"]["tools"]), 21)


if __name__ == "__main__":
    unittest.main()
