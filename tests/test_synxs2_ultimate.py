# -*- coding: utf-8 -*-
"""
Unit & integration tests for SynXS 2.1 Ultimate Performance & Physics Upgrades:
  1. TorchCSRIntegrator sparse-delta zinger denominator exact equality & tensor zero-copy API
  2. TorchCake2DIntegrator 2D polar cake parity vs pyFAI.integrate2d & 2D zinger rejection
  3. Double-buffered pinned raw-TIFF replay & multi-detector HDF5 benchmark
  4. GPUInVRAMPhysicsStreamer zero-copy SAXS Guinier/Porod & WAXS 2D stress/Herman f_H
  5. DualScalePhysicalMCR (linear-q size + log-q microstrain + amorphous halo + baseline)
  6. CLI (24 subcommands) & MCP (20 tools) registration + JSON-RPC call check
"""

from __future__ import annotations

import glob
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
from synxs2.reciprocal import cubic_xec_factor
from synxs2.reduction import TorchCake2DIntegrator, TorchCSRIntegrator
from synxs2.saxs_models import sphere_form_factor
from synxs2.streaming import (
    GPUInVRAMPhysicsStreamer,
    run_gpu_batch_stream_replay,
    run_gpu_hdf5_multidetector_benchmark,
)
from synxs2.unmixing import DualScalePhysicalMCR

POPC_PONI = r"D:\SYNXS\popc\calib.poni"
POPC_MASK = r"D:\SYNXS\popc\mask.edf"
POPC_DIR = r"D:\SYNXS\popc\popc"
P07_PONI = r"D:\operando_test\p07_pd_si\calibration\calibration\CeO2_PyFAI_calibration.poni"
P07_MASK = r"D:\operando_test\p07_pd_si\calibration\calibration\mask_exp.edf"
P07_H5_410 = r"D:\operando_test\p07_pd_si\raw_data\raw_data\Pilatus\f_03_p1_dkf_410_m_1_00006\f_03_p1_dkf_410_m_1_00006_00001.h5"


def _make_ai(dist: float = 0.45, poni1: float = 0.04, poni2: float = 0.04, wl: float = 0.71e-10):
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    return AzimuthalIntegrator(dist=dist, poni1=poni1, poni2=poni2, pixel1=172e-6, pixel2=172e-6, wavelength=wl)


class TestSparseDeltaAndCake2DGPU(unittest.TestCase):
    def test_sparse_delta_zinger_matches_dense_exact_f64(self):
        ai = _make_ai(dist=0.35, poni1=0.02, poni2=0.02)
        rng = np.random.default_rng(101)
        stack = rng.poisson(25.0, size=(6, 160, 160)).astype(np.float64)
        # Inject multiple extreme zingers in different frames
        stack[0, 30, 40] = 50000.0
        stack[2, 90, 95] = 60000.0
        stack[2, 91, 95] = 55000.0
        stack[5, 130, 60] = 75000.0

        integ = TorchCSRIntegrator(ai, (160, 160), npt=90, n_radial_bins=40, dtype=torch.float64)
        br_sparse = integ.integrate_batch(stack, enable_gpu_zinger=True, force_dense_den=False)
        br_dense = integ.integrate_batch(stack, enable_gpu_zinger=True, force_dense_den=True)

        np.testing.assert_array_equal(br_sparse.n_zingers, br_dense.n_zingers)
        self.assertGreaterEqual(int(np.sum(br_sparse.n_zingers)), 4)
        max_diff_i = float(np.max(np.abs(br_sparse.intensity - br_dense.intensity)))
        max_diff_s = float(np.max(np.abs(br_sparse.sigma_i - br_dense.sigma_i)))
        self.assertLess(max_diff_i, 1e-12)
        self.assertLess(max_diff_s, 1e-12)

    def test_tensor_input_zero_copy_api(self):
        ai = _make_ai()
        img = np.random.default_rng(11).integers(1, 50, size=(4, 140, 140), dtype=np.int32)
        integ = TorchCSRIntegrator(ai, (140, 140), npt=60, dtype=torch.float32)
        t_in = torch.from_numpy(img).to(integ.device)
        out = integ.integrate_batch_tensors(t_in, enable_gpu_zinger=False)
        self.assertEqual(out["intensity"].device.type, integ.device.type)
        self.assertEqual(tuple(out["intensity"].shape), (4, 60))
        self.assertEqual(int(out["q"].numel()), 60)

    def test_cake2d_gpu_parity_and_orientation_vs_pyfai(self):
        ai = _make_ai(dist=0.35, poni1=0.03, poni2=0.035)
        rng = np.random.default_rng(17)
        mask = np.zeros((160, 180), dtype=bool)
        mask[10:25, 10:25] = True
        mask[:, 88:92] = True
        # Anisotropic image so wrong transpose fails unmistakably
        yy, xx = np.indices((160, 180))
        img = (rng.poisson(40.0, size=(160, 180)).astype(np.float64)
               + 20.0 * (xx > 90).astype(np.float64)
               + 15.0 * (yy > 80).astype(np.float64))
        ref = ai.integrate2d(
            img, 60, 36, unit="q_A^-1", mask=mask, method=("bbox", "csr", "cython"),
            correctSolidAngle=True, polarization_factor=0.95,
        )
        c2d = TorchCake2DIntegrator(
            ai, img.shape, npt_rad=60, npt_azim=36, static_mask=mask,
            polarization_factor=0.95, correct_solid_angle=True, dtype=torch.float32,
        )
        br = c2d.integrate_batch(img[None, :, :], enable_gpu_zinger=False)
        self.assertEqual(br.intensity_2d.shape, (1, 36, 60))
        valid = br.valid_mask[0] & np.isfinite(ref.intensity)
        rel = np.abs(br.intensity_2d[0][valid] - ref.intensity[valid]) / np.maximum(np.abs(ref.intensity[valid]), 1e-6)
        self.assertLess(float(np.max(rel)), 1e-4)

    def test_cake2d_preserves_negative_and_rejects_zingers(self):
        ai = _make_ai(dist=0.35, poni1=0.02, poni2=0.02)
        c2d = TorchCake2DIntegrator(ai, (150, 150), npt_rad=40, npt_azim=24, dtype=torch.float32)
        neg = np.full((150, 150), -3.0, dtype=np.float32)
        ck = c2d.integrate_single_cake(neg, clip_negative=False)
        valid = ck.intensity_2d != 0.0
        self.assertLess(float(np.median(ck.intensity_2d[valid])), -2.5)

        rng = np.random.default_rng(29)
        stack = rng.poisson(20.0, size=(3, 150, 150)).astype(np.float32)
        stack[1, 60, 75] = 45000.0
        br_c = c2d.integrate_batch(stack, enable_gpu_zinger=True, zinger_min_excess=20.0)
        self.assertGreaterEqual(int(br_c.n_zingers[1]), 1)
        self.assertLess(float(np.max(br_c.intensity_2d[1])), 60.0)


class TestAsyncStreamingAndInVRAMInversion(unittest.TestCase):
    def test_double_buffer_raw_tiff_replay_real_popc(self):
        if not (os.path.exists(POPC_PONI) and os.path.isdir(POPC_DIR)):
            self.skipTest("POPC missing")
        ai = load_geometry(POPC_PONI)
        mask = load_mask(POPC_MASK) if os.path.exists(POPC_MASK) else None
        r_pin = run_gpu_batch_stream_replay(
            POPC_DIR, ai, static_mask=mask, npt=260, batch_size=32, io_workers=4,
            max_frames=64, use_pinned_double_buffer=True, n_kernel_iters=8,
        )
        r_std = run_gpu_batch_stream_replay(
            POPC_DIR, ai, static_mask=mask, npt=260, batch_size=32, io_workers=4,
            max_frames=64, use_pinned_double_buffer=False, n_kernel_iters=8,
        )
        self.assertEqual(r_pin["n_files"], 64)
        self.assertEqual(r_pin["total_zingers_masked"], r_std["total_zingers_masked"])
        np.testing.assert_allclose(r_pin["global_mean"], r_std["global_mean"], rtol=1e-5, atol=1e-7)

    def test_hdf5_multidetector_benchmark_p07_smoke(self):
        if not (os.path.exists(P07_PONI) and os.path.exists(P07_H5_410)):
            self.skipTest("P07 dataset missing")
        ai = load_geometry(P07_PONI)
        mask = load_mask(P07_MASK) if os.path.exists(P07_MASK) else None
        res = run_gpu_hdf5_multidetector_benchmark(
            [P07_H5_410], ai, static_mask=mask, npt_1d=320, npt_rad_2d=180, npt_azim_2d=90,
            batch_size=13, n_kernel_iters=5, max_h5_files=1,
        )
        self.assertEqual(res["total_frames"], 13)
        self.assertGreater(res["gpu_1d_kernel_fps"], 10.0)
        self.assertGreater(res["gpu_2d_kernel_fps"], 10.0)

    def test_invram_saxs_guinier_rg_recovery(self):
        ai = _make_ai(dist=1.0, poni1=0.025, poni2=0.025, wl=0.71e-10)
        tth = ai.twoThetaArray((240, 240))
        q_img = 4.0 * np.pi * np.sin(0.5 * tth) / 0.71
        R_true = 40.0
        Rg_true = R_true * np.sqrt(3.0 / 5.0)
        # Apply SA * Pol so integrated intensity equals exact sphere form factor
        norm = ai.solidAngleArray((240, 240)) * ai.polarization((240, 240), 0.95)
        img = (sphere_form_factor(q_img, scale=500.0, radius=R_true) * norm).astype(np.float32)
        stack = np.stack([img, img * 1.1], axis=0)

        csr1d = TorchCSRIntegrator(ai, (240, 240), npt=200, polarization_factor=0.95, correct_solid_angle=True)
        streamer = GPUInVRAMPhysicsStreamer(csr_1d=csr1d)
        res = streamer.stream_saxs_batch(stack, q_guinier=(0.012, 0.038), enable_gpu_zinger=False)
        self.assertEqual(res.n_frames, 2)
        self.assertAlmostEqual(float(res.rg[0]), Rg_true, delta=Rg_true * 0.05)
        self.assertGreater(float(res.guinier_r2[0]), 0.99)
        self.assertGreater(float(res.porod_invariant[0]), 0.0)

    def test_invram_waxs_2d_harmonic_stress_and_hermans(self):
        ai = _make_ai(dist=0.18, poni1=0.022, poni2=0.022, wl=0.168746e-10)
        # Build synthetic 2D detector image directly from geometry arrays
        tth = ai.twoThetaArray((260, 260))
        chi = ai.chiArray((260, 260))
        q_arr = 4.0 * np.pi * np.sin(0.5 * tth) / 0.168746
        q111, q200 = 2.796, 3.229
        u111 = cubic_xec_factor((1, 1, 1), 2.8)
        u200 = cubic_xec_factor((2, 0, 0), 2.8)
        b1c_t, b1s_t = 0.008, -0.005
        e2c_t, e2s_t = 0.0022, -0.0010
        c3_111 = np.cos(2.0 * np.arcsin(q111 * 0.168746 / (4.0 * np.pi))) ** 3
        c3_200 = np.cos(2.0 * np.arcsin(q200 * 0.168746 / (4.0 * np.pi))) ** 3
        p111 = q111 + c3_111 * (b1c_t * np.cos(chi) + b1s_t * np.sin(chi)) - q111 * u111 * (e2c_t * np.cos(2 * chi) + e2s_t * np.sin(2 * chi))
        p200 = q200 + c3_200 * (b1c_t * np.cos(chi) + b1s_t * np.sin(chi)) - q200 * u200 * (e2c_t * np.cos(2 * chi) + e2s_t * np.sin(2 * chi))
        # Add texture modulation on (111) so Herman f_H > 0
        tex = 1.0 + 0.5 * (np.cos(chi) ** 2)
        norm = ai.solidAngleArray((260, 260)) * ai.polarization((260, 260), 0.95)
        sig = (
            150.0 * tex * np.exp(-0.5 * ((q_arr - p111) / 0.03) ** 2)
            + 90.0 * np.exp(-0.5 * ((q_arr - p200) / 0.032) ** 2)
            + 6.0
        )
        rng = np.random.default_rng(41)
        imgs = np.stack([(sig + rng.normal(0.0, 0.5, sig.shape)) * norm for _ in range(3)], axis=0).astype(np.float32)

        c2d = TorchCake2DIntegrator(
            ai, (260, 260), npt_rad=320, npt_azim=180, radial_range=(2.5, 3.55),
            polarization_factor=0.95, correct_solid_angle=True,
        )
        streamer = GPUInVRAMPhysicsStreamer(cake_2d=c2d)
        res = streamer.stream_waxs_2d_stress_batch(
            imgs, ring_targets=[q111, q200], hkl_list=[(1, 1, 1), (2, 0, 0)],
            half_window=0.14, sector_group=3, zener_anisotropy=2.8, enable_gpu_zinger=False,
        )
        self.assertGreater(float(np.median(res.r2_harmonic_m12)), 0.95)
        self.assertLess(float(np.median(res.r2_naive_m2)), float(np.median(res.r2_harmonic_m12)) - 0.30)
        pref = 2.0 * 121.0 * 1000.0 / (1.0 + 0.39)
        ds_true = pref * np.hypot(e2c_t, e2s_t)
        self.assertAlmostEqual(float(np.median(res.delta_sigma_purified_mpa)), ds_true, delta=ds_true * 0.15)
        self.assertGreater(float(np.median(res.hermans_fH)), 0.0)


class TestDualScalePhysicalMCR(unittest.TestCase):
    def test_dual_scale_recovers_halo_baseline_and_broadening(self):
        rng = np.random.default_rng(53)
        T, Nq = 14, 240
        q = np.linspace(2.2, 4.8, Nq)
        halo_true = 1.2 * np.exp(-0.5 * ((q - 2.95) / 0.42) ** 2)
        c_halo = np.linspace(1.0, 0.25, T)
        c_cryst = np.linspace(0.25, 1.0, T)
        b_true = np.full(T, 0.35)
        b_true[10] = 0.95  # sudden remelt baseline jump!
        sig_q_t = np.linspace(0.055, 0.018, T)
        eps_t = np.linspace(0.0, 0.012, T)

        Y = np.zeros((T, Nq))
        for t in range(T):
            p1 = 2.80 / (1.0 + eps_t[t])
            p2 = 3.23 / (1.0 + eps_t[t])
            cryst = (0.14 / sig_q_t[t]) * np.exp(-0.5 * ((q - p1) / sig_q_t[t]) ** 2) + (0.08 / sig_q_t[t]) * np.exp(-0.5 * ((q - p2) / sig_q_t[t]) ** 2)
            Y[t] = b_true[t] + c_halo[t] * halo_true + c_cryst[t] * cryst
        Y = np.maximum(Y + rng.normal(0.0, 0.015, size=Y.shape), 1e-6)

        res = DualScalePhysicalMCR(
            n_cryst_components=1, include_amorphous_halo=True, include_baseline=True,
            n_adam=350, n_lbfgs=80, device="auto",
        ).fit(q, Y)
        self.assertGreater(res.r2, 0.995)
        self.assertIsNotNone(res.amorphous_halo_q)
        # Frame 10 baseline jump must be captured
        self.assertGreater(res.baseline_b[10], res.baseline_b[5] + 0.35)
        # Blind peak width must correlate strongly with true broadening
        corr = float(np.corrcoef(res.blind_dominant_fwhm_q, sig_q_t)[0, 1])
        self.assertGreater(corr, 0.92)


class TestUltimateCLIMCP(unittest.TestCase):
    def test_cli_25_and_mcp_21_registered(self):
        parser = build_parser()
        sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
        cmds = set(sub_actions[0].choices.keys())
        self.assertEqual(len(cmds), 25)
        self.assertIn("unmix-dualscale", cmds)
        self.assertIn("gpu-invram-stream", cmds)
        self.assertIn("hardware-probe", cmds)
        api = SynXSAgentAPI()
        srv = MCPStdioServer(api)
        r = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        names = {t["name"] for t in r["result"]["tools"]}
        self.assertEqual(len(names), 21)
        self.assertIn("run_dual_scale_mcr", names)
        self.assertIn("gpu_invram_physics_stream", names)
        self.assertIn("probe_hardware_backends", names)


if __name__ == "__main__":
    unittest.main()
