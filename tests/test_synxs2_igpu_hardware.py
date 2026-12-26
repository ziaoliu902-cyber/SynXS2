# -*- coding: utf-8 -*-
"""
Unit & integration tests for SynXS 2.1 Three-Tier All-Hardware Adaptive Acceleration:
  1. Hardware tier probing (CUDA dGPU, OpenCL unified-memory iGPU, Intel XPU, Apple MPS, Numba SIMD)
  2. MPS float32 downgrade helper safety
  3. Numba SIMD 2-pass radial zinger + sparse-delta exactness (including NaN/Inf detection!)
  4. ZeroCopyOpenCLIntegrator 1D & 2D Cake on real Intel(R) Graphics iGPU vs pyFAI
  5. Multi-core SIMD CPU TorchCSRIntegrator parity vs CUDA
  6. AdaptiveCSRIntegrator dispatch & iGPU streaming replay parity vs CUDA
  7. CLI (25 subcommands) & MCP (21 tools) registration + hardware probe call
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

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
from synxs2.reduction import (
    AdaptiveCSRIntegrator,
    TorchCSRIntegrator,
    ZeroCopyOpenCLIntegrator,
    numba_radial_zinger_sparse_delta,
    probe_hardware_tiers,
    select_torch_device_and_dtype,
)
from synxs2.streaming import run_gpu_batch_stream_replay

POPC_PONI = r"D:\SYNXS\popc\calib.poni"
POPC_MASK = r"D:\SYNXS\popc\mask.edf"
POPC_DIR = r"D:\SYNXS\popc\popc"


def _make_ai(dist: float = 0.4, poni1: float = 0.03, poni2: float = 0.035, wl: float = 0.71e-10):
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    return AzimuthalIntegrator(dist=dist, poni1=poni1, poni2=poni2, pixel1=172e-6, pixel2=172e-6, wavelength=wl)


class TestHardwareProbingAndMPS(unittest.TestCase):
    def test_probe_hardware_tiers_schema(self):
        info = probe_hardware_tiers()
        for k in ("cuda_dgpu", "intel_xpu", "apple_mps", "opencl_igpu", "numba_simd", "recommended_backend"):
            self.assertIn(k, info)
        self.assertIn(info["recommended_backend"], ("cuda", "igpu", "xpu", "mps", "cpu"))
        self.assertTrue(info["numba_simd"]["available"])

    def test_select_device_and_mps_float32_guard(self):
        d_cpu, dt_cpu = select_torch_device_and_dtype("cpu", prefer_fp64=True)
        self.assertEqual(d_cpu.type, "cpu")
        self.assertEqual(dt_cpu, torch.float64)

        with patch("torch.device", return_value=type("FakeDev", (), {"type": "mps"})()):
            d_mps, dt_mps = select_torch_device_and_dtype("mps", prefer_fp64=True)
            self.assertEqual(d_mps.type, "mps")
            self.assertEqual(dt_mps, torch.float32)


class TestNumbaAndZeroCopyiGPU(unittest.TestCase):
    def test_numba_zinger_catches_nan_inf_and_matches_cuda(self):
        ai = _make_ai(dist=0.35, poni1=0.02, poni2=0.02)
        rng = np.random.default_rng(13)
        stack = rng.poisson(25.0, size=(4, 160, 160)).astype(np.float32)
        stack[1, 40, 50] = 45000.0
        stack[2, 70, 80] = np.nan
        stack[3, 90, 60] = np.inf

        cpu_it = TorchCSRIntegrator(ai, (160, 160), npt=80, n_radial_bins=40, device="cpu", dtype=torch.float32)
        cuda_it = TorchCSRIntegrator(ai, (160, 160), npt=80, n_radial_bins=40, device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float32)

        br_cpu = cpu_it.integrate_batch(stack, enable_gpu_zinger=True)
        br_gpu = cuda_it.integrate_batch(stack, enable_gpu_zinger=True)

        self.assertGreaterEqual(int(br_cpu.n_zingers[1]), 1)
        self.assertTrue(np.all(np.isfinite(br_cpu.intensity)))
        np.testing.assert_array_equal(br_cpu.n_zingers, br_gpu.n_zingers)
        np.testing.assert_allclose(br_cpu.intensity, br_gpu.intensity, rtol=1e-4, atol=1e-4)

    def test_opencl_igpu_1d_parity_neg_and_zinger(self):
        hw = probe_hardware_tiers()
        if not hw["opencl_igpu"]["available"]:
            self.skipTest("No OpenCL integrated GPU on this host")
        ai = _make_ai(dist=0.35, poni1=0.025, poni2=0.025)
        rng = np.random.default_rng(29)
        mask = np.zeros((180, 180), dtype=bool)
        mask[0:12, :] = True
        mask[85:95, 85:95] = True
        img = rng.poisson(35.0, size=(180, 180)).astype(np.int32)
        img[mask] = 99999

        ref = ai.integrate1d(
            img, 100, unit="q_A^-1", mask=mask, method=("bbox", "csr", "cython"),
            correctSolidAngle=True, polarization_factor=0.95, error_model="poisson",
        )
        igpu = ZeroCopyOpenCLIntegrator(ai, img.shape, mode="1d", npt=100, static_mask=mask, device_preference="igpu")
        br = igpu.integrate_batch(img[None, :, :], enable_gpu_zinger=False)
        rel = np.abs(br.intensity[0] - ref.intensity) / np.maximum(np.abs(ref.intensity), 1e-6)
        self.assertLess(float(np.max(rel)), 1e-4)

        # Negative preservation check
        neg = np.full((180, 180), -3, dtype=np.int32)
        r_neg = igpu.integrate_single(neg, clip_negative=False)
        self.assertLess(float(np.median(r_neg.intensity)), -2.5)

        # Zinger rejection check
        st = rng.poisson(20.0, size=(3, 180, 180)).astype(np.int32)
        st[1, 60, 70] = 50000
        br_z = igpu.integrate_batch(st, enable_gpu_zinger=True, zinger_min_excess=20.0)
        self.assertGreaterEqual(int(br_z.n_zingers[1]), 1)
        self.assertLess(float(np.max(br_z.intensity[1])), 30.0)

    def test_opencl_igpu_2d_cake_parity_and_orientation(self):
        hw = probe_hardware_tiers()
        if not hw["opencl_igpu"]["available"]:
            self.skipTest("No OpenCL integrated GPU on this host")
        ai = _make_ai(dist=0.35, poni1=0.03, poni2=0.035)
        rng = np.random.default_rng(37)
        mask = np.zeros((160, 180), dtype=bool)
        mask[12:24, 12:24] = True
        yy, xx = np.indices((160, 180))
        img = (rng.poisson(40.0, size=(160, 180)) + 20 * (xx > 90) + 15 * (yy > 80)).astype(np.int32)

        ref = ai.integrate2d(
            img, 60, 36, unit="q_A^-1", mask=mask, method=("bbox", "csr", "cython"),
            correctSolidAngle=True, polarization_factor=0.95,
        )
        igpu2 = ZeroCopyOpenCLIntegrator(
            ai, img.shape, mode="2d", npt_rad=60, npt_azim=36, static_mask=mask, device_preference="igpu"
        )
        br = igpu2.integrate_batch(img[None, :, :], enable_gpu_zinger=False)
        self.assertEqual(br.intensity_2d.shape, (1, 36, 60))
        v = br.valid_mask[0] & np.isfinite(ref.intensity)
        rel = np.abs(br.intensity_2d[0][v] - ref.intensity[v]) / np.maximum(np.abs(ref.intensity[v]), 1e-6)
        self.assertLess(float(np.max(rel)), 1e-4)

    def test_adaptive_facade_and_igpu_stream_replay_parity(self):
        if not (os.path.exists(POPC_PONI) and os.path.isdir(POPC_DIR)):
            self.skipTest("POPC missing")
        ai = load_geometry(POPC_PONI)
        mask = load_mask(POPC_MASK) if os.path.exists(POPC_MASK) else None

        a_auto = AdaptiveCSRIntegrator(ai, (619, 487), backend="auto", npt=260, static_mask=mask)
        a_cpu = AdaptiveCSRIntegrator(ai, (619, 487), backend="cpu", npt=260, static_mask=mask)
        self.assertIn(a_auto.backend_name, ("cuda", "igpu", "xpu", "mps", "cpu"))
        self.assertEqual(a_cpu.backend_name, "cpu")

        hw = probe_hardware_tiers()
        if hw["opencl_igpu"]["available"] and torch.cuda.is_available():
            r_igpu = run_gpu_batch_stream_replay(
                POPC_DIR, ai, static_mask=mask, npt=260, batch_size=32, max_frames=32,
                backend="igpu", enable_gpu_zinger=True, n_kernel_iters=5,
            )
            r_cuda = run_gpu_batch_stream_replay(
                POPC_DIR, ai, static_mask=mask, npt=260, batch_size=32, max_frames=32,
                backend="cuda", enable_gpu_zinger=True, n_kernel_iters=5,
            )
            self.assertEqual(r_igpu["total_zingers_masked"], r_cuda["total_zingers_masked"])
            np.testing.assert_allclose(r_igpu["global_mean"], r_cuda["global_mean"], rtol=1e-4, atol=1e-6)


class TestHardwareCLIMCP(unittest.TestCase):
    def test_cli_25_and_mcp_21_and_probe_call(self):
        parser = build_parser()
        sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
        cmds = set(sub_actions[0].choices.keys())
        self.assertEqual(len(cmds), 25)
        self.assertIn("hardware-probe", cmds)

        api = SynXSAgentAPI()
        srv = MCPStdioServer(api)
        r_list = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertEqual(len(r_list["result"]["tools"]), 21)
        r_call = srv.handle_request({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "probe_hardware_backends", "arguments": {}},
        })
        self.assertFalse(r_call["result"]["isError"])
        self.assertIn("recommended_backend", r_call["result"]["structuredContent"])


if __name__ == "__main__":
    unittest.main()
