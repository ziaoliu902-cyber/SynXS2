# -*- coding: utf-8 -*-
"""
5-Detector Real Synchrotron Scaling Benchmark (`benchmarks/run_five_detectors.py`).

Spans 0.30 MP -> 1.02 MP -> 2.48 MP -> 4.49 MP -> 6.22 MP using real area-detector
frames from POPC Pilatus 300k, ESRF silx/pyFAI reference archive (Pilatus 1M,
Eiger 4M, Pilatus 6M), and DESY PETRA III P07 (Pilatus CdTe 2M).
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

os.environ["PYFAI_OPENCL"] = "False"

import numpy as np
import pyFAI
import torch

pyFAI.use_opencl = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from synxs2.io import load_geometry, load_mask, read_2d_image
from synxs2.reduction import (
    TorchCake2DIntegrator,
    TorchCSRIntegrator,
    ZeroCopyOpenCLIntegrator,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)


def main() -> None:
    detectors = [
        ("Pilatus 300k", r"D:\SYNXS\popc\calib.poni", r"D:\SYNXS\popc\mask.edf",
         sorted(glob.glob(r"D:\SYNXS\popc\popc\*.tif"))[0], None, 260, 16, np.int32),
        ("Pilatus 1M", r"D:\operando_test\esrf_detectors\Pilatus1M.poni", None,
         r"D:\operando_test\esrf_detectors\Pilatus1M.edf", None, 400, 12, np.int32),
        ("Pilatus CdTe 2M", r"D:\operando_test\p07_pd_si\calibration\calibration\CeO2_PyFAI_calibration.poni",
         r"D:\operando_test\p07_pd_si\calibration\calibration\mask_exp.edf",
         r"D:\operando_test\p07_pd_si\raw_data\raw_data\Pilatus\f_03_p1_dkf_410_m_1_00006\f_03_p1_dkf_410_m_1_00006_00001.h5",
         6, 500, 10, np.int32),
        ("Eiger 4M", r"D:\operando_test\esrf_detectors\Eiger4M.poni", None,
         r"D:\operando_test\esrf_detectors\Eiger4M.edf", None, 600, 6, np.float32),
        ("Pilatus 6M", r"D:\operando_test\esrf_detectors\Pilatus6M.poni", None,
         r"D:\operando_test\esrf_detectors\Pilatus6M.cbf", None, 600, 4, np.int32),
    ]

    out = []
    for name, poni, msk, img_path, fidx, npt1d, bs, cast_dt in detectors:
        ai = load_geometry(poni)
        mask = load_mask(msk) if msk else None
        im, _ = read_2d_image(img_path, frame_index=fidx or 0)
        im = np.ascontiguousarray(im, dtype=cast_dt)
        if mask is None:
            # Mask standard detector gap/bad-pixel sentinels (e.g. Pilatus -1/-2, Eiger uint32 max)
            auto_m = (im < 0) | (~np.isfinite(im))
            if cast_dt == np.float32:
                auto_m |= (im >= 4.0e9)
            if np.any(auto_m):
                mask = auto_m
        mp = round(im.size / 1e6, 2)
        st = np.repeat(im[None, :, :], bs, axis=0).copy()
        print(f"\n--- {name} ({im.shape}, {mp} MP, dtype={im.dtype}, batch={bs}) ---", flush=True)

        # pyFAI CPU Cython 1D & 2D
        _ = ai.integrate1d(im, npt1d, unit="q_A^-1", mask=mask, method=("bbox", "csr", "cython"), correctSolidAngle=True, polarization_factor=0.95)
        t0 = time.perf_counter()
        for _ in range(3):
            ref1 = ai.integrate1d(im, npt1d, unit="q_A^-1", mask=mask, method=("bbox", "csr", "cython"), correctSolidAngle=True, polarization_factor=0.95)
        py_cpu_1d = 3.0 / max(time.perf_counter() - t0, 1e-9)

        _ = ai.integrate2d(im, 360, 180, unit="q_A^-1", mask=mask, method=("bbox", "csr", "cython"), correctSolidAngle=True, polarization_factor=0.95)
        t0 = time.perf_counter()
        for _ in range(3):
            ref2 = ai.integrate2d(im, 360, 180, unit="q_A^-1", mask=mask, method=("bbox", "csr", "cython"), correctSolidAngle=True, polarization_factor=0.95)
        py_cpu_2d = 3.0 / max(time.perf_counter() - t0, 1e-9)

        # CUDA 1D & 2D
        c1 = TorchCSRIntegrator(ai, im.shape, npt=npt1d, static_mask=mask, polarization_factor=0.95, correct_solid_angle=True, device="cuda")
        r1 = c1.integrate_batch(st[:1], enable_gpu_zinger=False)
        thr1 = 1e-4 if name == "Pilatus 300k" else 1.0
        v1 = np.isfinite(ref1.intensity) & np.isfinite(r1.intensity[0]) & (np.abs(ref1.intensity) > thr1)
        err1 = float(np.median(np.abs(r1.intensity[0][v1] - ref1.intensity[v1]) / np.abs(ref1.intensity[v1]))) if np.any(v1) else float("nan")
        _ = c1.integrate_batch(st[:1], enable_gpu_zinger=True)
        t0 = time.perf_counter()
        for _ in range(4):
            _ = c1.integrate_batch(st, enable_gpu_zinger=True)
        cu1_b = (4 * bs) / max(time.perf_counter() - t0, 1e-9)
        cu1_k = c1.benchmark_kernel_fps(st, n_iters=15)

        c2 = TorchCake2DIntegrator(ai, im.shape, npt_rad=360, npt_azim=180, static_mask=mask, polarization_factor=0.95, correct_solid_angle=True, device="cuda")
        r2 = c2.integrate_batch(st[:1], enable_gpu_zinger=False)
        thr2 = 1e-4 if name == "Pilatus 300k" else 1.0
        v2 = np.isfinite(ref2.intensity) & np.isfinite(r2.intensity_2d[0]) & (np.abs(ref2.intensity) > thr2) & r2.valid_mask[0]
        err2 = float(np.median(np.abs(r2.intensity_2d[0][v2] - ref2.intensity[v2]) / np.abs(ref2.intensity[v2]))) if np.any(v2) else float("nan")
        _ = c2.integrate_batch(st[:1], enable_gpu_zinger=True)
        t0 = time.perf_counter()
        for _ in range(4):
            _ = c2.integrate_batch(st, enable_gpu_zinger=True)
        cu2_b = (4 * bs) / max(time.perf_counter() - t0, 1e-9)
        cu2_k = c2.benchmark_kernel_fps(st, n_iters=15)

        # Intel iGPU Zero-Copy 1D (warm up WITH zinger kernel so JIT compile is excluded from timing!)
        ig1 = ZeroCopyOpenCLIntegrator(ai, im.shape, mode="1d", npt=npt1d, static_mask=mask, polarization_factor=0.95, correct_solid_angle=True, device_preference="igpu")
        _ = ig1.integrate_batch(st[:1], enable_gpu_zinger=True)
        t0 = time.perf_counter()
        for _ in range(3):
            _ = ig1.integrate_batch(st, enable_gpu_zinger=True)
        ig1_b = (3 * bs) / max(time.perf_counter() - t0, 1e-9)
        ig1_k = ig1.benchmark_kernel_fps(st, n_iters=10)

        del c1, c2, ig1
        torch.cuda.empty_cache()

        rec = {
            "name": name, "shape": list(im.shape), "megapixels": mp, "dtype": str(im.dtype),
            "npt_1d": npt1d, "batch_size": bs,
            "pyfai_cpu_1d_fps": round(py_cpu_1d, 2), "pyfai_cpu_2d_fps": round(py_cpu_2d, 2),
            "cuda_1d_batch_fps": round(cu1_b, 1), "cuda_1d_kernel_fps": round(cu1_k, 1), "cuda_1d_med_rel_err": err1,
            "cuda_2d_batch_fps": round(cu2_b, 1), "cuda_2d_kernel_fps": round(cu2_k, 1), "cuda_2d_med_rel_err": err2,
            "igpu_1d_batch_fps": round(ig1_b, 1), "igpu_1d_kernel_fps": round(ig1_k, 1),
        }
        print(f"  1D: pyFAI={py_cpu_1d:.1f} | iGPU={ig1_b:.1f}/{ig1_k:.0f} | CUDA={cu1_b:.1f}/{cu1_k:.0f} (err={err1:.2e})", flush=True)
        print(f"  2D: pyFAI={py_cpu_2d:.1f} | CUDA={cu2_b:.1f}/{cu2_k:.0f} (err={err2:.2e})", flush=True)
        out.append(rec)

    out_path = os.path.join(OUT_DIR, "five_detector_scaling.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
