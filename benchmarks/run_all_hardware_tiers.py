# -*- coding: utf-8 -*-
"""
Three-Tier Same-Laptop Hardware Benchmark (`benchmarks/run_all_hardware_tiers.py`):

Compares ALL 4 tiers on the EXACT SAME physical laptop across both real datasets:
  - Baseline: pyFAI CPU Cython CSR (no zinger)
  - Tier 3:   SynXS 2.1 Multi-Core Numba SIMD CPU (zero GPU)
  - Tier 2:   SynXS 2.1 Unified-Memory Zero-Copy OpenCL iGPU (Intel Graphics 64 CU)
  - Tier 1:   SynXS 2.1 Discrete GPU (NVIDIA GeForce RTX 5060 Laptop GPU CUDA)

Generates:
  - `benchmarks/results/hardware_tiers_summary.json`
  - `benchmarks/results/fig_ultimate4_three_tier_igpu_dgpu_cpu.png`
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

os.environ["PYFAI_OPENCL"] = "False"

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyFAI

pyFAI.use_opencl = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from synxs2.io import load_geometry, load_mask, read_2d_image
from synxs2.reduction import (
    TorchCake2DIntegrator,
    TorchCSRIntegrator,
    ZeroCopyOpenCLIntegrator,
    probe_hardware_tiers,
)
from synxs2.streaming import run_gpu_batch_stream_replay

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

POPC_ROOT = r"D:\SYNXS\popc"
P07_ROOT = r"D:\operando_test\p07_pd_si"
P07_PONI = os.path.join(P07_ROOT, "calibration", "calibration", "CeO2_PyFAI_calibration.poni")
P07_MASK = os.path.join(P07_ROOT, "calibration", "calibration", "mask_exp.edf")
DKF410_H5 = os.path.join(P07_ROOT, "raw_data", "raw_data", "Pilatus", "f_03_p1_dkf_410_m_1_00006", "f_03_p1_dkf_410_m_1_00006_00001.h5")

plt.rcParams.update({
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def _bench_popc_7560_tier(backend: str, ai, mask) -> dict:
    parts = []
    for sub in ("popc", "water", "empty"):
        r = run_gpu_batch_stream_replay(
            os.path.join(POPC_ROOT, sub), ai, static_mask=mask, npt=260,
            batch_size=64 if backend == "cuda" else 256, io_workers=8, label=f"{backend}_{sub}",
            enable_gpu_zinger=True, backend=backend, n_kernel_iters=15,
        )
        parts.append(r)
    tot_f = sum(p["n_files"] for p in parts)
    tot_t = sum(p["total_elapsed_s"] for p in parts)
    tot_bt = sum(p["gpu_batch_total_s"] for p in parts)
    tot_z = sum(p["total_zingers_masked"] for p in parts)
    kern_fps = float(np.mean([p["gpu_kernel_fps"] for p in parts]))
    return {
        "backend": backend,
        "device": parts[0]["device"],
        "total_frames": tot_f,
        "disk_to_compute_s": round(tot_t, 2),
        "disk_to_compute_fps": round(tot_f / max(tot_t, 1e-9), 1),
        "batch_with_zinger_fps": round(tot_f / max(tot_bt, 1e-9), 1),
        "pure_kernel_fps": round(kern_fps, 1),
        "total_zingers_masked": int(tot_z),
    }


def main() -> None:
    hw = probe_hardware_tiers()
    print("=== SynXS 2.1 Three-Tier Same-Laptop Benchmark ===")
    print("Hardware:", json.dumps(hw, indent=2))

    # 1. POPC 7,560-frame full dataset across CPU, Intel iGPU, and RTX 5060 CUDA
    ai_p = load_geometry(os.path.join(POPC_ROOT, "calib.poni"))
    mask_p = load_mask(os.path.join(POPC_ROOT, "mask.edf"))

    # pyFAI CPU baseline (in-memory, no zinger)
    tifs0 = sorted(glob.glob(os.path.join(POPC_ROOT, "popc", "*.tif")))[:128]
    st0 = np.stack([read_2d_image(f)[0] for f in tifs0], axis=0)
    _ = ai_p.integrate1d(st0[0], 260, unit="q_A^-1", mask=mask_p, method=("bbox", "csr", "cython"), correctSolidAngle=True, polarization_factor=0.95)
    t0 = time.perf_counter()
    for i in range(128):
        _ = ai_p.integrate1d(st0[i], 260, unit="q_A^-1", mask=mask_p, method=("bbox", "csr", "cython"), correctSolidAngle=True, polarization_factor=0.95)
    pyfai_300k_fps = round(128.0 / max(time.perf_counter() - t0, 1e-9), 1)
    print(f"  Baseline pyFAI CPU (in-RAM, no zinger) 300k: {pyfai_300k_fps} FPS")

    t_cpu = _bench_popc_7560_tier("cpu", ai_p, mask_p)
    print("  Tier 3 (Numba SIMD CPU):", t_cpu)
    t_igpu = _bench_popc_7560_tier("igpu", ai_p, mask_p)
    print("  Tier 2 (Intel iGPU Zero-Copy OpenCL):", t_igpu)
    t_cuda = _bench_popc_7560_tier("cuda", ai_p, mask_p)
    print("  Tier 1 (RTX 5060 CUDA dGPU):", t_cuda)

    # Also measure Intel iGPU parity vs pyFAI on POPC Frame 0 (excluding unmasked -2.0 pixel)
    ref0 = ai_p.integrate1d(st0[0], 260, unit="q_A^-1", mask=mask_p, method=("bbox", "csr", "cython"), correctSolidAngle=True, polarization_factor=0.95, error_model="poisson")
    ig_1d = ZeroCopyOpenCLIntegrator(ai_p, st0.shape[1:], mode="1d", npt=260, static_mask=mask_p, device_preference="igpu")
    ig_r0 = ig_1d.integrate_batch(st0[0:1], enable_gpu_zinger=False).intensity[0]
    popc_igpu_med_err = float(np.median(np.abs(ig_r0 - ref0.intensity) / np.maximum(np.abs(ref0.intensity), 1e-9)))
    print(f"  Intel iGPU POPC median rel err vs pyFAI: {popc_igpu_med_err:.2e}")

    # 2. Pilatus CdTe 2M (2.48 MP) 1D & 2D Cake across ALL tiers
    ai2 = load_geometry(P07_PONI)
    mask2 = load_mask(P07_MASK)
    with h5py.File(DKF410_H5, "r") as fh:
        st2 = np.ascontiguousarray(fh["entry/data/data"][:])  # (13, 1679, 1475) int32
    B2 = int(st2.shape[0])

    # pyFAI CPU baselines
    _ = ai2.integrate1d(st2[0], 500, unit="q_A^-1", mask=mask2, method=("bbox", "csr", "cython"), correctSolidAngle=True, polarization_factor=0.95)
    t0 = time.perf_counter()
    for i in range(B2):
        _ = ai2.integrate1d(st2[i], 500, unit="q_A^-1", mask=mask2, method=("bbox", "csr", "cython"), correctSolidAngle=True, polarization_factor=0.95)
    pyfai_2m_1d = round(B2 / max(time.perf_counter() - t0, 1e-9), 1)

    _ = ai2.integrate2d(st2[0], 360, 180, unit="q_A^-1", mask=mask2, method=("bbox", "csr", "cython"), correctSolidAngle=True, polarization_factor=0.95)
    t0 = time.perf_counter()
    for i in range(B2):
        _ = ai2.integrate2d(st2[i], 360, 180, unit="q_A^-1", mask=mask2, method=("bbox", "csr", "cython"), correctSolidAngle=True, polarization_factor=0.95)
    pyfai_2m_2d = round(B2 / max(time.perf_counter() - t0, 1e-9), 1)

    def _bench_2m(eng, n_it=6):
        _ = eng.integrate_batch(st2[:2], enable_gpu_zinger=True)
        t0_b = time.perf_counter()
        for _ in range(n_it):
            _ = eng.integrate_batch(st2, enable_gpu_zinger=True)
        b_fps = float((n_it * B2) / max(time.perf_counter() - t0_b, 1e-9))
        k_fps = float(eng.benchmark_kernel_fps(st2, n_iters=12))
        return round(b_fps, 1), round(k_fps, 1)

    c_1d_cpu = TorchCSRIntegrator(ai2, st2.shape[1:], npt=500, static_mask=mask2, device="cpu")
    c_1d_igpu = ZeroCopyOpenCLIntegrator(ai2, st2.shape[1:], mode="1d", npt=500, static_mask=mask2, device_preference="igpu")
    c_1d_cuda = TorchCSRIntegrator(ai2, st2.shape[1:], npt=500, static_mask=mask2, device="cuda")

    c_2d_cpu = TorchCake2DIntegrator(ai2, st2.shape[1:], npt_rad=360, npt_azim=180, static_mask=mask2, device="cpu")
    c_2d_igpu = ZeroCopyOpenCLIntegrator(ai2, st2.shape[1:], mode="2d", npt_rad=360, npt_azim=180, static_mask=mask2, device_preference="igpu")
    c_2d_cuda = TorchCake2DIntegrator(ai2, st2.shape[1:], npt_rad=360, npt_azim=180, static_mask=mask2, device="cuda")

    m2_1d_cpu = _bench_2m(c_1d_cpu, 2)
    m2_1d_igpu = _bench_2m(c_1d_igpu, 5)
    m2_1d_cuda = _bench_2m(c_1d_cuda, 6)
    m2_2d_cpu = _bench_2m(c_2d_cpu, 2)
    m2_2d_igpu = _bench_2m(c_2d_igpu, 5)
    m2_2d_cuda = _bench_2m(c_2d_cuda, 6)

    # Verify 2D iGPU parity vs pyFAI on dkf410 Frame 6
    ref2d = ai2.integrate2d(st2[6], 360, 180, unit="q_A^-1", mask=mask2, method=("bbox", "csr", "cython"), correctSolidAngle=True, polarization_factor=0.95)
    ig_2d_b = c_2d_igpu.integrate_batch(st2[6:7], enable_gpu_zinger=False)
    v2 = ig_2d_b.valid_mask[0] & np.isfinite(ref2d.intensity) & (np.abs(ref2d.intensity) > 1.0)
    p07_2d_igpu_err = float(np.median(np.abs(ig_2d_b.intensity_2d[0][v2] - ref2d.intensity[v2]) / np.abs(ref2d.intensity[v2])))

    print(f"  2.48 MP 1D: pyFAI={pyfai_2m_1d} | CPU-SIMD={m2_1d_cpu} | iGPU={m2_1d_igpu} | CUDA={m2_1d_cuda}")
    print(f"  2.48 MP 2D: pyFAI={pyfai_2m_2d} | CPU-SIMD={m2_2d_cpu} | iGPU={m2_2d_igpu} | CUDA={m2_2d_cuda} | err={p07_2d_igpu_err:.2e}")

    # Plot publication-grade 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.1), dpi=300)

    ax = axes[0]
    lbs = ["pyFAI CPU\n(no zinger)", "Tier 3\nNumba CPU", "Tier 2\nIntel iGPU\n(Zero-Copy)", "Tier 1\nRTX 5060\nCUDA"]
    vs_batch = [pyfai_300k_fps, t_cpu["batch_with_zinger_fps"], t_igpu["batch_with_zinger_fps"], t_cuda["batch_with_zinger_fps"]]
    cs = ["#94a3b8", "#64748b", "#0072B2", "#D55E00"]
    bars = ax.bar(lbs, vs_batch, color=cs, alpha=0.92)
    ax.set_yscale("log"); ax.set_ylim(30, max(vs_batch) * 3.8)
    for b, v in zip(bars, vs_batch):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:,.0f} FPS", ha="center", fontsize=8.0)
    ax.set_ylabel("In-RAM Batch FPS (+zinger, log)")
    ax.set_title("(a) Pilatus 300k (7,560 frames)")
    ax.tick_params(axis="x", labelsize=7.5)

    ax = axes[1]
    x = np.arange(2); w = 0.25
    b_p = ax.bar(x - w, [t_cpu["disk_to_compute_fps"], t_cpu["pure_kernel_fps"]], w, color="#64748b", label="Tier 3: Numba CPU")
    b_i = ax.bar(x, [t_igpu["disk_to_compute_fps"], t_igpu["pure_kernel_fps"]], w, color="#0072B2", label="Tier 2: Intel iGPU (0-copy)")
    b_c = ax.bar(x + w, [t_cuda["disk_to_compute_fps"], t_cuda["pure_kernel_fps"]], w, color="#D55E00", label="Tier 1: RTX 5060 CUDA")
    ax.set_yscale("log"); ax.set_ylim(50, max(t_cuda["pure_kernel_fps"], 1000) * 4.5)
    for grp in (b_p, b_i, b_c):
        for bar in grp:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.18, f"{v:,.0f}", ha="center", fontsize=7.0)
    ax.set_xticks(x); ax.set_xticklabels(["Disk→Compute\nEnd-to-End (7,560 fr)", "Pure Compute\nKernel (In-RAM/VRAM)"])
    ax.set_ylabel("Throughput (FPS, log)")
    ax.set_title("(b) End-to-End vs Kernel (same laptop)")
    ax.legend(fontsize=7.2, loc="upper left")

    ax = axes[2]
    x2 = np.arange(2); w2 = 0.20
    k_py = [pyfai_2m_1d, pyfai_2m_2d]
    k_cpu = [m2_1d_cpu[1], m2_2d_cpu[1]]
    k_ig = [m2_1d_igpu[1], m2_2d_igpu[1]]
    k_cu = [m2_1d_cuda[1], m2_2d_cuda[1]]
    g1 = ax.bar(x2 - 1.5 * w2, k_py, w2, color="#94a3b8", label="pyFAI CPU")
    g2 = ax.bar(x2 - 0.5 * w2, k_cpu, w2, color="#64748b", label="Tier 3: CPU")
    g3 = ax.bar(x2 + 0.5 * w2, k_ig, w2, color="#0072B2", label="Tier 2: iGPU")
    g4 = ax.bar(x2 + 1.5 * w2, k_cu, w2, color="#D55E00", label="Tier 1: CUDA")
    ax.set_yscale("log"); ax.set_ylim(5, max(k_cu) * 4.5)
    for grp in (g1, g2, g3, g4):
        for bar in grp:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.18, f"{v:,.0f}" if v >= 100 else f"{v:.0f}", ha="center", fontsize=6.9)
    ax.set_xticks(x2); ax.set_xticklabels(["1D Integration\n(500 bins)", "2D Polar Cake\n(360×180)"])
    ax.set_ylabel("Kernel Throughput (FPS, log)")
    ax.set_title("(c) Pilatus CdTe 2M (2.48 MP)")
    ax.legend(fontsize=7.0, ncol=2, loc="upper left")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_ultimate4_three_tier_igpu_dgpu_cpu.png"), dpi=300)
    plt.close(fig)

    summary = {
        "hardware": hw,
        "popc_300k_7560": {
            "pyfai_cpu_inram_no_zinger_fps": pyfai_300k_fps,
            "tier3_numba_cpu": t_cpu,
            "tier2_intel_igpu_zerocopy": t_igpu,
            "tier1_rtx5060_cuda": t_cuda,
            "igpu_median_rel_err_vs_pyfai": popc_igpu_med_err,
        },
        "p07_2m_248mp": {
            "pyfai_cpu_1d_fps": pyfai_2m_1d,
            "pyfai_cpu_2d_fps": pyfai_2m_2d,
            "tier3_numba_cpu_1d_batch_kernel": list(m2_1d_cpu),
            "tier2_intel_igpu_1d_batch_kernel": list(m2_1d_igpu),
            "tier1_rtx5060_cuda_1d_batch_kernel": list(m2_1d_cuda),
            "tier3_numba_cpu_2d_batch_kernel": list(m2_2d_cpu),
            "tier2_intel_igpu_2d_batch_kernel": list(m2_2d_igpu),
            "tier1_rtx5060_cuda_2d_batch_kernel": list(m2_2d_cuda),
            "igpu_2d_cake_median_rel_err_vs_pyfai": p07_2d_igpu_err,
        },
    }
    out_json = os.path.join(OUT_DIR, "hardware_tiers_summary.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
