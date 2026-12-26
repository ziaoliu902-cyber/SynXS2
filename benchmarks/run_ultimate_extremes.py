# -*- coding: utf-8 -*-
"""
SynXS 2.1 Ultimate Performance & Physics Benchmarks (`benchmarks/run_ultimate_extremes.py`):

- Figure 1 (`fig_ultimate1_gpu_multi_detector_throughput.png`):
    (a) Full 7,560-frame real POPC/Water/Empty (Pilatus 300k, 9.15 GB):
        CPU 4-thread vs prev GPU vs Sparse-Delta + Pinned Double-Buffered GPU
    (b) Multi-Detector Scaling on ALL 13 real DESY P07 Pilatus CdTe 2M (2.48 MP, 169 frames):
        CPU pyFAI 1D/2D vs CUDA TorchCSRIntegrator 1D & TorchCake2DIntegrator 2D (360x180)
    (c) Real P07 dkf410 2D Polar Cake parity vs pyFAI.integrate2d & Sparse-Delta residual

- Figure 2 (`fig_ultimate2_invram_2d_physics_stream.png`):
    (a) Full 2,520-frame real POPC zero-copy In-VRAM SAXS stream (Rg, Porod Q_inv, FPS)
    (b) Real DESY P07 dkf410 (2.48 MP, 13 frames) zero-copy In-VRAM 2D Harmonic Stress &
        Herman f_H stream vs CPU scipy reference

- Figure 3 (`fig_ultimate3_dualscale_dkf415_metallurgy.png`):
    (a) Real DESY P07 dkf415 (Pd90Si10) model hierarchy R^2 leap
    (b) Blind separation of Amorphous Metallic-Glass Halo vs Crystalline FCC-Pd(Si) + Frame-10 baseline
    (c) Blind Dominant-Peak FWHM & Dual-Scale Size/Microstrain tracking vs measured Pd(111) FWHM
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
import torch
from scipy.optimize import curve_fit

pyFAI.use_opencl = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from synxs2.io import load_geometry, load_mask, read_2d_image
from synxs2.reciprocal import batch_harmonic_stress_series
from synxs2.reduction import (
    ReductionConfig,
    TorchCake2DIntegrator,
    TorchCSRIntegrator,
    integrate_frame,
)
from synxs2.streaming import (
    GPUInVRAMPhysicsStreamer,
    run_gpu_batch_stream_replay,
    run_gpu_hdf5_multidetector_benchmark,
)
from synxs2.unmixing import (
    DualScalePhysicalMCR,
    ScaleSpaceWarpedMCR,
    WarpedDifferentiableMCR,
    compare_standard_nmf_mcr,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

POPC_ROOT = r"D:\SYNXS\popc"
P07_ROOT = r"D:\operando_test\p07_pd_si"
P07_PONI = os.path.join(P07_ROOT, "calibration", "calibration", "CeO2_PyFAI_calibration.poni")
P07_MASK = os.path.join(P07_ROOT, "calibration", "calibration", "mask_exp.edf")
DKF410_H5 = os.path.join(P07_ROOT, "raw_data", "raw_data", "Pilatus", "f_03_p1_dkf_410_m_1_00006", "f_03_p1_dkf_410_m_1_00006_00001.h5")
DKF415_H5 = os.path.join(P07_ROOT, "raw_data", "raw_data", "Pilatus", "f_03_p1_dkf_415_m_1_00003", "f_03_p1_dkf_415_m_1_00003_00001.h5")

plt.rcParams.update({
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def _fit_peak_fwhm(q: np.ndarray, y: np.ndarray, q0: float, hw: float = 0.14) -> float:
    m = (q >= q0 - hw) & (q <= q0 + hw) & np.isfinite(y)
    qw, yw = q[m], y[m]
    if qw.size < 8:
        return float("nan")
    b0 = float(np.percentile(yw, 10))
    amp0 = float(np.max(yw) - b0)
    def _g(x, a, mu, sig, c0, c1):
        return a * np.exp(-0.5 * ((x - mu) / np.maximum(np.abs(sig), 1e-4)) ** 2) + c0 + c1 * x
    try:
        popt, _ = curve_fit(_g, qw, yw, p0=[amp0, float(qw[np.argmax(yw)]), 0.03, b0, 0.0], maxfev=2500)
        return float(abs(popt[2]) * 2.35482)
    except Exception:
        return float("nan")


def run_benchmark1_multi_detector() -> dict:
    print("\n=== Ultimate 1: Sparse-Delta + Pinned Double-Buffer 300k & Pilatus CdTe 2M ===")
    ai_popc = load_geometry(os.path.join(POPC_ROOT, "calib.poni"))
    mask_popc = load_mask(os.path.join(POPC_ROOT, "mask.edf"))

    rp = run_gpu_batch_stream_replay(
        os.path.join(POPC_ROOT, "popc"), ai_popc, static_mask=mask_popc, npt=260,
        batch_size=256, io_workers=8, label="POPC_2520", enable_gpu_zinger=True,
        use_pinned_double_buffer=True,
    )
    rw = run_gpu_batch_stream_replay(
        os.path.join(POPC_ROOT, "water"), ai_popc, static_mask=mask_popc, npt=260,
        batch_size=256, io_workers=8, label="Water_2520", enable_gpu_zinger=True,
        use_pinned_double_buffer=True,
    )
    re = run_gpu_batch_stream_replay(
        os.path.join(POPC_ROOT, "empty"), ai_popc, static_mask=mask_popc, npt=260,
        batch_size=256, io_workers=8, label="Empty_2520", enable_gpu_zinger=True,
        use_pinned_double_buffer=True,
    )
    tot_f = rp["n_files"] + rw["n_files"] + re["n_files"]
    tot_t = rp["total_elapsed_s"] + rw["total_elapsed_s"] + re["total_elapsed_s"]
    tot_g = rp["gpu_batch_total_s"] + rw["gpu_batch_total_s"] + re["gpu_batch_total_s"]
    tot_z = rp["total_zingers_masked"] + rw["total_zingers_masked"] + re["total_zingers_masked"]
    e2e_fps = tot_f / max(tot_t, 1e-9)
    batch_fps = tot_f / max(tot_g, 1e-9)
    kern_fps = float(np.mean([rp["gpu_kernel_fps"], rw["gpu_kernel_fps"], re["gpu_kernel_fps"]]))
    print(f"  300k 7,560 frames: Disk->GPU={e2e_fps:.1f} FPS ({tot_t:.2f}s) | Batch={batch_fps:,.0f} FPS | Kernel={kern_fps:,.0f} FPS | zingers={tot_z:,} | raw_tiff={rp['raw_tiff_fastpath']}")

    # Sparse-delta float64 residual check on real POPC batch
    fp0 = sorted(glob.glob(os.path.join(POPC_ROOT, "popc", "*.tif")))[:16]
    st0 = np.stack([read_2d_image(f)[0] for f in fp0], axis=0)
    i64 = TorchCSRIntegrator(ai_popc, st0.shape[1:], npt=260, static_mask=mask_popc, dtype=torch.float64)
    bs_sp = i64.integrate_batch(st0, enable_gpu_zinger=True, force_dense_den=False)
    bs_dn = i64.integrate_batch(st0, enable_gpu_zinger=True, force_dense_den=True)
    sd_max_diff = float(np.max(np.abs(bs_sp.intensity - bs_dn.intensity)))
    print(f"  Sparse-delta vs dense denominator max abs diff (f64, 16 real POPC frames): {sd_max_diff:.2e}")

    # ALL 13 real DESY P07 Pilatus CdTe 2M HDF5 scans (169 frames, 2.48 MP each!)
    ai_p07 = load_geometry(P07_PONI)
    mask_p07 = load_mask(P07_MASK)
    h5_all = sorted(glob.glob(os.path.join(P07_ROOT, "raw_data", "raw_data", "Pilatus", "**", "*.h5"), recursive=True))
    h5_bench = run_gpu_hdf5_multidetector_benchmark(
        h5_all, ai_p07, static_mask=mask_p07, npt_1d=500, npt_rad_2d=360, npt_azim_2d=180,
        batch_size=13, enable_gpu_zinger=True, n_kernel_iters=15,
    )
    print(f"  Pilatus CdTe 2M ({h5_bench['total_frames']} fr, {h5_bench['megapixels']} MP):")
    print(f"    1D: CPU={h5_bench['cpu_pyfai_1d_fps']} | GPU batch={h5_bench['gpu_1d_batch_fps']} ({h5_bench['speedup_1d_batch_vs_cpu']}x) | Kernel={h5_bench['gpu_1d_kernel_fps']} ({h5_bench['speedup_1d_kernel_vs_cpu']}x)")
    print(f"    2D: CPU={h5_bench['cpu_pyfai_2d_fps']} | GPU batch={h5_bench['gpu_2d_batch_fps']} ({h5_bench['speedup_2d_batch_vs_cpu']}x) | Kernel={h5_bench['gpu_2d_kernel_fps']} ({h5_bench['speedup_2d_kernel_vs_cpu']}x)")

    # 2D polar cake parity vs pyFAI on real P07 dkf410 Frame 6
    im6, _ = read_2d_image(DKF410_H5, frame_index=6)
    ref2d = ai_p07.integrate2d(
        im6, 360, 180, unit="q_A^-1", mask=mask_p07, method=("bbox", "csr", "cython"),
        correctSolidAngle=True, polarization_factor=0.95,
    )
    c2d_p07 = TorchCake2DIntegrator(
        ai_p07, im6.shape, npt_rad=360, npt_azim=180, static_mask=mask_p07,
        polarization_factor=0.95, correct_solid_angle=True, dtype=torch.float32,
    )
    b2d = c2d_p07.integrate_batch(im6[None, :, :], enable_gpu_zinger=False)
    v2d = b2d.valid_mask[0] & np.isfinite(ref2d.intensity) & (np.abs(ref2d.intensity) > 1.0)
    cake_med_rel = float(np.median(np.abs(b2d.intensity_2d[0][v2d] - ref2d.intensity[v2d]) / np.abs(ref2d.intensity[v2d])))
    print(f"  2D Cake parity on real P07 dkf410 (2.48 MP): median rel err={cake_med_rel:.2e}")

    # Plot Figure 1
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.0), dpi=300)
    ax = axes[0]
    lbs = ["CPU 4-thr\nstreaming", "GPU v1\nDisk→GPU", "GPU v2\nPinned+Raw", "GPU v1\nBatch", "GPU v2\nSparse-Delta", "GPU v2\nSpMM Kern"]
    vs = [65.7, 188.6, e2e_fps, 1074.1, batch_fps, kern_fps]
    cs = ["#64748b", "#60a5fa", "#0072B2", "#34d399", "#009E73", "#D55E00"]
    bars = ax.bar(lbs, vs, color=cs, alpha=0.92)
    ax.set_yscale("log"); ax.set_ylim(20, max(vs) * 3.8)
    for b, v in zip(bars, vs):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:,.0f}" if v >= 100 else f"{v:.1f}", ha="center", fontsize=7.6)
    ax.set_ylabel("Throughput (FPS, log scale)")
    ax.set_title("(a) 7,560-frame Pilatus 300k (9.15 GB)")
    ax.tick_params(axis="x", labelsize=7.4)

    ax = axes[1]
    x = np.arange(2)
    w = 0.26
    c_vals = [h5_bench["cpu_pyfai_1d_fps"], h5_bench["cpu_pyfai_2d_fps"]]
    gb_vals = [h5_bench["gpu_1d_batch_fps"], h5_bench["gpu_2d_batch_fps"]]
    gk_vals = [h5_bench["gpu_1d_kernel_fps"], h5_bench["gpu_2d_kernel_fps"]]
    b1 = ax.bar(x - w, c_vals, w, color="#64748b", label="CPU pyFAI CSR")
    b2 = ax.bar(x, gb_vals, w, color="#009E73", label="GPU batch (H2D+zinger)")
    b3 = ax.bar(x + w, gk_vals, w, color="#D55E00", label="GPU SpMM kernel")
    ax.set_yscale("log"); ax.set_ylim(1.0, max(gk_vals) * 4.5)
    for grp in (b1, b2, b3):
        for bar in grp:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.16, f"{v:,.0f}" if v >= 20 else f"{v:.1f}", ha="center", fontsize=7.6)
    ax.set_xticks(x); ax.set_xticklabels(["1D Integration\n(500 bins)", "2D Polar Cake\n(360×180)"])
    ax.set_ylabel("Throughput (FPS, log scale)")
    ax.set_title(f"(b) Pilatus CdTe 2M ({h5_bench['total_frames']} fr, 2.48 MP)")
    ax.legend(fontsize=7.3, loc="upper left")

    ax = axes[2]
    show = np.log10(np.clip(b2d.intensity_2d[0], 1.0, None))
    im = ax.imshow(
        show, aspect="auto", origin="lower", cmap="viridis",
        extent=[float(b2d.q.min()), float(b2d.q.max()), float(b2d.chi_deg.min()), float(b2d.chi_deg.max())],
    )
    ax.set_xlabel("$q$ ($\\mathrm{\\AA}^{-1}$)"); ax.set_ylabel("Azimuth $\\chi$ (deg)")
    ax.set_title(f"(c) GPU 2D Cake dkf410 (err={cake_med_rel:.1e})")
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label("$\\log_{10} I$", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_ultimate1_gpu_multi_detector_throughput.png"), dpi=300)
    plt.close(fig)

    return {
        "popc_300k": {
            "total_frames": tot_f,
            "raw_tiff_fastpath": bool(rp["raw_tiff_fastpath"]),
            "pinned_double_buffer": bool(rp["pinned_double_buffer"]),
            "disk_to_gpu_elapsed_s": round(tot_t, 3),
            "disk_to_gpu_fps": round(e2e_fps, 1),
            "gpu_batch_fps": round(batch_fps, 1),
            "gpu_kernel_fps": round(kern_fps, 1),
            "total_zingers_masked": int(tot_z),
            "speedup_e2e_vs_cpu": round(e2e_fps / 65.69, 2),
            "speedup_batch_vs_cpu": round(batch_fps / 65.69, 1),
            "speedup_kernel_vs_cpu": round(kern_fps / 65.69, 1),
            "sparse_delta_f64_max_abs_diff": sd_max_diff,
        },
        "p07_2m_hdf5": h5_bench,
        "p07_2d_cake_median_rel_err": cake_med_rel,
    }


def run_benchmark2_invram_stream() -> dict:
    print("\n=== Ultimate 2: Zero-Copy In-VRAM 2D -> Physics Streaming Inversion ===")
    # (a) 2,520-frame real POPC In-VRAM SAXS Guinier + Porod invariant
    ai_popc = load_geometry(os.path.join(POPC_ROOT, "calib.poni"))
    mask_popc = load_mask(os.path.join(POPC_ROOT, "mask.edf"))
    csr1d_popc = TorchCSRIntegrator(ai_popc, (619, 487), npt=260, static_mask=mask_popc)
    popc_files = sorted(glob.glob(os.path.join(POPC_ROOT, "popc", "*.tif")))
    water_files = sorted(glob.glob(os.path.join(POPC_ROOT, "water", "*.tif")))[:128]
    # Preload water mean background on GPU
    w_imgs = np.stack([read_2d_image(f)[0] for f in water_files], axis=0)
    bg_1d = np.mean(csr1d_popc.integrate_batch(w_imgs, enable_gpu_zinger=True).intensity, axis=0)

    # Preload 256-frame POPC batch to measure true In-VRAM throughput (plus process all 2,520 in chunks)
    streamer_saxs = GPUInVRAMPhysicsStreamer(csr_1d=csr1d_popc, bg_1d=bg_1d, bg_alpha=1.0)
    all_rg, all_qinv, all_r2 = [], [], []
    tot_gpu_s = 0.0
    from concurrent.futures import ThreadPoolExecutor
    # Read in batches of 256
    with ThreadPoolExecutor(max_workers=8) as ex:
        for s in range(0, len(popc_files), 256):
            chunk_f = popc_files[s: s + 256]
            imgs = np.stack(list(ex.map(lambda p: read_2d_image(p)[0], chunk_f)), axis=0)
            if s == 0:
                # Warmup
                _ = streamer_saxs.stream_saxs_batch(imgs[:16], q_guinier=(0.02, 0.07))
            sr = streamer_saxs.stream_saxs_batch(imgs, q_guinier=(0.02, 0.07), q_invariant_range=(0.02, 0.50), enable_gpu_zinger=True)
            tot_gpu_s += sr.elapsed_s
            all_rg.append(sr.rg)
            all_qinv.append(sr.porod_invariant)
            all_r2.append(sr.guinier_r2)
    rg_arr = np.concatenate(all_rg)
    qinv_arr = np.concatenate(all_qinv)
    r2_arr = np.concatenate(all_r2)
    saxs_invram_fps = len(popc_files) / max(tot_gpu_s, 1e-9)
    print(f"  2,520 POPC In-VRAM SAXS: {saxs_invram_fps:,.0f} FPS | median Q_inv={np.median(qinv_arr):.5f} | median Rg={np.nanmedian(rg_arr):.2f} A")

    # (b) Real DESY P07 dkf410 (2.48 MP, 13 frames) In-VRAM 2D Harmonic Stress + Herman f_H vs CPU scipy
    ai_p07 = load_geometry(P07_PONI)
    mask_p07 = load_mask(P07_MASK)
    with h5py.File(DKF410_H5, "r") as fh:
        st410 = np.asarray(fh["entry/data/data"][:])
    rings = [2.796, 3.229]
    hkls = [(1, 1, 1), (2, 0, 0)]

    t0 = time.perf_counter()
    cpu_series = batch_harmonic_stress_series(
        DKF410_H5, ai_p07, ring_targets=rings, hkl_list=hkls, mask=mask_p07,
        frame_indices=list(range(st410.shape[0])), npt_rad=360, npt_azim=180,
        radial_range=(2.5, 3.55), half_window=0.12, sector_group=3, zener_anisotropy=2.8,
    )
    cpu_stress_s = time.perf_counter() - t0
    cpu_stress_fps = st410.shape[0] / max(cpu_stress_s, 1e-9)
    cpu_ds = np.array([s.delta_sigma_purified_mpa for s in cpu_series])
    cpu_wob = np.array([s.wobble_offset_um for s in cpu_series])

    c2d_410 = TorchCake2DIntegrator(
        ai_p07, st410.shape[1:], npt_rad=360, npt_azim=180, radial_range=(2.5, 3.55),
        static_mask=mask_p07, polarization_factor=0.95, correct_solid_angle=True,
    )
    st_waxs = GPUInVRAMPhysicsStreamer(cake_2d=c2d_410)
    # Warmup
    _ = st_waxs.stream_waxs_2d_stress_batch(st410[:2], ring_targets=rings, hkl_list=hkls, half_window=0.12, sector_group=3)
    gpu_res = st_waxs.stream_waxs_2d_stress_batch(
        st410, ring_targets=rings, hkl_list=hkls, half_window=0.12, sector_group=3, zener_anisotropy=2.8, enable_gpu_zinger=True,
    )
    corr_wob = float(np.corrcoef(cpu_wob, gpu_res.wobble_offset_um)[0, 1])
    speedup_stress = gpu_res.fps / max(cpu_stress_fps, 1e-9)
    print(f"  dkf410 2.48 MP 2D Stress In-VRAM: CPU={cpu_stress_fps:.2f} FPS -> GPU={gpu_res.fps:.1f} FPS ({speedup_stress:.1f}x)!")
    print(f"    Wobble corr={corr_wob:.4f} | GPU median R2: naive={np.median(gpu_res.r2_naive_m2):.3f} -> m=1+2={np.median(gpu_res.r2_harmonic_m12):.3f} | Herman f_H med={np.median(gpu_res.hermans_fH):.3f}")

    # Plot Figure 2
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 3.9), dpi=300)
    ax = axes[0]
    fr_p = np.arange(len(popc_files))
    # Rolling 20-frame visual smooth + faint raw dots
    ax.plot(fr_p, qinv_arr * 1e3, ".", color="#93c5fd", ms=1.2, alpha=0.45, label="Single frame")
    win = 25
    q_sm = np.convolve(qinv_arr * 1e3, np.ones(win) / win, mode="valid")
    ax.plot(fr_p[win // 2: win // 2 + q_sm.size], q_sm, "-", color="#0072B2", lw=1.6, label="25-frame mean")
    ax.set_xlabel("POPC frame index (7 h)"); ax.set_ylabel("Porod invariant $Q_{\\mathrm{inv}}$ ($\\times 10^{-3}$)")
    ax.set_title(f"(a) In-VRAM SAXS ({saxs_invram_fps:,.0f} FPS)")
    ax.legend(fontsize=7.6)

    ax = axes[1]
    fr_w = np.arange(st410.shape[0])
    ax.plot(fr_w, cpu_wob, "s--", color="#64748b", lw=1.4, ms=4.5, label="CPU scipy fit")
    ax.plot(fr_w, gpu_res.wobble_offset_um, "o-", color="#D55E00", lw=1.6, ms=4.5, label="GPU In-VRAM")
    ax.set_xlabel("dkf410 frame index"); ax.set_ylabel("Sample wobble ($\\mu$m)")
    ax.set_title(f"(b) Wobble tracking (r = {corr_wob:.3f})")
    ax.legend(fontsize=7.6)

    ax = axes[2]
    bs = ax.bar(["CPU pyFAI\n+ scipy WLS", "GPU In-VRAM\n2D→Stress"], [cpu_stress_fps, gpu_res.fps], color=["#64748b", "#009E73"], alpha=0.92)
    ax.set_yscale("log"); ax.set_ylim(0.5, gpu_res.fps * 3.5)
    for b, v in zip(bs, [cpu_stress_fps, gpu_res.fps]):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.1f} FPS" if v >= 10 else f"{v:.2f} FPS", ha="center", fontsize=8.4)
    ax.set_ylabel("End-to-end 2D→Stress FPS (log)")
    ax.set_title(f"(c) 2.48 MP speedup ({speedup_stress:.1f}×)")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_ultimate2_invram_2d_physics_stream.png"), dpi=300)
    plt.close(fig)

    return {
        "popc_2520_invram_saxs_fps": round(saxs_invram_fps, 1),
        "popc_median_porod_qinv": round(float(np.median(qinv_arr)), 6),
        "popc_median_rg_A": round(float(np.nanmedian(rg_arr)), 3),
        "p07_dkf410_cpu_stress_fps": round(cpu_stress_fps, 2),
        "p07_dkf410_gpu_invram_stress_fps": round(gpu_res.fps, 1),
        "p07_dkf410_stress_speedup": round(speedup_stress, 1),
        "p07_dkf410_wobble_cpu_gpu_corr": round(corr_wob, 4),
        "p07_dkf410_gpu_median_r2_naive": round(float(np.median(gpu_res.r2_naive_m2)), 4),
        "p07_dkf410_gpu_median_r2_m12": round(float(np.median(gpu_res.r2_harmonic_m12)), 4),
        "p07_dkf410_gpu_median_dsigma_mpa": round(float(np.median(gpu_res.delta_sigma_purified_mpa)), 2),
        "p07_dkf410_gpu_median_hermans_fH": round(float(np.median(gpu_res.hermans_fH)), 4),
    }


def run_benchmark3_dualscale_dkf415() -> dict:
    print("\n=== Ultimate 3: Dual-Scale (Size+Microstrain) + Amorphous Halo on Real dkf415 ===")
    ai = load_geometry(P07_PONI)
    mask = load_mask(P07_MASK)
    cfg = ReductionConfig(poni_path=P07_PONI, npt=320, unit="q_A^-1", radial_range=(2.4, 4.9), clip_negative=False)
    n_fr = 13
    curves, fwhm_111 = [], []
    for i in range(n_fr):
        im, _ = read_2d_image(DKF415_H5, frame_index=i)
        r = integrate_frame(im, ai, cfg, mask=mask)
        curves.append(np.maximum(r.intensity, 1e-6))
        fwhm_111.append(_fit_peak_fwhm(r.q, r.intensity, 2.796, hw=0.14))
    q = r.q
    Y = np.vstack(curves)
    fwhm_111 = np.asarray(fwhm_111, dtype=np.float64)

    nmf_res = compare_standard_nmf_mcr(Y, n_components=2)
    shift_res = WarpedDifferentiableMCR(n_components=2, max_strain=0.03, n_adam=320, n_lbfgs=80, device="auto").fit(q, Y)
    ss_res = ScaleSpaceWarpedMCR(
        n_components=2, max_strain=0.03, enable_broadening=True, max_broadening_bins=12.0,
        broadening_smooth_weight=1e-3, broadening_l2_weight=5e-5, n_adam=450, n_lbfgs=100, device="auto",
    ).fit(q, Y)
    ds_res = DualScalePhysicalMCR(
        n_cryst_components=2, include_amorphous_halo=True, include_baseline=True,
        n_halo_knots=12, max_strain=0.03, max_size_bins=20.0, max_microstrain_bins=10.0,
        size_smooth_weight=5e-4, microstrain_smooth_weight=5e-4, broadening_l2_weight=1e-5,
        spec_smooth_weight=1e-5, n_adam=550, n_lbfgs=120, device="auto",
    ).fit(q, Y)

    corr_ss = float(np.corrcoef(np.sum(ss_res.concentrations_C * ss_res.broadening_fwhm_rel_pct, axis=1), fwhm_111)[0, 1])
    corr_ds_dom = float(np.corrcoef(ds_res.blind_dominant_fwhm_q, fwhm_111)[0, 1])
    # Concentration-weighted effective dual-scale broadening across the crystalline phases
    cw = ds_res.cryst_concentrations / np.maximum(np.sum(ds_res.cryst_concentrations, axis=1, keepdims=True), 1e-9)
    eff_ds = np.sum(cw * (ds_res.size_fwhm_q + 2.796 * (ds_res.microstrain_fwhm_rel_pct / 100.0)), axis=1)
    corr_ds_eff = float(np.corrcoef(eff_ds, fwhm_111)[0, 1])
    print(f"  dkf415 R2: NMF={nmf_res['r2']:.4f} | Shift={shift_res.r2:.4f} | Scale-Space={ss_res.r2:.4f} | Dual-Scale={ds_res.r2:.4f}")
    print(f"  dkf415 FWHM corr: Scale-Space={corr_ss:.4f} | Dual-Scale dom-FWHM={corr_ds_dom:.4f} | Dual-Scale size+micro={corr_ds_eff:.4f}")
    print(f"  dkf415 baseline jump: frame 5={ds_res.baseline_b[5]:.1f}, frame 10={ds_res.baseline_b[10]:.1f} | amorph frac={ds_res.amorphous_fraction.min():.2f}..{ds_res.amorphous_fraction.max():.2f}")

    # Plot Figure 3
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.0), dpi=300)
    ax = axes[0]
    lbs = ["Rigid\nNMF", "Shift-Only\nWarped", "Single-Scale\nMCR", "Dual-Scale\n(K=2+Halo)"]
    vs = [nmf_res["r2"], shift_res.r2, ss_res.r2, ds_res.r2]
    cs = ["#94a3b8", "#60a5fa", "#0072B2", "#D55E00"]
    bars = ax.bar(lbs, vs, color=cs, alpha=0.92)
    ax.set_ylim(0.955, 1.005)
    for b, v in zip(bars, vs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0012, f"{v:.4f}", ha="center", fontsize=8.0)
    ax.set_ylabel("Reconstruction $R^2$")
    ax.set_title("(a) dkf415 (Pd$_{90}$Si$_{10}$) model hierarchy")

    ax = axes[1]
    fr = np.arange(n_fr)
    ax.plot(fr, ds_res.amorphous_fraction * 100.0, "o-", color="#0072B2", lw=1.6, ms=4.5, label="Amorphous halo (%)")
    ax.set_xlabel("Operando frame index"); ax.set_ylabel("Amorphous area fraction (%)", color="#0072B2")
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    ax2.plot(fr, ds_res.baseline_b, "s--", color="#D55E00", lw=1.4, ms=4.2, label="Flat baseline $b_t$")
    ax2.set_ylabel("Baseline $b_t$ (a.u.)", color="#D55E00")
    ax.set_title("(b) Halo evolution & Frame-10 remelt")
    l1, b1 = ax.get_legend_handles_labels()
    l2, b2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, b1 + b2, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.48, 0.99))

    ax = axes[2]
    ax.plot(fr, fwhm_111, "s-", color="#0f172a", lw=1.6, ms=4.6, label="Measured Pd(111) FWHM")
    ax.plot(fr, ds_res.blind_dominant_fwhm_q, "o--", color="#009E73", lw=1.6, ms=4.4, label=f"Dual-Scale FWHM ($r$={corr_ds_dom:.3f})")
    ax.set_xlabel("Operando frame index"); ax.set_ylabel("FWHM ($\\mathrm{\\AA}^{-1}$)")
    ax.set_title(f"(c) Blind width tracking (0.460→{corr_ds_dom:.3f})")
    ax.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_ultimate3_dualscale_dkf415_metallurgy.png"), dpi=300)
    plt.close(fig)

    return {
        "dkf415_nmf_r2": round(float(nmf_res["r2"]), 5),
        "dkf415_shift_r2": round(float(shift_res.r2), 5),
        "dkf415_single_scalespace_r2": round(float(ss_res.r2), 5),
        "dkf415_dualscale_r2": round(float(ds_res.r2), 5),
        "dkf415_fwhm_corr_single_scale": round(corr_ss, 4),
        "dkf415_fwhm_corr_dualscale_dom": round(corr_ds_dom, 4),
        "dkf415_fwhm_corr_dualscale_eff": round(corr_ds_eff, 4),
        "dkf415_baseline_frame5": round(float(ds_res.baseline_b[5]), 2),
        "dkf415_baseline_frame10": round(float(ds_res.baseline_b[10]), 2),
        "dkf415_amorphous_frac_range": [round(float(ds_res.amorphous_fraction.min()), 4), round(float(ds_res.amorphous_fraction.max()), 4)],
    }


def main() -> None:
    print(f"SynXS 2.1 Ultimate Extremes Benchmarks | CUDA={torch.cuda.is_available()}")
    summary = {
        "benchmark1_multi_detector": run_benchmark1_multi_detector(),
        "benchmark2_invram_stream": run_benchmark2_invram_stream(),
        "benchmark3_dualscale_dkf415": run_benchmark3_dualscale_dkf415(),
    }
    out_json = os.path.join(OUT_DIR, "ultimate_extremes_summary.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSaved -> {out_json}")


if __name__ == "__main__":
    main()
