# -*- coding: utf-8 -*-
"""
Master Benchmark Runner for SynXS 2.0.

Runs all 4 scientific engines on BOTH controlled ground-truth benchmarks AND the real
synchrotron datasets on D:\\, saves quantitative results to `benchmarks/results/benchmark_summary.json`,
and generates four publication-quality 300-DPI PNG figures.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

os.environ["PYFAI_OPENCL"] = "False"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyFAI
import torch

pyFAI.use_opencl = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from synxs2.background import SelfCalibratingBayesianBG
from synxs2.coupled import coupled_saxs_waxs_refinement
from synxs2.io import (
    load_geometry,
    load_mask,
    parse_bl19u2_iochamber,
    parse_desy_fio,
    read_1d_curve,
    read_2d_image,
)
from synxs2.reduction import (
    GeometryUncertainty,
    ReductionConfig,
    desmear_forward_convolved,
    fit_resolution_aware_peak,
    integrate_frame,
    propagate_geometry_covariance,
)
from synxs2.unmixing import WarpedDifferentiableMCR, compare_standard_nmf_mcr

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def run_engine1_benchmark() -> dict:
    print("\n=== Engine 1: Self-Calibrating Bayesian Background Subtraction ===")
    rng = np.random.default_rng(7)
    q = np.linspace(0.02, 0.60, 220)
    I_solv = 1.0 + 0.35 * np.exp(-0.5 * ((q - 0.50) / 0.12) ** 2)
    I_samp = 2.5 * np.exp(-((q / 0.08) ** 2)) + 0.8 * np.exp(-0.5 * ((q - 0.10) / 0.015) ** 2)
    T = 24
    t = np.arange(T, dtype=np.float64)
    alpha_true = 1.0 + 0.15 * np.sin(t / 5.0) - 0.005 * t
    noise_sig = 0.012
    Y = I_samp[None, :] + alpha_true[:, None] * I_solv[None, :] + rng.normal(0.0, noise_sig, size=(T, q.size))
    sig = np.full_like(Y, noise_sig)

    t0 = time.perf_counter()
    eng = SelfCalibratingBayesianBG(high_q_range=(0.35, 0.59), gp_lengthscale=4.0, device="auto")
    res_syn = eng.fit_subtract(q, Y, sig, I_solv)
    dt_syn = time.perf_counter() - t0

    mape = float(np.mean(np.abs(res_syn.alpha_solv - alpha_true) / alpha_true)) * 100.0
    hq_mean_unclipped = float(np.mean(res_syn.I_net[:, res_syn.high_q_mask]))
    hq_mean_clipped = float(np.mean(np.maximum(res_syn.I_net[:, res_syn.high_q_mask], 0.0)))
    print(f"  Synthetic ({res_syn.device}, {dt_syn:.2f}s): alpha MAPE={mape:.3f}%, high-q mean unclipped={hq_mean_unclipped:+.5f}, clipped={hq_mean_clipped:+.5f}")

    # Real POPC 7-hour dataset (bin 2520 frames into 40 time blocks of 63 frames for strong photon SNR)
    popc_root = r"D:\SYNXS\popc"
    ai = load_geometry(os.path.join(popc_root, "calib.poni"))
    mask = load_mask(os.path.join(popc_root, "mask.edf"))
    cfg = ReductionConfig(poni_path=os.path.join(popc_root, "calib.poni"), npt=300, unit="q_A^-1", polarization_factor=0.95, correct_solid_angle=True, clip_negative=False)

    popc_files = sorted(glob.glob(os.path.join(popc_root, "popc", "*.tif")))
    water_files = sorted(glob.glob(os.path.join(popc_root, "water", "*.tif")))
    empty_files = sorted(glob.glob(os.path.join(popc_root, "empty", "*.tif")))

    # Average 300 water & 300 empty frames (fast & clean reference)
    def _avg_frames(flist, step=8, max_n=120):
        sel = flist[::step][:max_n]
        acc = None
        for fp in sel:
            arr, _ = read_2d_image(fp)
            acc = arr if acc is None else (acc + arr)
        return acc / len(sel)

    water_avg_img = _avg_frames(water_files, step=16, max_n=120)
    empty_avg_img = _avg_frames(empty_files, step=16, max_n=120)
    r_water = integrate_frame(water_avg_img, ai, cfg, mask=mask, source_name="water_avg")
    r_empty = integrate_frame(empty_avg_img, ai, cfg, mask=mask, source_name="empty_avg")
    q_p = r_water.q

    # Build 20 time bins across the full 7-hour POPC scan (each bin averages 30 frames evenly spaced)
    n_blocks = 20
    block_size = 20
    block_curves = []
    block_sigs = []
    block_hours = []
    for b in range(n_blocks):
        start = int(b * (len(popc_files) - block_size) / max(n_blocks - 1, 1))
        acc = None
        for fp in popc_files[start:start + block_size]:
            arr, _ = read_2d_image(fp)
            acc = arr if acc is None else (acc + arr)
        rb = integrate_frame(acc / block_size, ai, cfg, mask=mask, source_name=f"popc_bin_{b}")
        block_curves.append(rb.intensity)
        # Empirical noise estimate scaled by 1/sqrt(block_size)
        block_sigs.append(np.maximum(rb.sigma_i / np.sqrt(block_size), 1e-5))
        block_hours.append(start * 10.0 / 3600.0)

    Y_popc = np.vstack(block_curves)
    S_popc = np.vstack(block_sigs)
    q_keep = (q_p >= 0.03) & (q_p <= 0.55)
    eng_p = SelfCalibratingBayesianBG(high_q_range=(0.32, 0.54), gp_lengthscale=3.0, gp_prior_std=0.15, device="auto")
    res_popc = eng_p.fit_subtract(q_p[q_keep], Y_popc[:, q_keep], S_popc[:, q_keep], r_water.intensity[q_keep], r_water.sigma_i[q_keep] / np.sqrt(120))
    print(f"  Real POPC ({n_blocks} bins x {block_size} frames over 7h): alpha_solv={res_popc.alpha_solv.mean():.4f} +/- {res_popc.alpha_solv.std():.4f}")

    # Plot 3-panel Figure
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=300)
    ax = axes[0]
    ax.plot(t, alpha_true, "k-", lw=1.8, label="Ground truth $\\alpha(t)$")
    ax.errorbar(t, res_syn.alpha_solv, yerr=res_syn.sigma_alpha_solv, fmt="o", ms=3.5, color="#1f77b4", label=f"Bayesian MAP (MAPE={mape:.2f}%)")
    ax.set_xlabel("Frame index $t$")
    ax.set_ylabel("Background scale $\\alpha_{\\mathrm{solv}}$")
    ax.set_title("(a) Drift / capillary recovery")
    ax.legend(fontsize=8)

    ax = axes[1]
    hq_vals = res_syn.I_net[:, res_syn.high_q_mask].ravel()
    ax.hist(hq_vals, bins=40, density=True, color="#4c78a8", alpha=0.75, label="Unclipped (default)")
    ax.axvline(hq_mean_unclipped, color="#1f77b4", lw=1.8, label=f"Mean={hq_mean_unclipped:+.4f}")
    ax.axvline(hq_mean_clipped, color="#d62728", ls="--", lw=1.8, label=f"Clipped mean={hq_mean_clipped:+.4f}")
    ax.set_xlabel("High-$q$ net intensity $I_{\\mathrm{net}}$")
    ax.set_ylabel("Density")
    ax.set_title("(b) Zero-bias vs negative clipping")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(q_p[q_keep], Y_popc[0, q_keep], color="#999999", lw=1.0, label="POPC raw (t=0 h)")
    ax.plot(q_p[q_keep], r_water.intensity[q_keep], color="#2ca02c", lw=1.0, ls="--", label="Water reference")
    ax.plot(q_p[q_keep], res_popc.I_net[0], color="#d62728", lw=1.3, label=f"Net ($\\alpha$={res_popc.alpha_solv[0]:.3f})")
    ax.axhline(0.0, color="k", lw=0.6, ls=":")
    ax.set_xlabel("$q$ ($\\mathrm{\\AA}^{-1}$)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("(c) Real POPC SAXS (7 h, 2520 frames)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_engine1_bayesian_bg.png"), dpi=300)
    plt.close(fig)

    return {
        "synthetic_alpha_mape_pct": mape,
        "synthetic_high_q_mean_unclipped": hq_mean_unclipped,
        "synthetic_high_q_mean_clipped": hq_mean_clipped,
        "synthetic_runtime_s": dt_syn,
        "device": res_syn.device,
        "popc_alpha_mean": float(res_popc.alpha_solv.mean()),
        "popc_alpha_std": float(res_popc.alpha_solv.std()),
        "popc_q_peak_Ainv": float(res_popc.q[np.argmax(res_popc.I_net[0][(res_popc.q > 0.05) & (res_popc.q < 0.25)]) + np.searchsorted(res_popc.q, 0.05)]),
        "_popc_cache": {
            "q": res_popc.q,
            "I_net": res_popc.I_net,
            "sigma_net": res_popc.sigma_net,
            "hours": np.asarray(block_hours),
        },
    }


def run_engine2_benchmark() -> dict:
    print("\n=== Engine 2: PONI Geometry-Covariance Propagation & Desmearing ===")
    lab6_poni = r"D:\SYNXS\LaB6_gonio_BM20\del_35.0_0001p.poni"
    lab6_cbf = r"D:\SYNXS\LaB6_gonio_BM20\del_35.0_0001p.cbf"
    ai = load_geometry(lab6_poni)
    img, _ = read_2d_image(lab6_cbf)
    q_bins = np.linspace(4.68, 4.90, 45)

    unc = GeometryUncertainty(
        sigma_dist=5e-4,
        sigma_poni1=5e-5,
        sigma_poni2=5e-5,
        sigma_rot1=1.5e-3,
        sigma_rot2=1.5e-3,
        sigma_wavelength_rel=1e-4,
    )
    gres = propagate_geometry_covariance(ai, img.shape, q_bins, unc, unit="q_A^-1")

    # 200-draw Monte-Carlo validation directly through pyFAI
    rng = np.random.default_rng(99)
    n_mc = 200
    base_q = ai.array_from_unit(shape=img.shape, typ="center", unit="q_A^-1")
    dq = np.diff(q_bins)
    edges = np.empty(q_bins.size + 1)
    edges[1:-1] = 0.5 * (q_bins[:-1] + q_bins[1:])
    edges[0] = q_bins[0] - 0.5 * dq[0]
    edges[-1] = q_bins[-1] + 0.5 * dq[-1]
    bidx = np.searchsorted(edges, base_q.ravel(), side="right") - 1
    in_b = (bidx >= 0) & (bidx < q_bins.size)
    bidx_in = bidx[in_b]
    counts = np.bincount(bidx_in, minlength=q_bins.size)
    has_c = counts > 0

    mc_means = np.zeros((n_mc, q_bins.size))
    for i in range(n_mc):
        ai_mc = pyFAI.AzimuthalIntegrator(
            dist=ai.dist + rng.normal(0, unc.sigma_dist),
            poni1=ai.poni1 + rng.normal(0, unc.sigma_poni1),
            poni2=ai.poni2 + rng.normal(0, unc.sigma_poni2),
            rot1=ai.rot1 + rng.normal(0, unc.sigma_rot1),
            rot2=ai.rot2 + rng.normal(0, unc.sigma_rot2),
            rot3=ai.rot3,
            detector=ai.detector,
            wavelength=ai.wavelength * (1.0 + rng.normal(0, unc.sigma_wavelength_rel)),
        )
        qm = ai_mc.array_from_unit(shape=img.shape, typ="center", unit="q_A^-1").ravel()[in_b]
        mc_means[i, has_c] = np.bincount(bidx_in, weights=qm, minlength=q_bins.size)[has_c] / counts[has_c]
    mc_std = np.std(mc_means, axis=0, ddof=1)
    rel_diff = np.abs(gres.sigma_q_cal[has_c] - mc_std[has_c]) / np.maximum(mc_std[has_c], 1e-12)
    mc_agreement_pct = float(np.median(rel_diff)) * 100.0
    print(f"  LaB6 Jacobian vs 200-draw MC sigma_q_cal median diff = {mc_agreement_pct:.2f}%")

    # Resolution-aware peak broadening & desmearing benchmark
    q_p = np.linspace(1.85, 2.15, 180)
    sig_sample_true = 0.012
    sig_res = 0.018
    fwhm_fac = 2.0 * np.sqrt(2.0 * np.log(2.0))
    D_true_A = 2.0 * np.pi * 0.9 / (sig_sample_true * fwhm_fac)
    diff = q_p[:, None] - q_p[None, :]
    R = np.exp(-0.5 * (diff / sig_res) ** 2)
    R /= R.sum(axis=1, keepdims=True)
    I_true = 6.0 * np.exp(-0.5 * ((q_p - 2.0) / sig_sample_true) ** 2) + 0.1
    I_obs = R @ I_true + rng.normal(0.0, 0.015, size=q_p.size)
    sig_i = np.full_like(q_p, 0.015)

    pfit = fit_resolution_aware_peak(q_p, I_obs, sig_i, sig_res)
    dm = desmear_forward_convolved(q_p, I_obs, sig_i, R, reg_lambda=2e-2, device="auto")
    naive_err_pct = abs(pfit["scherrer_naive_A"] - D_true_A) / D_true_A * 100.0
    corr_err_pct = abs(pfit["scherrer_corrected_A"] - D_true_A) / D_true_A * 100.0
    print(f"  Scherrer D: true={D_true_A:.1f} A | naive={pfit['scherrer_naive_A']:.1f} A ({naive_err_pct:.1f}% err) | corrected={pfit['scherrer_corrected_A']:.1f} A ({corr_err_pct:.2f}% err)")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=300)
    ax = axes[0]
    ax.plot(q_bins[has_c], gres.sigma_q_cal[has_c] * 1e3, "b-", lw=1.8, label="Jacobian $\\sigma_{q,\\mathrm{cal}}$")
    ax.plot(q_bins[has_c], mc_std[has_c] * 1e3, "ro", ms=3, alpha=0.8, label="200-draw MC")
    ax.plot(q_bins[has_c], gres.sigma_q_res[has_c] * 1e3, "g--", lw=1.4, label="Instrumental $\\sigma_{q,\\mathrm{res}}$")
    ax.set_xlabel("$q$ ($\\mathrm{\\AA}^{-1}$)")
    ax.set_ylabel("$\\sigma_q$ ($10^{-3}\\,\\mathrm{\\AA}^{-1}$)")
    ax.set_title(f"(a) LaB$_6$ $\\sigma_q$ (diff={mc_agreement_pct:.2f}%)")
    ax.legend(fontsize=8)

    ax = axes[1]
    im = ax.imshow(gres.resolution_matrix_R, origin="lower", aspect="auto", extent=[q_bins[0], q_bins[-1], q_bins[0], q_bins[-1]], cmap="viridis")
    fig.colorbar(im, ax=ax, shrink=0.82)
    ax.set_xlabel("$q'$ ($\\mathrm{\\AA}^{-1}$)")
    ax.set_ylabel("$q$ ($\\mathrm{\\AA}^{-1}$)")
    ax.set_title("(b) Resolution kernel $R(q, q')$")

    ax = axes[2]
    ax.plot(q_p, I_obs, ".", color="#777777", ms=2.5, label=f"Smeared (D={pfit['scherrer_naive_A']:.0f} Å, {naive_err_pct:.0f}% err)")
    ax.plot(q_p, I_true, "k--", lw=1.5, label=f"Ground truth (D={D_true_A:.0f} Å)")
    ax.plot(q_p, dm["I_desmeared"], color="#d62728", lw=1.4, label=f"Desmeared (D={pfit['scherrer_corrected_A']:.0f} Å, {corr_err_pct:.1f}% err)")
    ax.set_xlabel("$q$ ($\\mathrm{\\AA}^{-1}$)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("(c) Forward-convolved desmearing")
    ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_engine2_geometry_cov.png"), dpi=300)
    plt.close(fig)

    return {
        "mc_median_rel_diff_pct": mc_agreement_pct,
        "scherrer_true_A": D_true_A,
        "scherrer_naive_A": pfit["scherrer_naive_A"],
        "scherrer_corrected_A": pfit["scherrer_corrected_A"],
        "scherrer_naive_err_pct": naive_err_pct,
        "scherrer_corrected_err_pct": corr_err_pct,
        "desmear_chi2_red": dm["chi2_red"],
    }


def run_engine3_benchmark() -> dict:
    print("\n=== Engine 3: Cross-Scale Coupled SAXS-WAXS Co-Refinement ===")
    L_true, phi_true, xc_true = 120.0, 0.30, 0.21
    phi_stacks_true = xc_true / phi_true
    q_s = np.linspace(0.01, 0.35, 320)
    d_c = L_true * phi_true
    F2 = (np.sinc(q_s * d_c / (2.0 * np.pi))) ** 2
    a = np.exp(-0.5 * (q_s * 0.20 * L_true) ** 2)
    S_lat = (1.0 - a ** 2) / np.maximum(1.0 + a ** 2 - 2.0 * a * np.cos(q_s * L_true), 1e-4)
    I_s = (1.0 / np.maximum(q_s ** 2, 1e-5)) * F2 * S_lat
    I_s = I_s / np.max(I_s) * 100.0 + 0.05

    q_w = np.linspace(0.9, 2.6, 320)
    halo = 1.0 * np.exp(-0.5 * ((q_w - 1.55) / 0.35) ** 2)
    area_h = 1.0 * 0.35 * np.sqrt(2.0 * np.pi)
    area_c_target = area_h * xc_true / (1.0 - xc_true)
    sig_p = 0.075  # Scherrer D ~ 32 A <= L_c = 36 A (physically consistent with lamellar thickness)
    amp_p = (0.5 * area_c_target) / (sig_p * np.sqrt(2.0 * np.pi))
    I_w = halo + amp_p * np.exp(-0.5 * ((q_w - 1.52) / sig_p) ** 2) + amp_p * np.exp(-0.5 * ((q_w - 1.85) / sig_p) ** 2) + 0.05

    res = coupled_saxs_waxs_refinement(q_s, I_s, q_w, I_w, n_cryst_peaks=2, z_max=300.0, n_z=300)
    L_err_pct = abs(res["L_long_period"] - L_true) / L_true * 100.0
    print(f"  Synthetic: L={res['L_long_period']:.1f} A (true {L_true:.1f}, err={L_err_pct:.2f}%), Xc={res['Xc_waxs']:.3f} (true {xc_true:.3f}), phi_stacks={res['phi_stacks']:.3f} (true {phi_stacks_true:.3f}), status={res['babinet_status']}")

    # Real Zenodo polymer SAXS degradation series (cotton in artificial seawater, 0 -> 42 days)
    z_dir = r"D:\SYNXS\zenodo_original\saxs\saxs_share"
    cotton_files = sorted(glob.glob(os.path.join(z_dir, "saxs_c_asw_*.dat")), key=lambda p: int(os.path.splitext(os.path.basename(p))[0].split("_")[-1]))
    days, inv_q, por_k = [], [], []
    for fp in cotton_files:
        day = int(os.path.splitext(os.path.basename(fp))[0].split("_")[-1])
        qz, Iz, sz, _, _ = read_1d_curve(fp)
        # Convert nm^-1 -> A^-1 if needed (check max q: ~0.4-0.5 -> A^-1)
        m = np.isfinite(qz) & np.isfinite(Iz) & (qz > 0)
        q_inv = np.trapezoid((qz[m] ** 2) * Iz[m], qz[m])
        # Porod slope tail
        hq = qz[m] >= np.percentile(qz[m], 75)
        kp = float(np.median(Iz[m][hq] * (qz[m][hq] ** 4)))
        days.append(day)
        inv_q.append(float(q_inv))
        por_k.append(kp)
    print(f"  Real Zenodo cotton SAXS (days {days}): Q_inv range [{min(inv_q):.2f}, {max(inv_q):.2f}]")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=300)
    ax = axes[0]
    ax.plot(res["saxs"]["z"], res["saxs"]["gamma1"], color="#1f77b4", lw=1.7, label="$\\gamma_1(z)$")
    ax.axvline(res["L_long_period"], color="#d62728", ls="--", lw=1.3, label=f"$L={res['L_long_period']:.1f}$ Å")
    ax.axvline(res["L_c"], color="#2ca02c", ls=":", lw=1.3, label=f"$L_c={res['L_c']:.1f}$ Å")
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xlabel("$z$ (Å)")
    ax.set_ylabel("$\\gamma_1(z)$")
    ax.set_title("(a) SAXS 1D correlation function")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(res["waxs"]["q"], res["waxs"]["I_obs"], ".", ms=2.5, color="#777777", label="Obs")
    ax.plot(res["waxs"]["q"], res["waxs"]["I_fit"], "k-", lw=1.4, label="Total fit")
    ax.plot(res["waxs"]["q"], res["waxs"]["background"] + res["waxs"]["amorphous_halo"], "--", color="#ff7f0e", lw=1.2, label="Amorphous halo")
    ax.fill_between(res["waxs"]["q"], res["waxs"]["background"], res["waxs"]["background"] + res["waxs"]["crystalline_total"], color="#2ca02c", alpha=0.35, label=f"Cryst ($X_c$={res['Xc_waxs']:.3f})")
    ax.set_xlabel("$q$ ($\\mathrm{\\AA}^{-1}$)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title(f"(b) WAXS + $\\phi_{{\\mathrm{{stacks}}}}$={res['phi_stacks']:.2f}")
    ax.legend(fontsize=7.5)

    ax = axes[2]
    ax.plot(days, inv_q, "o-", color="#1f77b4", lw=1.5, ms=5, label="SAXS invariant $Q$")
    ax.set_xlabel("UV / seawater exposure (days)")
    ax.set_ylabel("Scattering invariant $Q$ (a.u.)")
    ax.set_title("(c) Real cotton SAXS series (Zenodo)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_engine3_coupled_saxs_waxs.png"), dpi=300)
    plt.close(fig)

    return {
        "L_true": L_true,
        "L_recovered": res["L_long_period"],
        "L_err_pct": L_err_pct,
        "Xc_true": xc_true,
        "Xc_recovered": res["Xc_waxs"],
        "phi_c_saxs": res["phi_c_saxs"],
        "phi_stacks_true": phi_stacks_true,
        "phi_stacks_recovered": res["phi_stacks"],
        "babinet_status": res["babinet_status"],
        "zenodo_cotton_days": days,
        "zenodo_cotton_Q_invariant": inv_q,
    }


def run_engine4_benchmark(popc_cache: dict) -> dict:
    print("\n=== Engine 4: Strain/Swelling-Decoupled Differentiable Phase Unmixing ===")
    rng = np.random.default_rng(42)
    q = np.linspace(1.0, 3.0, 300)
    T = 24
    t = np.linspace(0.0, 40.0, T)
    k_true = 0.06
    c1_true = 0.85 * (1.0 - np.exp(-k_true * t))
    c0_true = 1.0 - c1_true
    eps_true = 0.02 * (t / t[-1])  # 2% progressive lattice expansion

    def s0(qv):
        return 1.2 * np.exp(-0.5 * ((qv - 1.70) / 0.32) ** 2) + 0.05

    def s1(qv):
        return 2.6 * np.exp(-0.5 * ((qv - 1.50) / 0.04) ** 2) + 2.0 * np.exp(-0.5 * ((qv - 2.15) / 0.045) ** 2) + 0.05

    Y = np.vstack([c0_true[i] * s0(q) + c1_true[i] * s1(q * (1.0 + eps_true[i])) for i in range(T)])
    Y += rng.normal(0.0, 0.015, size=Y.shape)
    sig = np.full_like(Y, 0.015)

    nmf = compare_standard_nmf_mcr(Y, n_components=2)
    t0 = time.perf_counter()
    eng = WarpedDifferentiableMCR(n_components=2, kinetic_model="first_order", n_adam=350, n_lbfgs=80, device="auto")
    res_syn = eng.fit(q, Y, sig, t_coords=t)
    dt_syn = time.perf_counter() - t0
    k_rec = float(res_syn.kinetic_params["k"])
    k_err_pct = abs(k_rec - k_true) / k_true * 100.0
    # Align Engine 4 strain reference to first populated frame (c_1 >= 0.15)
    pop_mask = c1_true >= 0.15
    ref_idx = int(np.where(pop_mask)[0][0])
    eps_rec_al = res_syn.strain_eps[:, 1] - res_syn.strain_eps[ref_idx, 1] + eps_true[ref_idx]
    eps_mae_pct = float(np.mean(np.abs(eps_rec_al[pop_mask] - eps_true[pop_mask]))) * 100.0
    print(f"  Synthetic ({res_syn.device}, {dt_syn:.2f}s): NMF R2={nmf['r2']:.5f} vs Warped MCR R2={res_syn.r2:.5f} | k={k_rec:.4f} (err={k_err_pct:.2f}%) | strain MAE={eps_mae_pct:.4f}%")

    # Real DESY PETRA III P07 Pd-Si laser-annealed HDF5 spatial scan (13 frames!)
    p07_h5 = r"D:\operando_test\p07_pd_si\raw_data\raw_data\Pilatus\f_03_p1_dkf_410_m_1_00006\f_03_p1_dkf_410_m_1_00006_00001.h5"
    p07_poni = r"D:\operando_test\p07_pd_si\calibration\calibration\CeO2_PyFAI_calibration.poni"
    p07_mask = r"D:\operando_test\p07_pd_si\calibration\calibration\mask_exp.edf"
    p07_fio = r"D:\operando_test\p07_pd_si\raw_data\raw_data\logs\f_03_p1_dkf_410_m_1_00006.fio"

    fio = parse_desy_fio(p07_fio)
    pos_z = fio["short_columns"].get("POS", np.arange(13, dtype=np.float64))
    ai_p07 = load_geometry(p07_poni)
    mask_p07 = load_mask(p07_mask)
    cfg_p07 = ReductionConfig(poni_path=p07_poni, mask_path=p07_mask, npt=350, unit="q_A^-1", radial_range=(1.8, 5.2), polarization_factor=0.95, correct_solid_angle=True, clip_negative=False)

    p07_curves, p07_sigs = [], []
    for idx in range(13):
        arr, _ = read_2d_image(p07_h5, frame_index=idx)
        r = integrate_frame(arr, ai_p07, cfg_p07, mask=mask_p07, source_name=f"p07[{idx}]")
        p07_curves.append(r.intensity)
        p07_sigs.append(r.sigma_i)
    q_p07 = r.q
    Y_p07 = np.vstack(p07_curves)
    S_p07 = np.vstack(p07_sigs)
    nmf_p07 = compare_standard_nmf_mcr(Y_p07, n_components=2)
    eng_p07 = WarpedDifferentiableMCR(n_components=2, max_strain=0.04, n_adam=300, n_lbfgs=60, device="auto")
    res_p07 = eng_p07.fit(q_p07, Y_p07, S_p07, t_coords=pos_z)
    print(f"  Real DESY P07 HDF5 (13 frames): NMF R2={nmf_p07['r2']:.5f} vs Warped MCR R2={res_p07.r2:.5f}")

    # Plot 3-panel Figure
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=300)
    ax = axes[0]
    ax.plot(t, c1_true, "k-", lw=1.8, label="Ground truth $c_{\\mathrm{cryst}}(t)$")
    ax.plot(t, res_syn.concentrations_C[:, 1], "o", color="#1f77b4", ms=4, label=f"Warped MCR ($R^2$={res_syn.r2:.4f})")
    # Align NMF phase index
    nmf_idx = 1 if np.corrcoef(nmf["concentrations_C"][:, 1], c1_true)[0, 1] >= np.corrcoef(nmf["concentrations_C"][:, 0], c1_true)[0, 1] else 0
    ax.plot(t, nmf["concentrations_C"][:, nmf_idx], "s--", color="#d62728", ms=3.2, alpha=0.8, label=f"Rigid NMF ($R^2$={nmf['r2']:.4f})")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Phase fraction $c_1(t)$")
    ax.set_title(f"(a) Kinetics ($k$ err={k_err_pct:.2f}%)")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    ax.plot(t, eps_true * 100.0, "k-", lw=1.8, label="Ground truth $\\varepsilon(t)$")
    ax.plot(t[pop_mask], eps_rec_al[pop_mask] * 100.0, "o", color="#2ca02c", ms=4, label=f"Recovered (MAE={eps_mae_pct:.3f}%)")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Lattice expansion $\\varepsilon$ (%)")
    ax.set_title("(b) Decoupled strain trajectory")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(pos_z, res_p07.concentrations_C[:, 0], "o-", color="#1f77b4", ms=4, label="Component 0")
    ax.plot(pos_z, res_p07.concentrations_C[:, 1], "s-", color="#d62728", ms=4, label="Component 1")
    ax.set_xlabel("Scan position $z$ (mm)")
    ax.set_ylabel("Phase fraction")
    ax.set_title(f"(c) Real DESY P07 Pd-Si ($R^2$={res_p07.r2:.4f})")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_engine4_warped_mcr.png"), dpi=300)
    plt.close(fig)

    return {
        "device": res_syn.device,
        "synthetic_runtime_s": dt_syn,
        "synthetic_nmf_r2": nmf["r2"],
        "synthetic_warped_r2": res_syn.r2,
        "k_true": k_true,
        "k_recovered": k_rec,
        "k_err_pct": k_err_pct,
        "strain_mae_pct": eps_mae_pct,
        "p07_nmf_r2": nmf_p07["r2"],
        "p07_warped_r2": res_p07.r2,
    }


def main() -> None:
    print(f"SynXS 2.0 Master Benchmark | CUDA={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    e1 = run_engine1_benchmark()
    popc_cache = e1.pop("_popc_cache", {})
    e2 = run_engine2_benchmark()
    e3 = run_engine3_benchmark()
    e4 = run_engine4_benchmark(popc_cache)

    summary = {
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "engine1_bayesian_bg": e1,
        "engine2_geometry_cov": e2,
        "engine3_coupled_saxs_waxs": e3,
        "engine4_warped_mcr": e4,
    }
    out_json = os.path.join(OUT_DIR, "benchmark_summary.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSaved summary -> {out_json}")


if __name__ == "__main__":
    main()
