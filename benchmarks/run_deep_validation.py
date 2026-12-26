# -*- coding: utf-8 -*-
"""
SynXS 2.0 Deep Empirical Validation Suite (4 Publication-Grade Real-Data Proofs):

- Proof A (`fig_proofA_ceo2_dkf409_desmearing.png`):
    Empirical Caglioti instrumental resolution calibrated from REAL DESY P07 CeO2
    (`1_CeO2_f12_5001_scan_ave_3.xy`) -> applied to REAL as-grown Pd `dkf409`
    (`3_f_12_s_2_p2_dkf409_pd_20nm_00002_scan_bkg_0.xy`) via Williamson-Hall &
    resolution-corrected Scherrer -> compared DIRECTLY against official Profex/BGMN
    `GrainSize = 15.34 +/- 0.31 nm`!

- Proof B (`fig_proofB_popc_zinger_bilayer.png`):
    Real POPC SAXS 2D dynamic zinger removal (eliminating the real q ≈ 0.52 A^-1 detector spike!)
    + Frame QC + Engine 1 Bayesian water subtraction + 3-slab lipid bilayer fit.

- Proof C (`fig_proofC_p07_blind_monitor.png`):
    Real DESY P07 2D polar cake & azimuthal anisotropy + hardware-monitor blind check
    comparing `.fio` VFC01 fluctuations against high-q background intensity.

- Proof D (`fig_proofD_identifiability_phase_diagram.png`):
    RTX 5060 CUDA Identifiability Phase Diagram (strain 0-5% x noise) comparing
    `WarpedDifferentiableMCR` vs iterative `MCR-ALS` vs rigid `NMF`, plus K=3 sequential
    reaction benchmark.
"""

from __future__ import annotations

import glob
import json
import os
import sys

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

from synxs2.background import FrameQualityController, SelfCalibratingBayesianBG
from synxs2.io import load_geometry, load_mask, parse_desy_fio, read_1d_curve, read_2d_image
from synxs2.reduction import (
    ReductionConfig,
    apply_dynamic_zinger_mask,
    calibrate_empirical_resolution,
    decompose_azimuthal_harmonics,
    fit_pvoigt_peak_window,
    integrate_cake_2d,
    integrate_frame,
    williamson_hall_analysis,
)
from synxs2.saxs_models import SAXSModelFitter
from synxs2.unmixing import (
    WarpedDifferentiableMCR,
    generate_shifted_benchmark_series,
    run_identifiability_phase_diagram,
    run_mcr_als,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

P07_ROOT = r"D:\operando_test\p07_pd_si"
WL_P07 = 0.168746
CEO2_XY = os.path.join(P07_ROOT, "data_analysis_zenodo", "data_analysis", "Profex_CeO2_calibrant_example", "1_CeO2_f12_5001_scan_ave_3.xy")
DKF409_XY = os.path.join(P07_ROOT, "data_analysis_zenodo", "data_analysis", "Pd_as_grown", "3_f_12_s_2_p2_dkf409_pd_20nm_00002_scan_bkg_0.xy")

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def run_proof_a_ceo2_dkf409() -> dict:
    print("\n=== Proof A: Real CeO2 -> dkf409 Empirical Caglioti & Williamson-Hall vs Profex ===")
    tth_c, I_c, s_c, _, _ = read_1d_curve(CEO2_XY)
    q_c = (4.0 * np.pi / WL_P07) * np.sin(np.radians(tth_c) / 2.0)
    # CeO2 (Fm-3m, a = 5.4116 A) Bragg reflections
    a_ceo2 = 5.4116
    hkl_ceo2 = [(1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1), (2, 2, 2), (4, 0, 0), (3, 3, 1), (4, 2, 0), (4, 2, 2)]
    q_ceo2 = [float((2.0 * np.pi / a_ceo2) * np.sqrt(h*h + k*k + l*l)) for h, k, l in hkl_ceo2]
    cal = calibrate_empirical_resolution(q_c, I_c, q_ceo2, sigma_i=s_c, half_window=0.09, min_r2=0.80)
    print(f"  CeO2 Caglioti ({cal.peaks_q.size} peaks): U={cal.u:.3e}, V={cal.v:.3e}, W={cal.w:.3e}, median FWHM_inst={np.median(cal.peaks_fwhm):.4f} A^-1")

    tth_p, I_p, s_p, _, _ = read_1d_curve(DKF409_XY)
    q_p = (4.0 * np.pi / WL_P07) * np.sin(np.radians(tth_p) / 2.0)
    a_pd = 3.89169
    hkl_pd = [(1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1)]
    pq_pd, pf_pd = [], []
    for h, k, l in hkl_pd:
        qg = float((2.0 * np.pi / a_pd) * np.sqrt(h*h + k*k + l*l))
        try:
            fp = fit_pvoigt_peak_window(q_p, I_p, s_p, qg, half_window=0.14)
            if fp["r2"] > 0.85:
                pq_pd.append(fp["q0"])
                pf_pd.append(fp["fwhm"])
        except Exception:
            continue

    wh_q = williamson_hall_analysis(pq_pd, pf_pd, cal, deconv_mode="quadrature")
    wh_v = williamson_hall_analysis(pq_pd, pf_pd, cal, deconv_mode="voigt")
    profex_gs = 15.34
    print(f"  dkf409 ({len(pq_pd)} peaks) vs Profex={profex_gs:.2f}+/-0.31 nm:")
    print(f"    Naive Scherrer median : {wh_q['scherrer_naive_median_nm']:.2f} nm")
    print(f"    Corrected Scherrer    : {wh_q['scherrer_corrected_median_nm']:.2f} nm (quad) | {wh_v['scherrer_corrected_median_nm']:.2f} nm (voigt)")
    print(f"    Williamson-Hall D     : {wh_q['domain_size_nm']:.2f} nm (quad, microstrain={wh_q['microstrain_pct']:.3f}%) | {wh_v['domain_size_nm']:.2f} nm (voigt)")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=300)
    ax = axes[0]
    q_line = np.linspace(cal.peaks_q.min(), cal.peaks_q.max(), 100)
    ax.errorbar(cal.peaks_q, cal.peaks_fwhm, yerr=cal.peaks_fwhm_err, fmt="o", ms=4.5, color="#0072B2", label="CeO$_2$ measured peaks")
    ax.plot(q_line, cal.fwhm_at(q_line), "-", lw=1.6, color="#D55E00", label="Caglioti fit")
    ax.set_xlabel("$q$ ($\\mathrm{\\AA}^{-1}$)"); ax.set_ylabel("FWHM$_{\\mathrm{inst}}$ ($\\mathrm{\\AA}^{-1}$)")
    ax.set_title("(a) DESY P07 CeO$_2$ resolution"); ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(wh_q["peaks_q"], wh_q["fwhm_obs"], "s--", ms=5, color="#64748b", label="Observed FWHM")
    ax.plot(wh_q["peaks_q"], wh_q["fwhm_inst"], "^:", ms=5, color="#009E73", label="CeO$_2$ FWHM$_{\\mathrm{inst}}$")
    ax.plot(wh_q["peaks_q"], wh_q["beta_sample"], "o-", ms=5, color="#0072B2", label="Sample $\\beta_s$ (quad)")
    q_wh = np.linspace(min(pq_pd), max(pq_pd), 50)
    ax.plot(q_wh, wh_q["slope_microstrain"] * q_wh + wh_q["intercept"], "-", lw=1.3, color="#D55E00", label=f"WH fit (D={wh_q['domain_size_nm']:.1f} nm)")
    ax.set_xlabel("$q$ ($\\mathrm{\\AA}^{-1}$)"); ax.set_ylabel("FWHM ($\\mathrm{\\AA}^{-1}$)")
    ax.set_title("(b) dkf409 Williamson-Hall"); ax.legend(fontsize=7.3)

    ax = axes[2]
    labels = ["Profex/BGMN\n(official)", "Naive\nScherrer", "Corr. Scherrer\n(quad)", "WH Domain\n(quad)"]
    vals = [profex_gs, wh_q["scherrer_naive_median_nm"], wh_q["scherrer_corrected_median_nm"], min(wh_q["domain_size_nm"], 60.0)]
    cols = ["#000000", "#94a3b8", "#0072B2", "#009E73"]
    ax.bar(labels, vals, color=cols, alpha=0.88)
    ax.axhline(profex_gs, color="#D55E00", ls="--", lw=1.1)
    ax.set_ylabel("Domain / grain size (nm)")
    ax.set_title("(c) Benchmark vs Profex (15.34 nm)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_proofA_ceo2_dkf409_desmearing.png"), dpi=300)
    plt.close(fig)

    return {
        "ceo2_n_peaks": int(cal.peaks_q.size),
        "caglioti_u": cal.u, "caglioti_v": cal.v, "caglioti_w": cal.w,
        "profex_grain_size_nm": profex_gs,
        "naive_scherrer_nm": wh_q["scherrer_naive_median_nm"],
        "corrected_scherrer_quad_nm": wh_q["scherrer_corrected_median_nm"],
        "corrected_scherrer_voigt_nm": wh_v["scherrer_corrected_median_nm"],
        "wh_domain_quad_nm": wh_q["domain_size_nm"],
        "wh_domain_voigt_nm": wh_v["domain_size_nm"],
        "wh_microstrain_pct": wh_q["microstrain_pct"],
    }


def run_proof_b_popc_zinger_bilayer() -> dict:
    print("\n=== Proof B: Real POPC 2D Dynamic Zinger Masking, QC & 3-Slab Bilayer Fit ===")
    popc_root = r"D:\SYNXS\popc"
    ai = load_geometry(os.path.join(popc_root, "calib.poni"))
    mask = load_mask(os.path.join(popc_root, "mask.edf"))
    cfg = ReductionConfig(poni_path=os.path.join(popc_root, "calib.poni"), npt=260, unit="q_A^-1", polarization_factor=0.95, correct_solid_angle=True, clip_negative=False)

    popc_files = sorted(glob.glob(os.path.join(popc_root, "popc", "*.tif")))
    water_files = sorted(glob.glob(os.path.join(popc_root, "water", "*.tif")))

    # Average 100 frames for raw vs dynamically zinger-cleaned comparison
    n_bin = 100
    raw_acc, clean_acc = [], []
    total_zingers = 0
    for fp in popc_files[:n_bin]:
        img, _ = read_2d_image(fp)
        dres = apply_dynamic_zinger_mask(img, ai, cfg, static_mask=mask, sigma_thresh=5.0, min_abs_excess=1.5)
        raw_acc.append(dres.result_raw.intensity)
        clean_acc.append(dres.result_clean.intensity)
        total_zingers += dres.n_outlier_pixels
    q = dres.result_clean.q
    I_raw = np.mean(raw_acc, axis=0)
    I_clean = np.mean(clean_acc, axis=0)

    # Water reference average (100 frames sampled across folder)
    w_acc = []
    for fp in water_files[::20][:100]:
        img, _ = read_2d_image(fp)
        dres_w = apply_dynamic_zinger_mask(img, ai, cfg, static_mask=mask, sigma_thresh=5.0, min_abs_excess=1.5)
        w_acc.append(dres_w.result_clean.intensity)
    I_water = np.mean(w_acc, axis=0)
    sig_clean = np.maximum(np.std(clean_acc, axis=0) / np.sqrt(n_bin), 1e-4)

    q_keep = (q >= 0.03) & (q <= 0.55)
    bg = SelfCalibratingBayesianBG(high_q_range=(0.30, 0.54), device="auto").fit_subtract(q[q_keep], I_clean[q_keep], sig_clean[q_keep], I_water[q_keep])
    q_s = bg.q
    I_net = bg.I_net
    sig_net = bg.sigma_net

    # Fit unilamellar 3-slab lipid bilayer model over [0.04, 0.30] A^-1
    m_fit = (q_s >= 0.04) & (q_s <= 0.30)
    fitter = SAXSModelFitter("lamellar_bilayer_3slab")
    fres = fitter.fit(
        q_s[m_fit], I_net[m_fit], sig_net[m_fit],
        initial={"scale": 1e-6, "d_head": 8.0, "d_tail": 14.0, "rho_ratio": -0.5, "bg": 0.0},
        fixed={"n_layers": 1.0, "d_spacing": 65.0, "caille_eta": 0.1},
        bounds={"scale": (1e-10, 1.0), "d_head": (4.0, 15.0), "d_tail": (8.0, 22.0), "rho_ratio": (-2.0, 0.0), "bg": (-0.01, 0.01)},
    )
    d_hh = 2.0 * (fres.params["d_tail"] + 0.5 * fres.params["d_head"])
    d_tot = 2.0 * (fres.params["d_tail"] + fres.params["d_head"])
    # Check spike suppression around q = 0.50 - 0.54 A^-1
    m_spk = (q >= 0.50) & (q <= 0.54)
    raw_spk = float(np.max(I_raw[m_spk]))
    cln_spk = float(np.max(I_clean[m_spk]))
    print(f"  Dynamic zingers masked ({n_bin} frames): {total_zingers} px | spike @0.52 A^-1: {raw_spk:.4f} -> {cln_spk:.4f}")
    print(f"  POPC 3-slab ULV fit: d_HH={d_hh:.1f} A, d_tot={d_tot:.1f} A, d_head={fres.params['d_head']:.2f} A, d_tail={fres.params['d_tail']:.2f} A, rho_ratio={fres.params['rho_ratio']:.3f}, chi2_red={fres.chi2_red:.3f}, R2={fres.r2:.4f}")

    # Frame QC across the raw frames
    qc = FrameQualityController(epochs=40, device="auto").analyze(q[q_keep], np.asarray(raw_acc)[:, q_keep])
    print(f"  Frame QC ({n_bin} POPC frames): flagged={qc.n_flagged}/{qc.n_total} | {qc.tag_counts}")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=300)
    ax = axes[0]
    ax.plot(q[q_keep], I_raw[q_keep], color="#94a3b8", lw=1.0, label="Static mask only")
    ax.plot(q[q_keep], I_clean[q_keep], color="#0072B2", lw=1.2, label=f"Dynamic mask ({total_zingers} px)")
    ax.set_xlabel("$q$ ($\\mathrm{\\AA}^{-1}$)"); ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("(a) Real POPC zinger removal"); ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(q_s[m_fit], I_net[m_fit], "o", ms=3, color="#64748b", label="Bayesian net POPC")
    ax.plot(fres.q, fres.I_fit, "-", lw=1.7, color="#D55E00", label=f"3-slab ULV ($d_{{HH}}$={d_hh:.1f} Å)")
    ax.axhline(0, color="k", ls=":", lw=0.6)
    ax.set_xlabel("$q$ ($\\mathrm{\\AA}^{-1}$)"); ax.set_ylabel("Net intensity (a.u.)")
    ax.set_title(f"(b) 3-slab bilayer fit ($R^2$={fres.r2:.3f})"); ax.legend(fontsize=8)

    ax = axes[2]
    ax.bar(np.arange(qc.n_total), qc.features["zinger_zscore"], color=["#15803d" if t == "Normal" else "#d97706" for t in qc.tags])
    ax.set_xlabel(f"Frame index (POPC first {n_bin})"); ax.set_ylabel("Zinger spike z-score")
    ax.set_title(f"(c) Frame QC ({qc.n_flagged}/{qc.n_total} flagged)")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_proofB_popc_zinger_bilayer.png"), dpi=300)
    plt.close(fig)

    return {
        "total_zingers_masked": int(total_zingers),
        "spike_052_raw": raw_spk,
        "spike_052_clean": cln_spk,
        "bilayer_params": fres.params,
        "bilayer_d_hh_A": float(d_hh),
        "bilayer_d_tot_A": float(d_tot),
        "bilayer_chi2_red": float(fres.chi2_red),
        "bilayer_r2": fres.r2,
        "qc_tag_counts": qc.tag_counts,
        "qc_n_flagged": qc.n_flagged,
    }


def run_proof_c_p07_cake_and_monitor() -> dict:
    print("\n=== Proof C: DESY P07 2D Polar Cake Anisotropy & Hardware-Monitor Check ===")
    h5_p = os.path.join(P07_ROOT, "raw_data", "raw_data", "Pilatus", "f_03_p1_dkf_410_m_1_00006", "f_03_p1_dkf_410_m_1_00006_00001.h5")
    poni_p = os.path.join(P07_ROOT, "calibration", "calibration", "CeO2_PyFAI_calibration.poni")
    mask_p = os.path.join(P07_ROOT, "calibration", "calibration", "mask_exp.edf")
    fio_p = os.path.join(P07_ROOT, "raw_data", "raw_data", "logs", "f_03_p1_dkf_410_m_1_00006.fio")

    ai = load_geometry(poni_p)
    mask = load_mask(mask_p)
    img, _ = read_2d_image(h5_p, frame_index=6)
    cake = integrate_cake_2d(img, ai, npt_rad=300, npt_azim=180, mask=mask, radial_range=(2.0, 5.5))
    aniso = decompose_azimuthal_harmonics(cake)
    print(f"  dkf410 frame 6 cake: global AI={aniso.global_anisotropy_index:.3f}, chi0={aniso.global_chi0_deg:.1f} deg, anisotropic={aniso.is_anisotropic}")

    fio = parse_desy_fio(fio_p)
    vfc01 = fio["short_columns"]["VFC01"]
    pos_z = fio["short_columns"]["POS"]
    vfc_norm = vfc01 / np.median(vfc01)

    hq_means = []
    cfg = ReductionConfig(poni_path=poni_p, npt=200, unit="q_A^-1", radial_range=(2.0, 5.5), clip_negative=False)
    for i in range(len(vfc01)):
        im_i, _ = read_2d_image(h5_p, frame_index=i)
        r = integrate_frame(im_i, ai, cfg, mask=mask)
        hq_means.append(float(np.mean(r.intensity[(r.q >= 3.8) & (r.q <= 4.2)])))
    hq_norm = np.asarray(hq_means) / np.median(hq_means)
    rel_track = float(np.mean(np.abs(hq_norm - vfc_norm))) * 100.0
    print(f"  Hardware VFC01 vs blind high-q median tracking diff: {rel_track:.2f}%")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=300)
    ax = axes[0]
    im = ax.imshow(np.log10(np.maximum(cake.intensity_2d, 0.0) + 1.0), aspect="auto", origin="lower", extent=[cake.q[0], cake.q[-1], cake.chi_deg[0], cake.chi_deg[-1]], cmap="viridis")
    fig.colorbar(im, ax=ax, shrink=0.82)
    ax.set_xlabel("$q$ ($\\mathrm{\\AA}^{-1}$)"); ax.set_ylabel("Azimuth $\\chi$ (deg)")
    ax.set_title("(a) P07 dkf410 2D polar cake")

    ax = axes[1]
    ax.plot(aniso.q, aniso.anisotropy_index, color="#D55E00", lw=1.3)
    ax.axhline(0.15, color="#334155", ls="--", lw=0.9, label="Anisotropy threshold")
    ax.set_xlabel("$q$ ($\\mathrm{\\AA}^{-1}$)"); ax.set_ylabel("Anisotropy Index")
    ax.set_title(f"(b) Global AI={aniso.global_anisotropy_index:.3f}"); ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(pos_z, vfc_norm, "k-s", ms=4.5, lw=1.5, label="Hardware VFC01 (.fio)")
    ax.plot(pos_z, hq_norm, "o--", color="#0072B2", ms=4.5, lw=1.4, label=f"High-$q$ self-norm (diff={rel_track:.2f}%)")
    ax.set_xlabel("Scan position $z$ (mm)"); ax.set_ylabel("Normalized flux")
    ax.set_title("(c) Blind monitor vs hardware"); ax.legend(fontsize=7.8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_proofC_p07_blind_monitor.png"), dpi=300)
    plt.close(fig)

    return {
        "global_anisotropy_index": aniso.global_anisotropy_index,
        "global_chi0_deg": aniso.global_chi0_deg,
        "is_anisotropic": aniso.is_anisotropic,
        "monitor_tracking_diff_pct": rel_track,
    }


def run_proof_d_identifiability_phase_diagram() -> dict:
    print("\n=== Proof D: RTX 5060 Identifiability Phase Diagram (Warped vs MCR-ALS vs NMF) ===")
    pd = run_identifiability_phase_diagram(
        strains_pct=[0.0, 1.0, 2.0, 3.5, 5.0],
        noise_sigmas=[0.005, 0.015, 0.035],
        n_frames=18,
        n_q=200,
        n_adam=220,
        n_lbfgs=50,
        device="auto",
    )
    print(f"  Phase diagram complete on {pd.device}!")
    for i, sp in enumerate(pd.strains_pct):
        print(f"    strain={sp:3.1f}% (mid noise): NMF R2={pd.nmf_r2[i,1]:.4f} | MCR-ALS R2={pd.als_r2[i,1]:.4f} | Warped R2={pd.warped_r2[i,1]:.4f} | strain MAE={pd.warped_strain_mae_pct[i,1]:.3f}%")

    # K=3 sequential reaction check
    q3, t3, Y3, s3, C3_true, e3_true = generate_shifted_benchmark_series(n_components=3, strain_max=0.03, noise_sigma=0.012, n_frames=20, n_q=220)
    w3 = WarpedDifferentiableMCR(n_components=3, max_strain=0.06, n_warmup_rigid=30, n_adam=300, n_lbfgs=60, device="auto").fit(q3, Y3, s3, t_coords=t3)
    als3 = run_mcr_als(Y3, n_components=3, closure=True, max_iter=100)
    print(f"  K=3 sequential (3% strain): MCR-ALS R2={als3.r2:.4f} vs Warped MCR R2={w3.r2:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=300)
    ax = axes[0]
    im = ax.imshow(pd.warped_r2 - pd.als_r2, origin="lower", aspect="auto", cmap="RdYlGn", vmin=-0.005, vmax=0.06)
    ax.set_xticks(range(len(pd.noise_sigmas))); ax.set_xticklabels([f"{x:.3f}" for x in pd.noise_sigmas])
    ax.set_yticks(range(len(pd.strains_pct))); ax.set_yticklabels([f"{x:.1f}%" for x in pd.strains_pct])
    ax.set_xlabel("Noise $\\sigma$"); ax.set_ylabel("Max lattice strain")
    ax.set_title("(a) $\\Delta R^2$ (Warped $-$ MCR-ALS)")
    fig.colorbar(im, ax=ax, shrink=0.82)
    for i in range(len(pd.strains_pct)):
        for j in range(len(pd.noise_sigmas)):
            ax.text(j, i, f"{(pd.warped_r2[i,j]-pd.als_r2[i,j])*100:+.1f}%", ha="center", va="center", fontsize=7.5)

    ax = axes[1]
    ax.plot(pd.strains_pct, pd.nmf_r2[:, 1], "s--", color="#D55E00", label="Rigid NMF")
    ax.plot(pd.strains_pct, pd.als_r2[:, 1], "^:", color="#CC79A7", label="Iterative MCR-ALS")
    ax.plot(pd.strains_pct, pd.warped_r2[:, 1], "o-", color="#0072B2", lw=1.8, label="SynXS 2.0 Warped MCR")
    ax.set_xlabel("Max lattice strain (%)"); ax.set_ylabel("Reconstruction $R^2$")
    ax.set_title("(b) Collapse of rigid methods vs strain"); ax.legend(fontsize=8)

    ax = axes[2]
    colors = ["#0072B2", "#009E73", "#D55E00"]
    for k in range(3):
        ax.plot(t3, C3_true[:, k], "-", color=colors[k], lw=1.5, alpha=0.65, label=f"True phase {k}" if k == 0 else None)
        # Match best component
        idx_m = int(np.argmax([np.corrcoef(w3.concentrations_C[:, m], C3_true[:, k])[0, 1] for m in range(3)]))
        ax.plot(t3, w3.concentrations_C[:, idx_m], "o", color=colors[k], ms=3.5)
    ax.set_xlabel("Time (min)"); ax.set_ylabel("Phase fraction")
    ax.set_title(f"(c) $K=3$ A→B→C (3% strain, $R^2$={w3.r2:.4f})")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_proofD_identifiability_phase_diagram.png"), dpi=300)
    plt.close(fig)

    out = pd.to_dict()
    out["k3_als_r2"] = als3.r2
    out["k3_warped_r2"] = w3.r2
    return out


def main() -> None:
    print(f"SynXS 2.0 Deep Empirical Validation | CUDA={torch.cuda.is_available()}")
    summary = {
        "proofA_ceo2_dkf409": run_proof_a_ceo2_dkf409(),
        "proofB_popc_zinger_bilayer": run_proof_b_popc_zinger_bilayer(),
        "proofC_p07_cake_monitor": run_proof_c_p07_cake_and_monitor(),
        "proofD_identifiability": run_proof_d_identifiability_phase_diagram(),
    }
    out_json = os.path.join(OUT_DIR, "deep_validation_summary.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSaved -> {out_json}")


if __name__ == "__main__":
    main()
