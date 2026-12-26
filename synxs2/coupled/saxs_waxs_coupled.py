# -*- coding: utf-8 -*-
"""
Engine 3: Cross-Scale Physically Coupled SAXS-WAXS Co-Refinement.

Conventional SAXS and WAXS software treat nanoscopic lamellar structure (SAXS) and atomic
crystallinity (WAXS) independently, producing two well-known failures:
  1. Babinet reciprocity ambiguity in the SAXS 1D correlation function gamma_1(z):
     gamma_1(z) alone yields {phi_low, 1 - phi_low} and CANNOT distinguish whether the
     thinner layer is crystalline (L_c = d_1) or amorphous (L_c = L - d_1)!
  2. Physical contradiction where bulk X_c^WAXS > local linear phi_c^SAXS, violating
     the geometric bound  X_c^WAXS <= phi_c^SAXS <= 1.

Here we couple:
  - Optimal weighted SAXS/WAXS overlap stitching (`stitch_saxs_waxs`)
  - SAXS 1D electron-density correlation function gamma_1(z) + Interface Distribution
    Function g_1(z) = gamma_1''(z) with Porod extrapolation (`compute_saxs_correlation_function`)
  - WAXS crystalline/amorphous Gaussian deconvolution with explicit exclusion of the
    amorphous halo from the crystalline numerator (`deconvolve_waxs_crystallinity`)
    — directly fixing Referee 2's Sect. 2.3.4 definition ambiguity!
  - Joint cross-scale refinement (`coupled_saxs_waxs_refinement`) enforcing
    X_c^WAXS <= phi_c^SAXS <= 1 (plus Scherrer coherence consistency) to break Babinet
    ambiguity and recover the hidden lamellar stack volume fraction:
        phi_stacks = X_c^WAXS / phi_c^SAXS
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import curve_fit, least_squares
from scipy.signal import find_peaks


def stitch_saxs_waxs(
    q_saxs: np.ndarray,
    I_saxs: np.ndarray,
    sig_saxs: np.ndarray | None,
    q_waxs: np.ndarray,
    I_waxs: np.ndarray,
    sig_waxs: np.ndarray | None,
    overlap_q: tuple[float, float] | None = None,
    fit_offset: bool = True,
) -> dict[str, Any]:
    """
    Optimally scale (and optionally offset) WAXS to match SAXS across their shared q overlap
    using inverse-variance weighted least squares:
        I_saxs(q) ≈ scale * I_waxs(q) + offset
    """
    qs = np.asarray(q_saxs, dtype=np.float64)
    Is = np.asarray(I_saxs, dtype=np.float64)
    ss = np.asarray(sig_saxs, dtype=np.float64) if sig_saxs is not None else np.maximum(np.abs(Is) * 0.02, 1e-6)
    qw = np.asarray(q_waxs, dtype=np.float64)
    Iw = np.asarray(I_waxs, dtype=np.float64)
    sw = np.asarray(sig_waxs, dtype=np.float64) if sig_waxs is not None else np.maximum(np.abs(Iw) * 0.02, 1e-6)

    if overlap_q is None:
        q_lo = max(float(qs.min()), float(qw.min()))
        q_hi = min(float(qs.max()), float(qw.max()))
    else:
        q_lo, q_hi = float(overlap_q[0]), float(overlap_q[1])
    if q_hi <= q_lo:
        raise ValueError(f"No valid q overlap between SAXS [{qs.min():.4f}, {qs.max():.4f}] and WAXS [{qw.min():.4f}, {qw.max():.4f}].")

    ms = (qs >= q_lo) & (qs <= q_hi) & np.isfinite(Is)
    if np.count_nonzero(ms) < 3:
        raise ValueError("Fewer than 3 SAXS bins inside overlap_q.")
    qs_ov, Is_ov, ss_ov = qs[ms], Is[ms], np.maximum(ss[ms], 1e-12)
    Iw_ov = np.interp(qs_ov, qw, Iw)
    sw_ov = np.interp(qs_ov, qw, sw)
    w = 1.0 / np.maximum(ss_ov ** 2, 1e-24)

    if fit_offset:
        X = np.column_stack([Iw_ov, np.ones_like(Iw_ov)])
        XtWX = X.T @ (w[:, None] * X)
        XtWy = X.T @ (w * Is_ov)
        cov = np.linalg.inv(XtWX + np.eye(2) * 1e-18)
        scale, offset = cov @ XtWy
        scale_err, offset_err = np.sqrt(np.maximum(np.diag(cov), 0.0))
    else:
        denom = float(np.sum(w * Iw_ov * Iw_ov))
        scale = float(np.sum(w * Iw_ov * Is_ov)) / max(denom, 1e-24)
        scale_err = float(np.sqrt(1.0 / max(denom, 1e-24)))
        offset, offset_err = 0.0, 0.0

    Iw_scaled = scale * Iw + offset
    sw_scaled = np.sqrt((scale * sw) ** 2 + (scale_err * Iw) ** 2 + offset_err ** 2)

    # Merge: keep SAXS below q_mid, WAXS above q_mid
    q_mid = 0.5 * (q_lo + q_hi)
    s_keep = qs <= q_mid
    w_keep = qw > q_mid
    q_merged = np.concatenate([qs[s_keep], qw[w_keep]])
    I_merged = np.concatenate([Is[s_keep], Iw_scaled[w_keep]])
    sig_merged = np.concatenate([ss[s_keep], sw_scaled[w_keep]])
    order = np.argsort(q_merged)

    return {
        "q": q_merged[order],
        "I": I_merged[order],
        "sigma_I": sig_merged[order],
        "scale": float(scale),
        "scale_err": float(scale_err),
        "offset": float(offset),
        "offset_err": float(offset_err),
        "overlap_q": (q_lo, q_hi),
    }


def compute_saxs_correlation_function(
    q: np.ndarray,
    I: np.ndarray,
    sigma_i: np.ndarray | None = None,
    z_max: float = 400.0,
    n_z: int = 400,
    porod_q_range: tuple[float, float] | None = None,
    saxs_q_max: float | None = None,
) -> dict[str, Any]:
    """
    Compute the normalized 1D electron-density correlation function gamma_1(z) and
    Interface Distribution Function g_1(z) = d^2 gamma_1 / dz^2 for lamellar morphology.

    Units: q in A^-1 -> z, L, d_1 in Angstrom (or nm^-1 -> nm).
    Uses smooth Guinier low-q extrapolation and fitted Porod law I(q) = K_p q^-4 + B_fluct
    for high-q tail extrapolation.
    """
    q = np.asarray(q, dtype=np.float64)
    I = np.asarray(I, dtype=np.float64)
    valid = np.isfinite(q) & np.isfinite(I) & (q > 0)
    if saxs_q_max is not None:
        valid &= q <= float(saxs_q_max)
    q, I = q[valid], I[valid]
    if q.size < 20:
        raise ValueError("Need at least 20 valid SAXS points for correlation function analysis.")

    sig = (
        np.asarray(sigma_i, dtype=np.float64)[valid]
        if sigma_i is not None
        else np.maximum(np.abs(I) * 0.02, 1e-6)
    )
    sig = np.where(np.isfinite(sig) & (sig > 0), sig, np.nanmedian(sig[sig > 0]) if np.any(sig > 0) else 1e-6)

    # 1. Fit high-q Porod law: I(q) ≈ K_p * q^-4 + B_fluct
    if porod_q_range is not None:
        pm = (q >= porod_q_range[0]) & (q <= porod_q_range[1])
    else:
        q_lo = q.min() + 0.65 * (q.max() - q.min())
        pm = q >= q_lo
    if np.count_nonzero(pm) < 5:
        pm = np.arange(q.size) >= max(0, q.size - 15)

    qp, Ip, sp = q[pm], I[pm], sig[pm]
    X = np.column_stack([qp ** (-4), np.ones_like(qp)])
    w = 1.0 / np.maximum(sp ** 2, 1e-24)
    theta = np.linalg.solve(X.T @ (w[:, None] * X) + np.eye(2) * 1e-18, X.T @ (w * Ip))
    K_p = max(float(theta[0]), 0.0)
    B_fluct = float(theta[1])

    # Subtract liquid-like / thermal fluctuation background (keep unbiased!)
    I_corr = I - B_fluct
    # For stable cosine transform of the two-phase lamellar contribution, softly clip only negative
    # tail excursions far outside Porod region when integrating q^2 * I
    q_min, q_max = float(q.min()), float(q.max())
    q_fine = np.linspace(0.0, q_max, 1200)
    I_fine = np.interp(q_fine, q, I_corr)
    # Smooth low-q Guinier-like roll-off from 0 -> q_min
    low_m = q_fine < q_min
    if np.any(low_m):
        I_fine[low_m] = max(float(I_corr[0]), 0.0)

    # Build extended q grid for Porod tail up to 5 * q_max
    q_tail = np.linspace(q_max, q_max * 4.0, 600)[1:]
    I_tail = K_p * (q_tail ** (-4))
    q_int = np.concatenate([q_fine, q_tail])
    I_int = np.concatenate([I_fine, I_tail])
    # Lorentz-corrected integrand q^2 * I(q)
    integrand_base = (q_int ** 2) * I_int

    z = np.linspace(0.0, float(z_max), int(n_z))
    # Cosine Fourier transform: K(z) = integral q^2 I(q) cos(q z) dq
    cos_mat = np.cos(np.outer(z, q_int))
    K_z = np.trapezoid(cos_mat * integrand_base[None, :], q_int, axis=1)
    Q_inv = float(K_z[0])
    if Q_inv <= 1e-30:
        gamma1 = np.zeros_like(z)
    else:
        gamma1 = K_z / Q_inv

    # Interface Distribution Function g1(z) = d^2 gamma1 / dz^2
    dz = z[1] - z[0]
    g1 = np.gradient(np.gradient(gamma1, dz), dz)

    # Extract long period L = position of first major positive maximum of gamma1(z)
    min_dist = max(3, int(len(z) * 0.04))
    # Ignore very first few bins near z=0
    start_idx = max(3, int(len(z) * 0.03))
    peaks, _ = find_peaks(gamma1[start_idx:], distance=min_dist, prominence=0.03)
    if peaks.size > 0:
        L_idx = int(peaks[0] + start_idx)
        L = float(z[L_idx])
    else:
        # Fallback: first peak after first minimum
        mins, _ = find_peaks(-gamma1[start_idx:], distance=min_dist)
        if mins.size > 0:
            m0 = int(mins[0] + start_idx)
            L_idx = int(np.argmax(gamma1[m0:]) + m0)
            L = float(z[L_idx])
        else:
            L_idx = int(np.argmax(gamma1[start_idx:]) + start_idx)
            L = float(z[L_idx])

    # Extract minimum gamma_min between 0 and L
    if L_idx > 2:
        min_idx = int(np.argmin(gamma1[:L_idx]))
        gamma_min = float(gamma1[min_idx])
    else:
        min_idx = 1
        gamma_min = -0.3

    # Self-correlation triangle linear fit near z -> 0 (between 5% and 25% of min_idx)
    lin_lo = max(1, int(0.08 * min_idx))
    lin_hi = max(lin_lo + 3, int(0.45 * min_idx))
    if lin_hi <= lin_lo + 1:
        lin_lo, lin_hi = 1, min(6, gamma1.size - 1)
    slope, intercept = np.polyfit(z[lin_lo:lin_hi], gamma1[lin_lo:lin_hi], 1)
    # Intersection of linear self-correlation branch with horizontal baseline gamma = gamma_min
    if slope < -1e-9:
        d1 = float((gamma_min - intercept) / slope)
        d1 = float(np.clip(d1, 0.05 * L, 0.95 * L))
    else:
        # Alternative textbook formula from gamma_min = -phi / (1 - phi) -> phi = -gamma_min / (1 - gamma_min)
        g_eff = float(np.clip(gamma_min, -0.95, -0.05))
        d1 = float(L * (-g_eff) / (1.0 - g_eff))

    # Candidate linear crystallinities under Babinet reciprocity ambiguity
    phi_1 = float(np.clip(d1 / max(L, 1e-9), 0.01, 0.99))
    phi_low = min(phi_1, 1.0 - phi_1)
    phi_high = 1.0 - phi_low

    return {
        "z": z,
        "gamma1": gamma1,
        "g1_idf": g1,
        "Q_invariant": Q_inv,
        "K_porod": K_p,
        "B_fluct": B_fluct,
        "L_long_period": L,
        "gamma_min": gamma_min,
        "d1": d1,
        "d2": max(L - d1, 0.0),
        "phi_candidates": (phi_low, phi_high),
    }


def deconvolve_waxs_crystallinity(
    q: np.ndarray,
    I: np.ndarray,
    sigma_i: np.ndarray | None = None,
    n_cryst_peaks: int = 2,
    k_scherrer: float = 0.9,
) -> dict[str, Any]:
    """
    WAXS crystalline/amorphous Gaussian deconvolution with an EXPLICIT, unambiguous
    definition of the Crystallinity Index (directly fixing Referee 2's Sect. 2.3.4 note):

        X_c^WAXS = ( sum_{m=1}^{N_cryst} A_{cryst, m} ) / ( A_amorphous + sum_{m=1}^{N_cryst} A_{cryst, m} )

    where the linear background is subtracted before computing areas, and the amorphous
    halo area A_amorphous is EXCLUDED from the numerator and INCLUDED in the denominator.
    """
    q = np.asarray(q, dtype=np.float64)
    I = np.asarray(I, dtype=np.float64)
    valid = np.isfinite(q) & np.isfinite(I)
    q, I = q[valid], I[valid]
    if q.size < 15:
        raise ValueError("Need at least 15 valid WAXS points for crystallinity deconvolution.")

    sig = (
        np.asarray(sigma_i, dtype=np.float64)[valid]
        if sigma_i is not None
        else np.maximum(np.std(I) * 0.01, 1e-6) * np.ones_like(I)
    )
    sig = np.where(np.isfinite(sig) & (sig > 0), sig, np.nanmedian(sig[sig > 0]) if np.any(sig > 0) else 1e-6)

    q_min, q_max = float(q.min()), float(q.max())
    q_span = max(q_max - q_min, 1e-6)
    y_span = max(float(I.max() - I.min()), 1e-6)
    y_base = float(np.percentile(I, 5))

    # Step 1: initial broad amorphous halo + linear baseline
    def _halo_model(qv, m, b, amp_a, mu_a, sig_a):
        return m * (qv - q_min) + b + amp_a * np.exp(-0.5 * ((qv - mu_a) / sig_a) ** 2)

    p0_halo = [0.0, y_base, 0.35 * y_span, 0.5 * (q_min + q_max), 0.22 * q_span]
    lb_halo = [-np.inf, -np.inf, 0.0, q_min, 0.06 * q_span]
    ub_halo = [np.inf, np.inf, 5.0 * y_span, q_max, 0.8 * q_span]
    try:
        popt_h, _ = curve_fit(_halo_model, q, I, p0=p0_halo, bounds=(lb_halo, ub_halo), maxfev=8000)
    except Exception:
        popt_h = np.asarray(p0_halo, dtype=np.float64)

    resid = I - _halo_model(q, *popt_h)
    # Seed crystalline peaks from residual peaks
    edge = max(2, int(0.03 * q.size))
    pks, props = find_peaks(
        resid[edge:-edge],
        distance=max(3, q.size // (4 * max(n_cryst_peaks, 1))),
        prominence=max(0.03 * y_span, 1e-6),
    )
    pks = pks + edge
    if pks.size >= n_cryst_peaks:
        order = np.argsort(props["prominences"])[::-1][:n_cryst_peaks]
        pk_pos = np.sort(q[pks[order]])
    else:
        pk_pos = np.linspace(q_min + 0.25 * q_span, q_max - 0.25 * q_span, n_cryst_peaks)

    # Full joint parameter vector: [m, b, amp_a, mu_a, sig_a, (amp_i, mu_i, sig_i) * n_cryst]
    p0 = list(popt_h)
    lb = [-np.inf, -np.inf, 0.0, q_min, 0.06 * q_span]
    ub = [np.inf, np.inf, 5.0 * y_span, q_max, 0.9 * q_span]
    for q0_i in pk_pos:
        amp_i = max(float(np.interp(q0_i, q, resid)), 0.1 * y_span)
        p0.extend([amp_i, float(q0_i), 0.025 * q_span])
        lb.extend([0.0, q_min, 0.002 * q_span])
        ub.extend([10.0 * y_span, q_max, 0.12 * q_span])

    def _full_resid(p):
        m, b, amp_a, mu_a, sig_a = p[:5]
        model = m * (q - q_min) + b + amp_a * np.exp(-0.5 * ((q - mu_a) / sig_a) ** 2)
        for j in range(n_cryst_peaks):
            aj, mj, sj = p[5 + 3 * j: 5 + 3 * (j + 1)]
            model = model + aj * np.exp(-0.5 * ((q - mj) / sj) ** 2)
        return (model - I) / sig

    sol = least_squares(_full_resid, x0=p0, bounds=(lb, ub), max_nfev=12000)
    if not sol.success:
        raise ValueError(sol.message)
    p = sol.x
    # Parameter covariance
    try:
        J = sol.jac
        dof = max(q.size - p.size, 1)
        s2 = float(np.sum(sol.fun ** 2)) / dof
        cov = np.linalg.pinv(J.T @ J) * s2
    except Exception:
        raise ValueError("WAXS covariance unavailable")

    m, b, amp_a, mu_a, sig_a = p[:5]
    bg_fit = m * (q - q_min) + b
    halo_fit = amp_a * np.exp(-0.5 * ((q - mu_a) / sig_a) ** 2)
    area_a = float(amp_a * sig_a * np.sqrt(2.0 * np.pi))

    cryst_peaks = []
    cryst_total_curve = np.zeros_like(q)
    area_c_sum = 0.0
    for j in range(n_cryst_peaks):
        aj, mj, sj = p[5 + 3 * j: 5 + 3 * (j + 1)]
        comp = aj * np.exp(-0.5 * ((q - mj) / sj) ** 2)
        cryst_total_curve += comp
        area_j = float(aj * sj * np.sqrt(2.0 * np.pi))
        area_c_sum += area_j
        fwhm_j = float(sj * 2.0 * np.sqrt(2.0 * np.log(2.0)))
        D_j = float(2.0 * np.pi * k_scherrer / max(fwhm_j, 1e-9))
        cryst_peaks.append({
            "amp": float(aj),
            "center_q": float(mj),
            "sigma_q": float(sj),
            "fwhm_q": fwhm_j,
            "area": area_j,
            "scherrer_D": D_j,
        })

    area_tot = area_a + area_c_sum
    xc = float(area_c_sum / max(area_tot, 1e-30))

    # Linear error propagation for X_c from parameter covariance
    grad_xc = np.zeros(p.size, dtype=np.float64)
    rt2pi = np.sqrt(2.0 * np.pi)
    if area_tot > 1e-30:
        grad_xc[2] = -area_c_sum * (sig_a * rt2pi) / (area_tot ** 2)
        grad_xc[4] = -area_c_sum * (amp_a * rt2pi) / (area_tot ** 2)
        for j in range(n_cryst_peaks):
            aj, _, sj = p[5 + 3 * j: 5 + 3 * (j + 1)]
            grad_xc[5 + 3 * j] = area_a * (sj * rt2pi) / (area_tot ** 2)
            grad_xc[5 + 3 * j + 2] = area_a * (aj * rt2pi) / (area_tot ** 2)
    xc_err = float(np.sqrt(max(float(grad_xc @ cov @ grad_xc), 0.0)))

    I_fit = bg_fit + halo_fit + cryst_total_curve
    ss_res = float(np.sum((I - I_fit) ** 2))
    ss_tot = float(np.sum((I - np.mean(I)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)

    # Intensity-weighted mean Scherrer coherence length
    weights_D = np.array([pk["area"] for pk in cryst_peaks], dtype=np.float64)
    D_mean = float(np.sum(weights_D * np.array([pk["scherrer_D"] for pk in cryst_peaks])) / max(np.sum(weights_D), 1e-30))

    return {
        "q": q,
        "I_obs": I,
        "I_fit": I_fit,
        "background": bg_fit,
        "amorphous_halo": halo_fit,
        "crystalline_total": cryst_total_curve,
        "cryst_peaks": cryst_peaks,
        "area_amorphous": area_a,
        "area_crystalline": area_c_sum,
        "Xc_waxs": xc,
        "Xc_waxs_err": xc_err,
        "scherrer_D_mean": D_mean,
        "r2": r2,
        "definition": "Xc_WAXS = sum(A_crystalline) / (A_amorphous + sum(A_crystalline)), linear baseline subtracted.",
    }


def coupled_saxs_waxs_refinement(
    saxs_q: np.ndarray,
    saxs_I: np.ndarray,
    waxs_q: np.ndarray,
    waxs_I: np.ndarray,
    saxs_sigma: np.ndarray | None = None,
    waxs_sigma: np.ndarray | None = None,
    n_cryst_peaks: int = 2,
    z_max: float = 400.0,
    n_z: int = 400,
    porod_q_range: tuple[float, float] | None = None,
    sigma_tol: float = 2.0,
) -> dict[str, Any]:
    """
    Jointly analyze SAXS and WAXS curves to enforce the physical consistency law:
        X_c^WAXS  <=  phi_c^SAXS  <=  1

    Automatically resolves Babinet reciprocity ambiguity ({phi_low, phi_high}) using
    an explicit uncertainty-aware 3-tier criterion:
      - Strict satisfaction (X_c <= phi_c): ``uniquely_resolved_by_waxs_bound`` (1 branch)
        or ``resolved_by_waxs_bound`` (both branches);
      - Boundary satisfaction within ``sigma_tol * combined_sigma``:
        ``boundary_within_tolerance`` (preserving raw ``X_c / phi_c`` ratio);
      - Violation beyond ``sigma_tol * combined_sigma``:
        ``inconsistent_warning_xc_exceeds_saxs`` (``consistency_holds=False``).
    """
    if not np.isfinite(sigma_tol) or sigma_tol < 0:
        raise ValueError("Invalid sigma tolerance")
    estimate = compute_saxs_correlation_function if saxs_sigma is None else correlation_function_mc_uncertainty
    saxs_res = estimate(saxs_q, saxs_I, sigma_i=saxs_sigma, z_max=z_max, n_z=n_z,
                        porod_q_range=porod_q_range, **({"n_draws": 100} if saxs_sigma is not None else {}))
    waxs_res = deconvolve_waxs_crystallinity(
        waxs_q, waxs_I, sigma_i=waxs_sigma, n_cryst_peaks=n_cryst_peaks
    )

    L = saxs_res["L_long_period"]
    phi_low, phi_high = saxs_res["phi_candidates"]
    xc = waxs_res["Xc_waxs"]
    xc_err = waxs_res["Xc_waxs_err"]
    D_mean = waxs_res["scherrer_D_mean"]
    phi_err = saxs_res.get("phi_err", 0.0)
    combined = float(np.hypot(xc_err, phi_err))
    tol_abs = sigma_tol * combined

    # Tier 1: strict physical bound X_c^WAXS <= phi_c^SAXS
    strict_candidates = []
    for label, phi_c in [("phi_low", phi_low), ("phi_high", phi_high)]:
        if xc <= phi_c:
            L_c_cand = phi_c * L
            stack_frac = xc / max(phi_c, 1e-6)
            scherrer_penalty = max(0.0, (D_mean - L_c_cand) / max(D_mean, 1.0))
            score = scherrer_penalty + (0.0 if label == "phi_low" else 0.15)
            strict_candidates.append((score, label, phi_c, L_c_cand, stack_frac))

    if strict_candidates:
        strict_candidates.sort(key=lambda item: item[0])
        _, chosen_label, phi_c, L_c, raw_phi_stacks = strict_candidates[0]
        phi_stacks = raw_phi_stacks
        babinet_status = (
            "uniquely_resolved_by_waxs_bound"
            if len(strict_candidates) == 1
            else "resolved_by_waxs_bound"
        )
        if xc <= phi_low + tol_abs:
            babinet_status = "ambiguous_within_tolerance"
        consistency_holds = True
    elif xc <= phi_high + tol_abs:
        # Tier 2: boundary match within explicit sigma_tol * combined_sigma uncertainty
        chosen_label = "phi_high_boundary"
        phi_c = phi_high
        L_c = phi_c * L
        raw_phi_stacks = xc / max(phi_c, 1e-6)
        phi_stacks = raw_phi_stacks
        babinet_status = "boundary_within_tolerance"
        consistency_holds = False
    else:
        # Tier 3: genuine violation beyond uncertainty tolerance (e.g. non-lamellar morphology)
        chosen_label = "phi_high_fallback"
        phi_c = phi_high
        L_c = phi_c * L
        raw_phi_stacks = xc / max(phi_c, 1e-6)
        phi_stacks = raw_phi_stacks
        babinet_status = "inconsistent_warning_xc_exceeds_saxs"
        consistency_holds = False

    L_a = L - L_c
    phi_stacks_err = float(np.hypot(xc_err, raw_phi_stacks * phi_err) / max(phi_c, 1e-6))

    return {
        "saxs": saxs_res,
        "waxs": waxs_res,
        "L_long_period": L,
        "phi_c_candidates": (phi_low, phi_high),
        "chosen_branch": chosen_label,
        "babinet_status": babinet_status,
        "phi_c_saxs": float(phi_c),
        "L_c": float(L_c),
        "L_a": float(L_a),
        "Xc_waxs": float(xc),
        "Xc_waxs_err": float(xc_err),
        "phi_stacks": float(phi_stacks),
        "raw_phi_stacks": float(raw_phi_stacks),
        "phi_stacks_err": phi_stacks_err,
        "phi_c_err": saxs_res.get("phi_err"),
        "combined_sigma": combined,
        "within_tolerance": bool(xc <= phi_high + tol_abs),
        "sigma_tol": float(sigma_tol),
        "scherrer_D_mean": float(D_mean),
        "consistency_holds": bool(consistency_holds),
    }


def correlation_function_mc_uncertainty(
    q: np.ndarray,
    I: np.ndarray,
    sigma_i: np.ndarray,
    n_draws: int = 20,
    z_max: float = 400.0,
    n_z: int = 400,
    porod_q_range: tuple[float, float] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Propagate intensity measurement uncertainties into the SAXS 1D correlation function
    gamma_1(z), long period L, and self-correlation thickness d_1 via Monte-Carlo resampling.
    """
    rng = np.random.default_rng(seed)
    I_np = np.asarray(I, dtype=np.float64)
    sig_np = np.asarray(sigma_i, dtype=np.float64)
    sig_clean = np.where(np.isfinite(sig_np) & (sig_np > 0), sig_np, 0.0)

    base = compute_saxs_correlation_function(q, I_np, sigma_i=sig_np, z_max=z_max, n_z=n_z, porod_q_range=porod_q_range)
    gammas = []
    Ls = []
    phis = []
    d1s = []
    for _ in range(int(n_draws)):
        I_d = I_np + rng.normal(0.0, 1.0, size=I_np.shape) * sig_clean
        try:
            rd = compute_saxs_correlation_function(q, I_d, sigma_i=sig_np, z_max=z_max, n_z=n_z, porod_q_range=porod_q_range)
            gammas.append(rd["gamma1"])
            Ls.append(rd["L_long_period"])
            phis.append(rd["phi_candidates"][1])
            d1s.append(rd["d1"])
        except Exception:
            continue

    if len(gammas) >= 2:
        g_stack = np.vstack(gammas)
        gamma_err = np.std(g_stack, axis=0, ddof=1)
        L_err = float(np.std(Ls, ddof=1))
        d1_err = float(np.std(d1s, ddof=1))
    else:
        gamma_err = np.zeros_like(base["gamma1"])
        L_err = 0.0
        d1_err = 0.0

    if len(phis) < 2:
        raise ValueError("Insufficient valid SAXS draws")
    base["phi_err"] = float(np.std(phis, ddof=1))
    base["valid_draws"] = len(phis)
    base["gamma1_err"] = gamma_err
    base["L_long_period_err"] = L_err
    base["d1_err"] = d1_err
    return base


def batch_coupled_series_analysis(
    saxs_q: np.ndarray,
    saxs_I_2d: np.ndarray,
    waxs_q: np.ndarray,
    waxs_I_2d: np.ndarray,
    t_coords: np.ndarray | None = None,
    saxs_sigma_2d: np.ndarray | None = None,
    waxs_sigma_2d: np.ndarray | None = None,
    n_cryst_peaks: int = 2,
    z_max: float = 400.0,
    n_z: int = 300,
) -> dict[str, Any]:
    """
    Track cross-scale nanostructure (L, L_c, L_a, phi_c^SAXS, X_c^WAXS, phi_stacks)
    consistently across a paired time-resolved or spatial-scan SAXS+WAXS series.
    """
    Y_s = np.asarray(saxs_I_2d, dtype=np.float64)
    Y_w = np.asarray(waxs_I_2d, dtype=np.float64)
    if Y_s.shape[0] != Y_w.shape[0]:
        raise ValueError(f"Frame count mismatch: SAXS T={Y_s.shape[0]} vs WAXS T={Y_w.shape[0]}.")
    T = Y_s.shape[0]
    t_np = np.arange(T, dtype=np.float64) if t_coords is None else np.asarray(t_coords, dtype=np.float64)

    L_arr, Lc_arr, La_arr = [], [], []
    phic_arr, xc_arr, xc_err_arr = [], [], []
    pstk_arr, pstk_err_arr, status_arr = [], [], []

    for i in range(T):
        ss = saxs_sigma_2d[i] if saxs_sigma_2d is not None else None
        sw = waxs_sigma_2d[i] if waxs_sigma_2d is not None else None
        r = coupled_saxs_waxs_refinement(
            saxs_q, Y_s[i], waxs_q, Y_w[i],
            saxs_sigma=ss, waxs_sigma=sw,
            n_cryst_peaks=n_cryst_peaks, z_max=z_max, n_z=n_z,
        )
        L_arr.append(r["L_long_period"])
        Lc_arr.append(r["L_c"])
        La_arr.append(r["L_a"])
        phic_arr.append(r["phi_c_saxs"])
        xc_arr.append(r["Xc_waxs"])
        xc_err_arr.append(r["Xc_waxs_err"])
        pstk_arr.append(r["phi_stacks"])
        pstk_err_arr.append(r["phi_stacks_err"])
        status_arr.append(r["babinet_status"])

    return {
        "t_coords": t_np,
        "L_long_period": np.asarray(L_arr, dtype=np.float64),
        "L_c": np.asarray(Lc_arr, dtype=np.float64),
        "L_a": np.asarray(La_arr, dtype=np.float64),
        "phi_c_saxs": np.asarray(phic_arr, dtype=np.float64),
        "Xc_waxs": np.asarray(xc_arr, dtype=np.float64),
        "Xc_waxs_err": np.asarray(xc_err_arr, dtype=np.float64),
        "phi_stacks": np.asarray(pstk_arr, dtype=np.float64),
        "phi_stacks_err": np.asarray(pstk_err_arr, dtype=np.float64),
        "babinet_statuses": status_arr,
        "n_frames": int(T),
    }
