# -*- coding: utf-8 -*-
"""
Multi-Ring Harmonic (m = 0, 1, 2) Sample-Wobble vs Anisotropic Biaxial Stress Decoupling
(`synxs2.reciprocal.harmonic_stress`).

In real synchrotron operando experiments, sub-millimetre sample-to-detector displacement
or slight beam-center drift introduces a 360-degree ``m = 1`` odd-harmonic modulation
(``cos(chi)``, ``sin(chi)``) around Debye-Scherrer rings that overwhelms the 180-degree
``m = 2`` even-harmonic signature (``cos(2*chi)``, ``sin(2*chi)``) of in-plane biaxial
residual stress.

This module jointly fits one or multiple Bragg rings using:

    q_r(chi) = q_iso,r
             + cos^3(2*theta_r) * (b1c * cos(chi) + b1s * sin(chi))
             - q_iso,r * Upsilon(hkl_r) * (e2c * cos(2*chi) + e2s * sin(2*chi))

where ``Upsilon(hkl)`` is the normalized cubic X-ray elastic compliance factor
parameterized by Zener anisotropy ratio ``A_Z`` (e.g. ``2.8`` for FCC Pd). It also
provides ``reintegrate_cake_wobble_corrected`` to undo the odd-harmonic ``m = 1`` shift
before 1D integration, measurably sharpening Bragg peaks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..io.readers import read_2d_image
from ..reduction.anisotropy import Cake2DResult, integrate_cake_2d
from .stress_ellipse import extract_ring_azimuthal_profile


def cubic_xec_factor(hkl: tuple[int, int, int], zener_anisotropy: float = 2.8) -> float:
    """
    Normalized cubic X-ray elastic compliance factor ``Upsilon(hkl)`` relative to
    the isotropic Reuss-like average ``Gamma = 1/5``.
    Equals ``1.0`` when ``zener_anisotropy == 1.0``.
    """
    h, k, l = hkl
    h2 = float(h * h + k * k + l * l)
    if h2 <= 0:
        return 1.0
    gamma = float((h * h * k * k + k * k * l * l + l * l * h * h) / (h2 * h2))
    az = max(float(zener_anisotropy), 1e-4)
    fac = 1.0 - (1.0 - 1.0 / az) * 3.0 * gamma
    fac_iso = 1.0 - (1.0 - 1.0 / az) * 0.6
    return float(fac / max(fac_iso, 1e-6))


@dataclass
class HarmonicStressResult:
    """Joint multi-ring m=0,1,2 harmonic wobble-vs-stress decoupling result."""

    ring_targets: list[float]
    hkl_list: list[tuple[int, int, int]] | None
    q_iso: dict[str, float]
    q_iso_err: dict[str, float]
    eps_iso_pct: dict[str, float]
    # Odd-harmonic m=1 geometric wobble / displacement
    b1c: float
    b1s: float
    wobble_amp_q: float             # sqrt(b1c^2 + b1s^2) in A^-1
    wobble_phase_deg: float
    wobble_offset_um: float | None  # transverse ring-center / sample shift in um
    # Even-harmonic m=2 purified biaxial residual stress
    e2c: float                      # 0.5 * (eps_xx - eps_yy)
    e2s: float                      # eps_xy
    eps_dev_pct: float
    principal_angle_deg: float
    delta_sigma_purified_mpa: float
    delta_sigma_purified_err_mpa: float
    delta_sigma_naive_mpa: float
    # Goodness-of-fit comparison
    r2_naive_m2: float
    r2_harmonic_m12: float
    n_sectors_total: int
    per_ring_tracks: list[dict[str, Any]] = field(default_factory=list)
    xec_factors: list[float] = field(default_factory=list)
    youngs_modulus_gpa: float = 121.0
    poisson_ratio: float = 0.39
    zener_anisotropy: float = 2.8

    e2_covariance: np.ndarray | None = None

    stress_reference: dict[str, Any] = field(default_factory=lambda: {"mode": "none"})

    def to_dict(self) -> dict[str, Any]:
        return {
            "ring_targets": [round(float(x), 4) for x in self.ring_targets],
            "q_iso": {k: round(v, 5) for k, v in self.q_iso.items()},
            "eps_iso_pct": {k: round(v, 4) for k, v in self.eps_iso_pct.items()},
            "wobble_amp_q_Ainv": round(self.wobble_amp_q, 6),
            "wobble_phase_deg": round(self.wobble_phase_deg, 2),
            "wobble_offset_um": round(self.wobble_offset_um, 2) if self.wobble_offset_um is not None else None,
            "eps_dev_pct": round(self.eps_dev_pct, 4),
            "principal_angle_deg": round(self.principal_angle_deg, 2),
            "delta_sigma_purified_mpa": round(self.delta_sigma_purified_mpa, 2),
            "delta_sigma_purified_err_mpa": round(self.delta_sigma_purified_err_mpa, 2),
            "stress_quantity": "apparent_differential_stress",
            "stress_reference": self.stress_reference,
            "delta_sigma_naive_mpa": round(self.delta_sigma_naive_mpa, 2),
            "r2_naive_m2": round(self.r2_naive_m2, 4),
            "r2_harmonic_m12": round(self.r2_harmonic_m12, 4),
            "n_sectors_total": self.n_sectors_total,
            "xec_factors": [round(x, 4) for x in self.xec_factors],
        }


def decouple_harmonic_wobble_and_stress(
    cake: Cake2DResult,
    ring_targets: Sequence[float],
    hkl_list: Sequence[tuple[int, int, int]] | None = None,
    q0_refs: Sequence[float] | None = None,
    dist_m: float | None = None,
    wavelength_A: float | None = None,
    youngs_modulus_gpa: float = 121.0,
    poisson_ratio: float = 0.39,
    zener_anisotropy: float = 2.8,
    half_window: float = 0.12,
    sector_group: int = 3,
    min_snr: float = 3.0,
    min_r2: float = 0.50,
    outlier_sigma: float = 3.5,
    calibrant_e2: tuple[float, float] | None = None,
    calibrant_covariance: np.ndarray | None = None,
    ring_reference: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> HarmonicStressResult:
    """
    Jointly decompose azimuthal Bragg ring peak positions ``q_r(chi)`` across one or
    multiple rings into ``m=0`` isotropic strain, ``m=1`` geometric sample wobble, and
    ``m=2`` XEC-anisotropic biaxial residual stress.

    If ``calibrant_e2=(e2c_cal, e2s_cal)`` is supplied from a stress-free powder
    standard (e.g. CeO2), the reported deviatoric strain and differential stress
    are referenced against that instrumental ``m=2`` baseline while keeping the raw
    azimuthal fit quality ``r2_harmonic_m12`` and ``m=1`` wobble untouched.
    """
    targets = [float(x) for x in ring_targets]
    n_rings = len(targets)
    if n_rings == 0:
        raise ValueError("ring_targets must contain at least one Bragg ring q value.")

    if hkl_list is not None:
        if len(hkl_list) != n_rings:
            raise ValueError("hkl_list length must match ring_targets length.")
        xecs = [cubic_xec_factor(hkl, zener_anisotropy=zener_anisotropy) for hkl in hkl_list]
        ring_labels = [f"({h}{k}{l})" for h, k, l in hkl_list]
    else:
        xecs = [1.0] * n_rings
        ring_labels = [f"q={qt:.3f}" for qt in targets]

    tracks = []
    for qt in targets:
        tr = extract_ring_azimuthal_profile(
            cake, q_target=qt, half_window=half_window, sector_group=sector_group, min_snr=min_snr, min_r2=min_r2
        )
        if tr.n_valid < 8:
            raise RuntimeError(f"Only {tr.n_valid} valid azimuthal sectors around q={qt:.3f} A^-1 (need >= 8).")
        tracks.append(tr)

    # Assemble stacked design matrix: [q_iso_0, ..., q_iso_{R-1}, b1c, b1s, e2c, e2s]
    n_cols = n_rings + 4
    X_rows, y_rows, s_rows, ring_idx_rows, chi_rows = [], [], [], [], []
    cos3_factors = []
    for r_idx, tr in enumerate(tracks):
        chi_rad = np.radians(tr.chi_deg)
        if wavelength_A is not None and wavelength_A > 0:
            sin_th = np.clip(targets[r_idx] * float(wavelength_A) / (4.0 * np.pi), 0.0, 0.99)
            tth = 2.0 * np.arcsin(sin_th)
            c3 = float(np.cos(tth) ** 3)
        else:
            c3 = 1.0
        cos3_factors.append(c3)
        qr_scale = targets[r_idx] * xecs[r_idx]
        block = np.zeros((tr.n_valid, n_cols), dtype=np.float64)
        block[:, r_idx] = 1.0
        block[:, n_rings] = c3 * np.cos(chi_rad)
        block[:, n_rings + 1] = c3 * np.sin(chi_rad)
        block[:, n_rings + 2] = -qr_scale * np.cos(2.0 * chi_rad)
        block[:, n_rings + 3] = -qr_scale * np.sin(2.0 * chi_rad)
        X_rows.append(block)
        y_rows.append(tr.q_peak)
        s_rows.append(np.maximum(tr.q_peak_err, 1e-5))
        ring_idx_rows.append(np.full(tr.n_valid, r_idx, dtype=np.int32))
        chi_rows.append(tr.chi_deg)

    X = np.vstack(X_rows)
    y = np.concatenate(y_rows)
    sig = np.concatenate(s_rows)
    r_ids = np.concatenate(ring_idx_rows)
    chi_all = np.concatenate(chi_rows)

    # Instrument harmonics act on q before sample elastic weighting.
    # Reference rows contain q, fractional (cos2, sin2) and independent 2x2 covariances.
    influence = None
    if ring_reference is not None:
        if calibrant_e2 is not None or calibrant_covariance is not None:
            raise ValueError("Choose either pooled or ring-resolved referencing")
        qr, coeff, blocks = [np.asarray(v, float) for v in ring_reference]
        weights = reference_weights(qr, targets)
        if coeff.shape != (len(qr), 2) or blocks.shape != (len(qr), 2, 2):
            raise ValueError("Invalid reference dimensions")
        if not np.isfinite(coeff).all() or not np.isfinite(blocks).all() or not np.allclose(
                blocks, blocks.transpose(0,2,1), atol=1e-18) or np.min(np.linalg.eigvalsh(blocks)) < -1e-20:
            raise ValueError("Invalid reference coefficients or covariance")
        basis = X[:, -2:] / np.asarray(xecs)[r_ids,None]
        influence = (weights[r_ids,:,None] * basis[:,None,:]).reshape(len(y),-1)
        y = y - influence @ coeff.ravel()

    def _wls(Xm: np.ndarray, ym: np.ndarray, sm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = 1.0 / np.maximum(sm ** 2, 1e-12)
        XtW = Xm.T * w[None, :]
        cov = np.linalg.pinv(XtW @ Xm)
        return cov @ (XtW @ ym), cov

    # Robust fit: initial WLS + single MAD outlier clipping pass
    beta, cov = _wls(X, y, sig)
    resid = y - (X @ beta)
    mad = float(1.4826 * np.median(np.abs(resid)))
    keep = np.abs(resid) <= max(outlier_sigma * mad, 3.0 * float(np.median(sig)))
    if int(np.sum(keep)) >= n_cols + 6:
        beta, cov = _wls(X[keep], y[keep], sig[keep])
        Xk, yk, sk, r_k, chi_k = X[keep], y[keep], sig[keep], r_ids[keep], chi_all[keep]
    else:
        Xk, yk, sk, r_k, chi_k = X, y, sig, r_ids, chi_all

    y_fit_full = Xk @ beta
    res_full = yk - y_fit_full
    dof_full = max(yk.size - n_cols, 1)
    chi2_red_full = float(np.sum((res_full / sk) ** 2) / dof_full)
    cov_eff = cov * max(chi2_red_full, 1.0)

    if influence is not None:
        if Xk is not X:
            influence = influence[keep]
        transfer = cov @ (Xk.T * (1.0 / np.maximum(sk**2, 1e-12))) @ influence
        for j, block_cov in enumerate(blocks):
            part = transfer[:,2*j:2*j+2]
            cov_eff += part @ block_cov @ part.T

    # Naive m=0+2 only fit on the SAME kept observations for direct R^2 comparison
    naive_cols = list(range(n_rings)) + [n_rings + 2, n_rings + 3]
    Xn = Xk[:, naive_cols]
    beta_n, _ = _wls(Xn, yk, sk)
    y_fit_n = Xn @ beta_n

    # Demean per ring so R^2 reflects azimuthal variance explained (not inter-ring q spacing)
    y_centered = np.zeros_like(yk)
    for r_idx in range(n_rings):
        sel = r_k == r_idx
        if np.any(sel):
            y_centered[sel] = yk[sel] - np.mean(yk[sel])
    ss_tot = float(np.sum(y_centered ** 2)) + 1e-18
    r2_m12 = float(1.0 - np.sum(res_full ** 2) / ss_tot)
    r2_m2 = float(1.0 - np.sum((yk - y_fit_n) ** 2) / ss_tot)

    # Extract parameters
    q_iso_d, q_iso_err_d, eps_iso_d = {}, {}, {}
    for r_idx, lbl in enumerate(ring_labels):
        qi = float(beta[r_idx])
        q_iso_d[lbl] = qi
        q_iso_err_d[lbl] = float(np.sqrt(max(cov_eff[r_idx, r_idx], 0.0)))
        qref = float(q0_refs[r_idx]) if (q0_refs is not None and r_idx < len(q0_refs)) else targets[r_idx]
        eps_iso_d[lbl] = float((qref - qi) / max(qref, 1e-9) * 100.0)

    b1c, b1s = float(beta[n_rings]), float(beta[n_rings + 1])
    wob_amp = float(np.sqrt(b1c ** 2 + b1s ** 2))
    wob_phase = float(np.degrees(np.arctan2(b1s, b1c)))
    wob_um: float | None = None
    if dist_m is not None and wavelength_A is not None and wavelength_A > 0:
        wob_um = float((float(wavelength_A) * float(dist_m) / (2.0 * np.pi)) * wob_amp * 1e6)

    e2c, e2s = float(beta[n_rings + 2]), float(beta[n_rings + 3])
    if calibrant_e2 is not None:
        e2c_eff = e2c - float(calibrant_e2[0])
        e2s_eff = e2s - float(calibrant_e2[1])
    else:
        e2c_eff, e2s_eff = e2c, e2s
    sub_cov = cov_eff[-2:, -2:].copy()
    if calibrant_covariance is not None:
        ref = np.asarray(calibrant_covariance, dtype=float)
        if (calibrant_e2 is None or ref.shape != (2, 2) or not np.all(np.isfinite(ref))
                or not np.allclose(ref, ref.T, atol=1e-18) or np.linalg.eigvalsh(ref).min() < -1e-20):
            raise ValueError("Expected independent 2x2 calibrant covariance and baseline")
        sub_cov += ref
    eps_dev = float(np.sqrt(e2c_eff ** 2 + e2s_eff ** 2))
    theta_p = float(0.5 * np.degrees(np.arctan2(e2s_eff, e2c_eff)))
    pref = 2.0 * float(youngs_modulus_gpa) * 1000.0 / (1.0 + float(poisson_ratio))
    dsigma_pur = float(pref * eps_dev)
    if eps_dev > 1e-12:
        grad = np.array([e2c_eff / eps_dev, e2s_eff / eps_dev])
        dsigma_err = float(pref * np.sqrt(max(float(grad @ sub_cov @ grad), 0.0)))
    else:
        dsigma_err = float(pref * np.sqrt(max(np.trace(sub_cov), 0.0)))

    e2c_n, e2s_n = float(beta_n[-2]), float(beta_n[-1])
    dsigma_naive = float(pref * np.sqrt(e2c_n ** 2 + e2s_n ** 2))

    # Store per-ring diagnostic tracks for plotting
    per_ring_tracks: list[dict[str, Any]] = []
    for r_idx, lbl in enumerate(ring_labels):
        sel = r_k == r_idx
        per_ring_tracks.append({
            "label": lbl,
            "chi_deg": chi_k[sel],
            "q_obs": yk[sel],
            "q_obs_err": sk[sel],
            "q_fit_m12": y_fit_full[sel],
            "q_fit_m2_naive": y_fit_n[sel],
            "cos3_2th": cos3_factors[r_idx],
            "xec": xecs[r_idx],
        })

    if ring_reference is not None:
        stress_reference = {"mode": "ring_interpolation",
                            "q_Ainv": np.asarray(ring_reference[0], dtype=float).tolist()}
    elif calibrant_e2 is not None:
        stress_reference = {"mode": "constant_harmonic",
                            "e2": [float(value) for value in calibrant_e2],
                            "covariance_supplied": calibrant_covariance is not None}
    else:
        stress_reference = {"mode": "none"}

    return HarmonicStressResult(
        ring_targets=targets,
        hkl_list=list(hkl_list) if hkl_list is not None else None,
        q_iso=q_iso_d,
        q_iso_err=q_iso_err_d,
        eps_iso_pct=eps_iso_d,
        b1c=b1c,
        b1s=b1s,
        wobble_amp_q=wob_amp,
        wobble_phase_deg=wob_phase,
        wobble_offset_um=wob_um,
        e2_covariance=sub_cov,
        stress_reference=stress_reference,
        e2c=e2c_eff,
        e2s=e2s_eff,
        eps_dev_pct=eps_dev * 100.0,
        principal_angle_deg=theta_p,
        delta_sigma_purified_mpa=dsigma_pur,
        delta_sigma_purified_err_mpa=dsigma_err,
        delta_sigma_naive_mpa=dsigma_naive,
        r2_naive_m2=r2_m2,
        r2_harmonic_m12=r2_m12,
        n_sectors_total=int(yk.size),
        per_ring_tracks=per_ring_tracks,
        xec_factors=xecs,
        youngs_modulus_gpa=float(youngs_modulus_gpa),
        poisson_ratio=float(poisson_ratio),
        zener_anisotropy=float(zener_anisotropy),
    )


def reintegrate_cake_wobble_corrected(
    cake: Cake2DResult,
    harmonic_res: HarmonicStressResult,
    wavelength_A: float | None = None,
) -> dict[str, np.ndarray]:
    """
    Shift each azimuthal row of ``cake.intensity_2d`` to undo the odd-harmonic
    ``m=1`` geometric wobble ``Delta_q(chi) = cos^3(2*theta) * (b1c*cos(chi) + b1s*sin(chi))``,
    then average valid pixels into a sharper 1D scattering curve.
    """
    q = np.asarray(cake.q, dtype=np.float64)
    chi_rad = np.radians(np.asarray(cake.chi_deg, dtype=np.float64))
    I2d = np.asarray(cake.intensity_2d, dtype=np.float64)

    if wavelength_A is not None and wavelength_A > 0:
        sin_th = np.clip(q * float(wavelength_A) / (4.0 * np.pi), 0.0, 0.99)
        cos3_q = np.cos(2.0 * np.arcsin(sin_th)) ** 3
    else:
        cos3_q = np.ones_like(q)

    # Raw 1D average (uncorrected)
    valid_raw = np.isfinite(I2d) & (I2d != 0.0)
    cnt_raw = np.sum(valid_raw, axis=0)
    I_raw = np.where(cnt_raw > 0, np.sum(np.where(valid_raw, I2d, 0.0), axis=0) / np.maximum(cnt_raw, 1), np.nan)

    # Shift each azimuthal row back by subtracting the m=1 offset:
    # observed peak at q_obs = q_true + dq(chi)  =>  I_corr(q_true) = I_obs(q_true + dq(chi))
    I_shifted = np.full_like(I2d, np.nan)
    b1_chi = harmonic_res.b1c * np.cos(chi_rad) + harmonic_res.b1s * np.sin(chi_rad)
    for row_i in range(I2d.shape[0]):
        row = I2d[row_i]
        ok = np.isfinite(row) & (row != 0.0)
        if int(np.sum(ok)) < 5:
            continue
        q_lookup = q + cos3_q * b1_chi[row_i]
        I_shifted[row_i] = np.interp(q_lookup, q[ok], row[ok], left=np.nan, right=np.nan)

    valid_c = np.isfinite(I_shifted)
    cnt_c = np.sum(valid_c, axis=0)
    I_corr = np.where(cnt_c > 0, np.sum(np.where(valid_c, I_shifted, 0.0), axis=0) / np.maximum(cnt_c, 1), np.nan)
    return {"q": q, "I_raw_1d": I_raw, "I_corrected_1d": I_corr}


def batch_harmonic_stress_series(
    source_path: str | Sequence[str],
    ai: Any,
    ring_targets: Sequence[float],
    hkl_list: Sequence[tuple[int, int, int]] | None = None,
    mask: np.ndarray | None = None,
    frame_indices: Sequence[int] | None = None,
    npt_rad: int = 320,
    npt_azim: int = 180,
    radial_range: tuple[float, float] | None = None,
    half_window: float = 0.12,
    sector_group: int = 3,
    youngs_modulus_gpa: float = 121.0,
    poisson_ratio: float = 0.39,
    zener_anisotropy: float = 2.8,
    ring_reference: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[HarmonicStressResult]:
    """Run multi-ring harmonic wobble-vs-stress decoupling across an operando 2D stack."""
    if isinstance(source_path, str):
        indices = list(frame_indices) if frame_indices is not None else [0]
        pairs = [(source_path, fi) for fi in indices]
    else:
        pairs = [(p, 0) for p in source_path]

    wl_A = float(ai.wavelength) * 1e10
    dist_m = float(ai.dist)
    qmin = max(0.1, min(ring_targets) - half_window * 2.5)
    qmax = max(ring_targets) + half_window * 2.5
    rr = radial_range if radial_range is not None else (qmin, qmax)

    out: list[HarmonicStressResult] = []
    q0_refs: list[float] | None = None
    for fp, fi in pairs:
        img, _ = read_2d_image(fp, frame_index=fi)
        cake = integrate_cake_2d(img, ai, npt_rad=npt_rad, npt_azim=npt_azim, mask=mask, radial_range=rr)
        res = decouple_harmonic_wobble_and_stress(
            cake,
            ring_targets=ring_targets,
            hkl_list=hkl_list,
            q0_refs=q0_refs,
            ring_reference=ring_reference,
            dist_m=dist_m,
            wavelength_A=wl_A,
            youngs_modulus_gpa=youngs_modulus_gpa,
            poisson_ratio=poisson_ratio,
            zener_anisotropy=zener_anisotropy,
            half_window=half_window,
            sector_group=sector_group,
        )
        if q0_refs is None:
            q0_refs = list(res.q_iso.values())
        out.append(res)
    return out


def reference_weights(q_reference, q_targets):
    # Linear interpolation of signed harmonics, never extrapolate.
    q = np.asarray(q_reference, float)
    x = np.asarray(q_targets, float)
    if (q.ndim != 1 or len(q) < 2 or not np.all(np.diff(q) > 0)
            or not np.all(np.isfinite(q)) or not np.all((x >= q[0]) & (x <= q[-1]))):
        raise ValueError("Need ordered finite calibrant rings bracketing all targets")
    return np.column_stack([np.interp(x, q, col) for col in np.eye(len(q))])
