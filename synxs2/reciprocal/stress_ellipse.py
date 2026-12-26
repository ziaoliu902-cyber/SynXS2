# -*- coding: utf-8 -*-
"""
2D Bragg Ring Ellipticity Strain & Differential Biaxial Stress Analysis (`synxs2.reciprocal.stress_ellipse`).

Fits the azimuthal peak position distortion ``q(chi)`` around a Debye-Scherrer ring
from a 2D polar cake (``Cake2DResult``) to extract the in-plane 2D lattice strain tensor
``(eps_xx, eps_yy, eps_xy)``, principal strains ``(eps_1, eps_2, theta_p)``, and
differential biaxial stress ``sigma_1 - sigma_2 = E / (1 + nu) * (eps_1 - eps_2)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import curve_fit

from ..io.readers import read_2d_image
from ..reduction.anisotropy import Cake2DResult, integrate_cake_2d


@dataclass
class AzimuthalPeakTrack:
    """Azimuthally resolved Bragg peak positions around a single Debye-Scherrer ring."""

    q_target: float
    chi_deg: np.ndarray
    q_peak: np.ndarray
    q_peak_err: np.ndarray
    fwhm: np.ndarray
    amplitude: np.ndarray
    r2: np.ndarray
    n_valid: int
    n_total: int


@dataclass
class StressEllipseResult:
    """2D strain tensor and differential biaxial stress extracted from ring ellipticity."""

    q_target: float
    q0_ref: float
    q_iso: float
    q_iso_err: float
    eps_xx: float
    eps_yy: float
    eps_xy: float
    eps_iso: float
    eps_dev: float
    eps_1: float
    eps_2: float
    principal_angle_deg: float
    delta_sigma_mpa: float
    delta_sigma_err_mpa: float
    youngs_modulus_gpa: float
    poisson_ratio: float
    r2: float
    chi2_red: float
    n_sectors_used: int
    chi_deg: np.ndarray
    q_obs: np.ndarray
    q_obs_err: np.ndarray
    q_fit: np.ndarray
    a_coeff: np.ndarray       # [a0, ac, as]
    a_cov: np.ndarray         # (3, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "q_target": round(self.q_target, 5),
            "q0_ref": round(self.q0_ref, 5),
            "q_iso": round(self.q_iso, 5),
            "q_iso_err": round(self.q_iso_err, 6),
            "eps_xx_pct": round(self.eps_xx * 100.0, 4),
            "eps_yy_pct": round(self.eps_yy * 100.0, 4),
            "eps_xy_pct": round(self.eps_xy * 100.0, 4),
            "eps_iso_pct": round(self.eps_iso * 100.0, 4),
            "eps_dev_pct": round(self.eps_dev * 100.0, 4),
            "eps_1_pct": round(self.eps_1 * 100.0, 4),
            "eps_2_pct": round(self.eps_2 * 100.0, 4),
            "principal_angle_deg": round(self.principal_angle_deg, 2),
            "delta_sigma_mpa": round(self.delta_sigma_mpa, 2),
            "delta_sigma_err_mpa": round(self.delta_sigma_err_mpa, 2),
            "r2": round(self.r2, 4),
            "chi2_red": round(self.chi2_red, 3),
            "n_sectors_used": self.n_sectors_used,
        }


def _gauss_linear(q: np.ndarray, amp: float, q0: float, sigma: float, b0: float, b1: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((q - q0) / max(sigma, 1e-5)) ** 2) + b0 + b1 * q


def extract_ring_azimuthal_profile(
    cake: Cake2DResult,
    q_target: float,
    half_window: float = 0.12,
    sector_group: int = 1,
    min_points: int = 8,
    min_snr: float = 3.0,
    min_r2: float = 0.55,
) -> AzimuthalPeakTrack:
    """
    Track peak center ``q(chi)`` across unmasked azimuthal sectors of a 2D polar cake.

    Parameters
    ----------
    sector_group : int
        Number of adjacent azimuthal cake rows to average per fitting sector (boosts SNR).
    """
    q = np.asarray(cake.q, dtype=np.float64)
    chi = np.asarray(cake.chi_deg, dtype=np.float64)
    I2d = np.asarray(cake.intensity_2d, dtype=np.float64)

    win = (q >= q_target - half_window) & (q <= q_target + half_window)
    q_w = q[win]
    if q_w.size < min_points:
        raise ValueError(f"Too few q bins ({q_w.size}) in window around q={q_target:.3f} A^-1.")

    grp = max(int(sector_group), 1)
    n_az = I2d.shape[0]
    n_sec = n_az // grp

    chi_out, qp_out, qpe_out, fwhm_out, amp_out, r2_out = [], [], [], [], [], []
    for s in range(n_sec):
        sl = slice(s * grp, (s + 1) * grp)
        sub = I2d[sl, :][:, win]
        valid = np.isfinite(sub) & (sub != 0.0)
        cnt = np.sum(valid, axis=0)
        # Require at least half the q-window populated
        if int(np.sum(cnt > 0)) < min_points:
            continue
        prof = np.where(cnt > 0, np.sum(np.where(valid, sub, 0.0), axis=0) / np.maximum(cnt, 1), np.nan)
        good = np.isfinite(prof)
        if int(np.sum(good)) < min_points:
            continue
        qg = q_w[good]
        yg = prof[good]

        b0_init = float(np.percentile(yg, 15))
        y_sub = yg - b0_init
        imax = int(np.argmax(y_sub))
        amp_init = float(max(y_sub[imax], 1e-6))
        q0_init = float(qg[imax])
        # Rough noise estimate from edge points
        n_edge = max(2, qg.size // 6)
        edge_res = np.concatenate([yg[:n_edge] - np.median(yg[:n_edge]), yg[-n_edge:] - np.median(yg[-n_edge:])])
        noise = max(float(1.4826 * np.median(np.abs(edge_res))), 1e-6)
        if amp_init / noise < min_snr:
            continue

        sig_init = max(half_window * 0.18, 0.008)
        p0 = [amp_init, q0_init, sig_init, b0_init, 0.0]
        lb = [0.0, q_target - half_window * 0.75, 0.002, -np.inf, -np.inf]
        ub = [np.inf, q_target + half_window * 0.75, half_window * 0.8, np.inf, np.inf]
        try:
            popt, pcov = curve_fit(_gauss_linear, qg, yg, p0=p0, bounds=(lb, ub), maxfev=1500)
            yfit = _gauss_linear(qg, *popt)
            ss_res = float(np.sum((yg - yfit) ** 2))
            ss_tot = float(np.sum((yg - np.mean(yg)) ** 2)) + 1e-18
            r2 = 1.0 - ss_res / ss_tot
            if r2 < min_r2:
                continue
            q0_err = float(np.sqrt(max(pcov[1, 1], 0.0))) if np.all(np.isfinite(pcov)) else float(half_window * 0.05)
            # Clamp unrealistically tiny errors when noise isn't propagated
            q0_err = max(q0_err, 1e-5)
            chi_out.append(float(np.mean(chi[sl])))
            qp_out.append(float(popt[1]))
            qpe_out.append(q0_err)
            fwhm_out.append(float(2.35482 * popt[2]))
            amp_out.append(float(popt[0]))
            r2_out.append(r2)
        except Exception:
            continue

    return AzimuthalPeakTrack(
        q_target=float(q_target),
        chi_deg=np.asarray(chi_out, dtype=np.float64),
        q_peak=np.asarray(qp_out, dtype=np.float64),
        q_peak_err=np.asarray(qpe_out, dtype=np.float64),
        fwhm=np.asarray(fwhm_out, dtype=np.float64),
        amplitude=np.asarray(amp_out, dtype=np.float64),
        r2=np.asarray(r2_out, dtype=np.float64),
        n_valid=len(chi_out),
        n_total=n_sec,
    )


def fit_2d_ring_strain_ellipse(
    cake: Cake2DResult,
    q_target: float,
    q0_ref: float | None = None,
    half_window: float = 0.12,
    sector_group: int = 2,
    min_snr: float = 3.0,
    min_r2: float = 0.55,
    youngs_modulus_gpa: float = 121.0,
    poisson_ratio: float = 0.39,
    outlier_sigma: float = 3.5,
) -> StressEllipseResult:
    """
    Fit the 2D Debye-Scherrer ring ellipticity model via weighted linear least squares:

        q(chi) = a0 + ac * cos(2*chi) + as * sin(2*chi)
               = q_ref * [1 - 0.5*(eps_xx + eps_yy) - 0.5*(eps_xx - eps_yy)*cos(2*chi) - eps_xy*sin(2*chi)]

    Defaults for elastic constants are bulk polycrystalline Pd (E = 121 GPa, nu = 0.39).
    """
    track = extract_ring_azimuthal_profile(
        cake,
        q_target=q_target,
        half_window=half_window,
        sector_group=sector_group,
        min_snr=min_snr,
        min_r2=min_r2,
    )
    if track.n_valid < 8:
        raise RuntimeError(
            f"Only {track.n_valid} valid azimuthal sectors around q={q_target:.3f} A^-1 (need >= 8 for ellipse fit)."
        )

    chi_rad = np.radians(track.chi_deg)
    q_obs = track.q_peak
    sig = np.maximum(track.q_peak_err, 1e-5)

    # Build design matrix A = [1, cos(2*chi), sin(2*chi)]
    X = np.column_stack([np.ones_like(chi_rad), np.cos(2.0 * chi_rad), np.sin(2.0 * chi_rad)])

    def _wls(Xm: np.ndarray, ym: np.ndarray, sm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = 1.0 / np.maximum(sm ** 2, 1e-12)
        XtW = Xm.T * w[None, :]
        cov = np.linalg.pinv(XtW @ Xm)
        beta = cov @ (XtW @ ym)
        return beta, cov

    beta, cov = _wls(X, q_obs, sig)
    # Single robust sigma-clip pass to reject localized hot-pixel / substrate-spot outliers
    resid = q_obs - (X @ beta)
    mad = float(1.4826 * np.median(np.abs(resid)))
    keep = np.abs(resid) <= max(outlier_sigma * mad, 3.0 * float(np.median(sig)))
    if int(np.sum(keep)) >= 6:
        beta, cov = _wls(X[keep], q_obs[keep], sig[keep])
        chi_use = track.chi_deg[keep]
        q_use = q_obs[keep]
        sig_use = sig[keep]
        X_use = X[keep]
    else:
        chi_use, q_use, sig_use, X_use = track.chi_deg, q_obs, sig, X

    q_fit = X_use @ beta
    res_use = q_use - q_fit
    dof = max(q_use.size - 3, 1)
    chi2_red = float(np.sum((res_use / sig_use) ** 2) / dof)
    ss_res = float(np.sum(res_use ** 2))
    ss_tot = float(np.sum((q_use - np.mean(q_use)) ** 2)) + 1e-18
    r2 = 1.0 - ss_res / ss_tot

    # Inflate covariance by reduced chi2 if under-dispersed error estimates
    cov_eff = cov * max(chi2_red, 1.0)
    a0, ac, a_s = float(beta[0]), float(beta[1]), float(beta[2])
    q_iso_err = float(np.sqrt(max(cov_eff[0, 0], 0.0)))

    q_ref = float(q0_ref) if (q0_ref is not None and q0_ref > 0) else a0
    eps_iso = float((q_ref - a0) / q_ref)
    d_eps_diff = float(-ac / q_ref)   # 0.5 * (eps_xx - eps_yy)
    eps_xy = float(-a_s / q_ref)
    eps_xx = eps_iso + d_eps_diff
    eps_yy = eps_iso - d_eps_diff
    eps_dev = float(np.sqrt(d_eps_diff ** 2 + eps_xy ** 2))
    eps_1 = eps_iso + eps_dev
    eps_2 = eps_iso - eps_dev
    theta_p = float(0.5 * np.degrees(np.arctan2(-a_s, -ac)))

    # Differential biaxial stress sigma_1 - sigma_2 = E/(1+nu) * (eps_1 - eps_2) = 2*E/(1+nu) * eps_dev
    pref = 2.0 * float(youngs_modulus_gpa) * 1000.0 / (1.0 + float(poisson_ratio))  # MPa
    delta_sigma = float(pref * eps_dev)
    if eps_dev > 1e-12:
        g_ac = (-ac / (q_ref ** 2)) / eps_dev
        g_as = (-a_s / (q_ref ** 2)) / eps_dev
        grad = np.array([0.0, g_ac, g_as])
        dev_var = float(grad @ cov_eff @ grad)
        delta_sigma_err = float(pref * np.sqrt(max(dev_var, 0.0)))
    else:
        delta_sigma_err = float(pref * np.sqrt(max(cov_eff[1, 1] + cov_eff[2, 2], 0.0)) / q_ref)

    return StressEllipseResult(
        q_target=float(q_target),
        q0_ref=q_ref,
        q_iso=a0,
        q_iso_err=q_iso_err,
        eps_xx=eps_xx,
        eps_yy=eps_yy,
        eps_xy=eps_xy,
        eps_iso=eps_iso,
        eps_dev=eps_dev,
        eps_1=eps_1,
        eps_2=eps_2,
        principal_angle_deg=theta_p,
        delta_sigma_mpa=delta_sigma,
        delta_sigma_err_mpa=delta_sigma_err,
        youngs_modulus_gpa=float(youngs_modulus_gpa),
        poisson_ratio=float(poisson_ratio),
        r2=r2,
        chi2_red=chi2_red,
        n_sectors_used=int(q_use.size),
        chi_deg=chi_use,
        q_obs=q_use,
        q_obs_err=sig_use,
        q_fit=q_fit,
        a_coeff=beta,
        a_cov=cov_eff,
    )


def batch_2d_ring_stress_series(
    source_path: str | Sequence[str],
    ai: Any,
    q_target: float,
    q0_ref: float | None = None,
    mask: np.ndarray | None = None,
    frame_indices: Sequence[int] | None = None,
    npt_rad: int = 260,
    npt_azim: int = 180,
    radial_range: tuple[float, float] | None = None,
    half_window: float = 0.12,
    sector_group: int = 3,
    youngs_modulus_gpa: float = 121.0,
    poisson_ratio: float = 0.39,
) -> list[StressEllipseResult]:
    """Run 2D Bragg ring ellipticity fitting across a stack of HDF5 frames or image paths."""
    results: list[StressEllipseResult] = []
    if isinstance(source_path, str):
        indices = list(frame_indices) if frame_indices is not None else [0]
        pairs = [(source_path, fi) for fi in indices]
    else:
        pairs = [(p, 0) for p in source_path]

    rr = radial_range if radial_range is not None else (max(0.1, q_target - half_window * 2.5), q_target + half_window * 2.5)
    for fp, fi in pairs:
        img, _ = read_2d_image(fp, frame_index=fi)
        cake = integrate_cake_2d(img, ai, npt_rad=npt_rad, npt_azim=npt_azim, mask=mask, radial_range=rr)
        ref_q = q0_ref if q0_ref is not None else (results[0].q_iso if results else None)
        res = fit_2d_ring_strain_ellipse(
            cake,
            q_target=q_target,
            q0_ref=ref_q,
            half_window=half_window,
            sector_group=sector_group,
            youngs_modulus_gpa=youngs_modulus_gpa,
            poisson_ratio=poisson_ratio,
        )
        results.append(res)
    return results
