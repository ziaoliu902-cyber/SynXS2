# -*- coding: utf-8 -*-
"""
Engine 2: PONI 6-Parameter Geometry-Covariance Propagation & Differentiable Resolution Desmearing.

Standard 2D -> 1D reducers (including pyFAI) propagate intensity uncertainties (sigma_I) while
treating the radial coordinate q as exact. Here we propagate the 6-parameter calibration
covariance (dist, poni1, poni2, rot1, rot2, wavelength) directly through pyFAI's exact detector
geometry model to obtain:
  - sigma_q_cal(q) : correlated calibration uncertainty per q-bin
  - sigma_q_res(q) : instrumental radial resolution (pixel aperture + beam divergence + dlambda/lambda)
  - sigma_q_tot(q) : combined horizontal uncertainty sqrt(sigma_q_cal^2 + sigma_q_res^2)
  - R(q, q')       : row-normalized instrumental resolution smearing matrix

We also provide PyTorch GPU/CPU forward-convolved regularized desmearing and resolution-aware
peak fitting for unbiased FWHM / Scherrer coherence-length recovery.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("PYFAI_OPENCL", "False")

import numpy as np
import pyFAI
try:
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator as _AzimuthalIntegrator
except ImportError:
    _AzimuthalIntegrator = pyFAI.AzimuthalIntegrator
import torch
from scipy.optimize import least_squares
from scipy.special import wofz

pyFAI.use_opencl = False


@dataclass
class GeometryUncertainty:
    """1-sigma uncertainties on pyFAI calibration geometry and beam divergence."""

    sigma_dist: float = 5e-4          # meters (0.5 mm)
    sigma_poni1: float = 5e-5         # meters (~0.3 px on 172 um detector)
    sigma_poni2: float = 5e-5         # meters
    sigma_rot1: float = 2e-3          # radians (~0.11 deg)
    sigma_rot2: float = 2e-3          # radians
    sigma_wavelength_rel: float = 1e-4  # relative dlambda / lambda (e.g. 1e-4 for Si(111))
    beam_divergence_rad: float = 0.0  # optional RMS angular beam divergence (rad)
    cov_matrix: np.ndarray | None = None  # optional 6x6 full covariance in [dist, poni1, poni2, rot1, rot2, wl]


@dataclass
class GeometryResolutionResult:
    """Propagated radial uncertainties and forward resolution matrix."""

    q: np.ndarray
    sigma_q_cal: np.ndarray
    sigma_q_res: np.ndarray
    sigma_q_pixel: np.ndarray
    sigma_q_wl: np.ndarray
    sigma_q_div: np.ndarray
    sigma_q_tot: np.ndarray
    resolution_matrix_R: np.ndarray
    jacobian_mean: np.ndarray
    cov_matrix: np.ndarray
    bin_counts: np.ndarray


def _clone_ai_with_param(ai: pyFAI.AzimuthalIntegrator, name: str, value: float) -> pyFAI.AzimuthalIntegrator:
    ai_new = _AzimuthalIntegrator(
        dist=ai.dist,
        poni1=ai.poni1,
        poni2=ai.poni2,
        rot1=ai.rot1,
        rot2=ai.rot2,
        rot3=ai.rot3,
        detector=copy.deepcopy(ai.detector),
        wavelength=ai.wavelength,
    )
    setattr(ai_new, name, float(value))
    return ai_new


def _q_array_for_shape(ai: pyFAI.AzimuthalIntegrator, img_shape: tuple[int, int], unit: str) -> np.ndarray:
    """Evaluate exact pyFAI radial coordinate array for every pixel in img_shape."""
    # Ensure detector shape compatibility
    if getattr(ai.detector, "shape", None) != img_shape:
        # pyFAI array_from_unit uses shape argument
        pass
    return np.asarray(ai.array_from_unit(shape=img_shape, typ="center", unit=unit), dtype=np.float64)


def propagate_geometry_covariance(
    ai: pyFAI.AzimuthalIntegrator,
    img_shape: tuple[int, int],
    q_bins: np.ndarray,
    geom_unc: GeometryUncertainty | None = None,
    mask: np.ndarray | None = None,
    unit: str = "q_A^-1",
) -> GeometryResolutionResult:
    """
    Propagate 6-parameter PONI covariance and instrumental resolution onto `q_bins`.

    Parameters
    ----------
    ai : pyFAI.AzimuthalIntegrator
    img_shape : (ny, nx)
    q_bins : 1D array of bin centers
    geom_unc : GeometryUncertainty
    mask : optional boolean array (True = masked)
    unit : 'q_A^-1' or 'q_nm^-1'
    """
    unc = geom_unc or GeometryUncertainty()
    q_centers = np.asarray(q_bins, dtype=np.float64)
    npt = q_centers.size
    if npt < 2:
        raise ValueError("q_bins must have at least 2 bins.")

    # Compute bin edges from centers
    dq = np.diff(q_centers)
    edges = np.empty(npt + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (q_centers[:-1] + q_centers[1:])
    edges[0] = q_centers[0] - 0.5 * dq[0]
    edges[-1] = q_centers[-1] + 0.5 * dq[-1]

    wl0 = float(ai.wavelength)
    if unc.cov_matrix is not None:
        cov = np.asarray(unc.cov_matrix, dtype=np.float64)
        if cov.shape != (6, 6):
            raise ValueError(f"cov_matrix must have shape (6, 6), got {cov.shape}.")
    else:
        sig_vec = np.array([
            unc.sigma_dist,
            unc.sigma_poni1,
            unc.sigma_poni2,
            unc.sigma_rot1,
            unc.sigma_rot2,
            unc.sigma_wavelength_rel * wl0,
        ], dtype=np.float64)
        cov = np.diag(sig_vec ** 2)

    # Central-difference Jacobian steps for exact numerical accuracy matching pyFAI
    param_specs = [
        ("dist", max(1e-5, abs(ai.dist) * 1e-4)),
        ("poni1", 1e-5),
        ("poni2", 1e-5),
        ("rot1", 1e-4),
        ("rot2", 1e-4),
        ("wavelength", max(1e-15, wl0 * 1e-4)),
    ]

    q0_2d = _q_array_for_shape(ai, img_shape, unit)
    valid = np.isfinite(q0_2d)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape == img_shape:
            valid &= ~m
    q0_flat = q0_2d[valid]
    bin_idx = np.searchsorted(edges, q0_flat, side="right") - 1
    in_range = (bin_idx >= 0) & (bin_idx < npt)
    bin_idx = bin_idx[in_range]
    q0_in = q0_flat[in_range]

    counts = np.bincount(bin_idx, minlength=npt).astype(np.float64)
    has_pix = counts > 0

    # Pixel radial gradient magnitude -> finite-pixel aperture broadening
    gy, gx = np.gradient(q0_2d)
    dq_pix_2d = np.sqrt((gy ** 2 + gx ** 2) / 12.0)  # RMS across pixel area
    dq_pix_in = dq_pix_2d[valid][in_range]
    sigma_q_pixel = np.zeros(npt, dtype=np.float64)
    sum_pix2 = np.bincount(bin_idx, weights=dq_pix_in ** 2, minlength=npt)
    sigma_q_pixel[has_pix] = np.sqrt(sum_pix2[has_pix] / counts[has_pix])
    # Interpolate empty edge bins smoothly
    if np.any(~has_pix) and np.any(has_pix):
        sigma_q_pixel[~has_pix] = np.interp(q_centers[~has_pix], q_centers[has_pix], sigma_q_pixel[has_pix])

    # Jacobian of q with respect to the 6 PONI parameters
    jac_mean = np.zeros((npt, 6), dtype=np.float64)
    for j, (pname, step) in enumerate(param_specs):
        val0 = float(getattr(ai, pname))
        ai_p = _clone_ai_with_param(ai, pname, val0 + step)
        ai_m = _clone_ai_with_param(ai, pname, max(1e-18, val0 - step) if pname in ("dist", "wavelength") else val0 - step)
        actual_step = float(getattr(ai_p, pname)) - float(getattr(ai_m, pname))
        qp = _q_array_for_shape(ai_p, img_shape, unit)[valid][in_range]
        qm = _q_array_for_shape(ai_m, img_shape, unit)[valid][in_range]
        dq_dp = (qp - qm) / actual_step
        sum_j = np.bincount(bin_idx, weights=dq_dp, minlength=npt)
        jac_mean[has_pix, j] = sum_j[has_pix] / counts[has_pix]
        if np.any(~has_pix) and np.any(has_pix):
            jac_mean[~has_pix, j] = np.interp(q_centers[~has_pix], q_centers[has_pix], jac_mean[has_pix, j])

    # Calibration uncertainty variance: diag(J @ Cov @ J^T)
    var_cal = np.einsum("ij,jk,ik->i", jac_mean, cov, jac_mean)
    sigma_q_cal = np.sqrt(np.maximum(var_cal, 0.0))

    # Wavelength bandpass & angular beam divergence contributions to instrumental resolution
    sigma_q_wl = q_centers * float(unc.sigma_wavelength_rel)
    k0 = (2.0 * np.pi) / (wl0 * (1e10 if "A" in unit else 1e9))
    # q = 2 k0 sin(theta); dq/d(2theta) = k0 cos(theta)
    sin_th = np.clip(q_centers / (2.0 * k0), -0.9999, 0.9999)
    cos_th = np.sqrt(1.0 - sin_th ** 2)
    sigma_q_div = k0 * cos_th * float(unc.beam_divergence_rad)

    sigma_q_res = np.sqrt(sigma_q_pixel ** 2 + sigma_q_wl ** 2 + sigma_q_div ** 2)
    sigma_q_tot = np.sqrt(sigma_q_cal ** 2 + sigma_q_res ** 2)

    # Row-normalized Gaussian resolution matrix R(q_i, q_j)
    # Guard against ultra-narrow sigma relative to bin spacing
    bin_step = np.median(np.abs(dq))
    eff_sig = np.maximum(sigma_q_res, 0.15 * bin_step)
    diff = q_centers[:, None] - q_centers[None, :]
    R = np.exp(-0.5 * (diff / eff_sig[:, None]) ** 2)
    row_sums = np.sum(R, axis=1, keepdims=True)
    R = R / np.maximum(row_sums, 1e-30)

    return GeometryResolutionResult(
        q=q_centers,
        sigma_q_cal=sigma_q_cal,
        sigma_q_res=sigma_q_res,
        sigma_q_pixel=sigma_q_pixel,
        sigma_q_wl=sigma_q_wl,
        sigma_q_div=sigma_q_div,
        sigma_q_tot=sigma_q_tot,
        resolution_matrix_R=R,
        jacobian_mean=jac_mean,
        cov_matrix=cov,
        bin_counts=counts,
    )


def _select_device(device: str) -> torch.device:
    from .hardware_backends import select_torch_device_and_dtype
    dev, _ = select_torch_device_and_dtype(device, prefer_fp64=True)
    return dev


def desmear_forward_convolved(
    q: np.ndarray,
    I_obs: np.ndarray,
    sigma_i: np.ndarray | None,
    R: np.ndarray,
    reg_lambda: float = 1e-2,
    non_negative: bool = False,
    n_iters: int = 120,
    device: str = "auto",
) -> dict[str, Any]:
    """
    Forward-convolved regularized resolution desmearing via PyTorch L-BFGS:
        min_x  0.5 * || (R x - I_obs) / sigma_i ||^2  +  0.5 * reg_lambda * || D2 x ||^2
    """
    dev = _select_device(device)
    t_dt = torch.float32 if dev.type == "mps" else torch.float64
    I_np = np.asarray(I_obs, dtype=np.float64)
    n = I_np.size
    if sigma_i is None:
        sig_np = np.full(n, max(float(np.std(I_np)) * 0.01, 1e-6), dtype=np.float64)
    else:
        sig_np = np.asarray(sigma_i, dtype=np.float64)
        med = float(np.nanmedian(sig_np[sig_np > 0])) if np.any(sig_np > 0) else 1.0
        sig_np = np.where(np.isfinite(sig_np) & (sig_np > 0), sig_np, med)

    valid = np.isfinite(I_np)
    I_clean = np.where(valid, I_np, 0.0)
    w_np = np.where(valid, 1.0 / np.maximum(sig_np, 1e-12), 0.0)

    R_t = torch.tensor(R, dtype=t_dt, device=dev)
    I_t = torch.tensor(I_clean, dtype=t_dt, device=dev)
    w_t = torch.tensor(w_np, dtype=t_dt, device=dev)

    scale = max(float(np.nanmax(np.abs(I_clean))), 1e-12)
    # Normalize regularization strength relative to data weight magnitude
    eff_lam = float(reg_lambda) * float(np.mean(w_np[valid] ** 2)) if np.any(valid) else float(reg_lambda)

    if non_negative:
        x_init = np.maximum(I_clean / scale, 1e-4)
        param = torch.tensor(np.log(np.expm1(x_init) + 1e-8), dtype=t_dt, device=dev, requires_grad=True)
    else:
        param = torch.tensor(I_clean / scale, dtype=t_dt, device=dev, requires_grad=True)

    opt = torch.optim.LBFGS([param], lr=1.0, max_iter=n_iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        x = torch.nn.functional.softplus(param) * scale if non_negative else param * scale
        pred = R_t @ x
        data_loss = 0.5 * torch.sum(((pred - I_t) * w_t) ** 2)
        d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
        reg_loss = 0.5 * eff_lam * torch.sum(d2 ** 2)
        loss = data_loss + reg_loss
        loss.backward()
        return loss

    opt.step(closure)

    with torch.no_grad():
        x_true = (torch.nn.functional.softplus(param) * scale if non_negative else param * scale).cpu().numpy()
        I_fit = (R_t @ torch.tensor(x_true, dtype=t_dt, device=dev)).cpu().numpy()
        chi2 = float(np.sum(((I_fit - I_clean) * w_np) ** 2))
        dof = max(int(np.count_nonzero(valid)) - 1, 1)

    return {
        "q": np.asarray(q, dtype=np.float64),
        "I_desmeared": x_true,
        "I_reconvolved": I_fit,
        "chi2_red": chi2 / dof,
        "device": str(dev),
        "reg_lambda": float(reg_lambda),
    }


def _voigt_profile(q: np.ndarray, q0: float, sigma_g: float, gamma_l: float) -> np.ndarray:
    z = ((q - q0) + 1j * max(gamma_l, 1e-12)) / (max(sigma_g, 1e-12) * np.sqrt(2.0))
    return np.real(wofz(z)) / (max(sigma_g, 1e-12) * np.sqrt(2.0 * np.pi))


def fit_resolution_aware_peak(
    q: np.ndarray,
    I_obs: np.ndarray,
    sigma_i: np.ndarray | None,
    sigma_q_res: float,
) -> dict[str, Any]:
    """
    Fit a single Gaussian diffraction peak accounting for instrumental broadening sigma_q_res:
        sigma_obs^2 = sigma_sample^2 + sigma_q_res^2
    Returns both naive (uncorrected) and resolution-corrected sample width & Scherrer size
    D = 2*pi*K / FWHM_q (with K=0.9).
    """
    q = np.asarray(q, dtype=np.float64)
    I_obs = np.asarray(I_obs, dtype=np.float64)
    sig = np.asarray(sigma_i, dtype=np.float64) if sigma_i is not None else np.ones_like(q)
    sig = np.where(np.isfinite(sig) & (sig > 0), sig, np.nanmedian(sig[sig > 0]) if np.any(sig > 0) else 1.0)

    idx_max = int(np.argmax(I_obs))
    q0_init = float(q[idx_max])
    amp_init = float(np.max(I_obs) - np.min(I_obs))
    bg_init = float(np.min(I_obs))
    sig_obs_init = max(float((q[-1] - q[0]) / 20.0), float(sigma_q_res) * 1.2)

    def _resid(p):
        amp, q0, sig_tot, bg = p
        model = bg + amp * np.exp(-0.5 * ((q - q0) / max(sig_tot, 1e-9)) ** 2)
        return (model - I_obs) / sig

    sol = least_squares(
        _resid,
        x0=[amp_init, q0_init, sig_obs_init, bg_init],
        bounds=([0.0, q.min(), 1e-7, -np.inf], [np.inf, q.max(), q.max() - q.min(), np.inf]),
    )
    amp, q0, sig_obs, bg = [float(v) for v in sol.x]
    fwhm_factor = 2.0 * np.sqrt(2.0 * np.log(2.0))
    fwhm_obs = sig_obs * fwhm_factor
    sig_sample_sq = sig_obs ** 2 - float(sigma_q_res) ** 2
    sig_sample = float(np.sqrt(max(sig_sample_sq, 0.0)))
    fwhm_sample = sig_sample * fwhm_factor

    K = 0.9
    D_naive_A = (2.0 * np.pi * K / fwhm_obs) if fwhm_obs > 0 else np.inf
    D_corr_A = (2.0 * np.pi * K / fwhm_sample) if fwhm_sample > 1e-9 else np.inf

    return {
        "q0": q0,
        "amp": amp,
        "bg": bg,
        "sigma_obs": sig_obs,
        "fwhm_obs": fwhm_obs,
        "sigma_sample": sig_sample,
        "fwhm_sample": fwhm_sample,
        "sigma_q_res": float(sigma_q_res),
        "scherrer_naive_A": D_naive_A,
        "scherrer_corrected_A": D_corr_A,
    }


def _pvoigt_unit_peak(q: np.ndarray, q0: float, fwhm: float, eta: float) -> np.ndarray:
    sig = max(fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0))), 1e-9)
    gam = max(fwhm / 2.0, 1e-9)
    g = np.exp(-0.5 * ((q - q0) / sig) ** 2)
    l = 1.0 / (1.0 + ((q - q0) / gam) ** 2)
    return eta * l + (1.0 - eta) * g


@dataclass
class CagliotiCalibrationResult:
    """Empirical instrumental resolution law FWHM_inst^2(q) = U*q^2 + V*q + W."""

    u: float
    v: float
    w: float
    peaks_q: np.ndarray
    peaks_fwhm: np.ndarray
    peaks_fwhm_err: np.ndarray
    peaks_eta: np.ndarray
    peaks_r2: np.ndarray
    mean_eta: float
    q_range: tuple[float, float]

    def fwhm_at(self, q: np.ndarray | float) -> np.ndarray | float:
        q_arr = np.asarray(q, dtype=np.float64)
        f2 = self.u * q_arr ** 2 + self.v * q_arr + self.w
        # Clamp safely to positive minimum observed FWHM^2
        floor = max(float(np.min(self.peaks_fwhm) ** 2) * 0.25, 1e-10)
        out = np.sqrt(np.maximum(f2, floor))
        return float(out) if np.ndim(q) == 0 else out

    def sigma_at(self, q: np.ndarray | float) -> np.ndarray | float:
        fac = 2.0 * np.sqrt(2.0 * np.log(2.0))
        val = self.fwhm_at(q)
        return val / fac

    def build_resolution_matrix(self, q_bins: np.ndarray) -> np.ndarray:
        """Build row-normalized empirical Gaussian resolution matrix R(q_i, q_j)."""
        q_c = np.asarray(q_bins, dtype=np.float64)
        sig = np.asarray(self.sigma_at(q_c), dtype=np.float64)
        dq = np.median(np.abs(np.diff(q_c))) if q_c.size > 1 else 1e-3
        eff = np.maximum(sig, 0.15 * dq)
        diff = q_c[:, None] - q_c[None, :]
        R = np.exp(-0.5 * (diff / eff[:, None]) ** 2)
        return R / np.maximum(np.sum(R, axis=1, keepdims=True), 1e-30)


def fit_pvoigt_peak_window(
    q: np.ndarray,
    I: np.ndarray,
    sigma_i: np.ndarray | None,
    q_center_guess: float,
    half_window: float = 0.12,
) -> dict[str, Any]:
    """Fit a single pseudo-Voigt Bragg peak plus linear baseline in a local q-window."""
    q = np.asarray(q, dtype=np.float64)
    I = np.asarray(I, dtype=np.float64)
    m = np.isfinite(q) & np.isfinite(I) & (np.abs(q - q_center_guess) <= half_window)
    if np.count_nonzero(m) < 8:
        raise ValueError(f"Too few bins near q={q_center_guess:.4f} (+/- {half_window}).")
    qw = q[m]
    Iw = I[m]
    if sigma_i is not None:
        sw = np.asarray(sigma_i, dtype=np.float64)[m]
        pos = sw[np.isfinite(sw) & (sw > 0)]
        med_s = float(np.median(pos)) if pos.size else max(float(np.std(Iw)) * 0.02, 1e-6)
        sw = np.where(np.isfinite(sw) & (sw > 0), sw, med_s)
    else:
        sw = np.full_like(Iw, max(float(np.std(Iw)) * 0.02, 1e-6))

    bg0 = float(np.percentile(Iw, 10))
    amp0 = max(float(np.max(Iw) - bg0), 1e-6)
    q0 = float(qw[np.argmax(Iw)])
    p0 = [amp0, q0, max(half_window * 0.25, 0.01), 0.4, 0.0, bg0]
    lb = [0.0, qw.min(), 1e-4, 0.0, -np.inf, -np.inf]
    ub = [10.0 * max(amp0, float(np.max(np.abs(Iw)))), qw.max(), half_window * 1.5, 1.0, np.inf, np.inf]

    def _resid(p):
        amp, qc, fwhm, eta, slope, intercept = p
        model = amp * _pvoigt_unit_peak(qw, qc, fwhm, eta) + slope * (qw - qc) + intercept
        return (model - Iw) / sw

    sol = least_squares(_resid, x0=p0, bounds=(lb, ub), max_nfev=4000)
    amp, qc, fwhm, eta, slope, intercept = [float(v) for v in sol.x]
    model = amp * _pvoigt_unit_peak(qw, qc, fwhm, eta) + slope * (qw - qc) + intercept
    ss_res = float(np.sum((Iw - model) ** 2))
    ss_tot = float(np.sum((Iw - np.mean(Iw)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)

    # Parameter covariance -> FWHM error
    try:
        J = sol.jac
        dof = max(qw.size - 6, 1)
        s2 = float(np.sum(sol.fun ** 2)) / dof
        cov = np.linalg.pinv(J.T @ J) * s2
        fwhm_err = float(np.sqrt(max(cov[2, 2], 0.0)))
    except Exception:
        fwhm_err = float(0.05 * fwhm)

    return {
        "q0": qc,
        "amp": amp,
        "fwhm": fwhm,
        "fwhm_err": fwhm_err,
        "eta": eta,
        "slope": slope,
        "intercept": intercept,
        "r2": r2,
    }


def calibrate_empirical_resolution(
    q: np.ndarray,
    I: np.ndarray,
    calibrant_q_list: list[float] | np.ndarray,
    sigma_i: np.ndarray | None = None,
    half_window: float = 0.12,
    min_r2: float = 0.85,
) -> CagliotiCalibrationResult:
    """
    Calibrate the empirical Caglioti instrumental resolution function from a standard
    calibrant pattern (e.g. CeO2, LaB6, Si):
        FWHM_inst^2(q) = U * q^2 + V * q + W
    """
    q_np = np.asarray(q, dtype=np.float64)
    I_np = np.asarray(I, dtype=np.float64)
    q_min, q_max = float(q_np.min()), float(q_np.max())

    pq, pf, pfe, pe, pr2 = [], [], [], [], []
    for qc in calibrant_q_list:
        if not (q_min + 0.02 <= qc <= q_max - 0.02):
            continue
        try:
            res = fit_pvoigt_peak_window(q_np, I_np, sigma_i, float(qc), half_window=half_window)
        except Exception:
            continue
        if res["r2"] >= min_r2 and res["amp"] > 0:
            pq.append(res["q0"])
            pf.append(res["fwhm"])
            pfe.append(max(res["fwhm_err"], 1e-6))
            pe.append(res["eta"])
            pr2.append(res["r2"])

    if len(pq) < 2:
        raise ValueError(f"Only {len(pq)} calibrant peaks passed R2 >= {min_r2}; need at least 2.")

    pq_a = np.asarray(pq, dtype=np.float64)
    pf_a = np.asarray(pf, dtype=np.float64)
    pfe_a = np.asarray(pfe, dtype=np.float64)
    pe_a = np.asarray(pe, dtype=np.float64)
    pr2_a = np.asarray(pr2, dtype=np.float64)

    y_f2 = pf_a ** 2
    if len(pq) >= 3:
        # Weighted quadratic fit (Caglioti): U*q^2 + V*q + W
        # Fall back to linear if quadratic curvature is wildly negative
        sig_f2 = np.maximum(2.0 * pf_a * pfe_a, 1e-10)
        w = 1.0 / (sig_f2 ** 2)
        X = np.column_stack([pq_a ** 2, pq_a, np.ones_like(pq_a)])
        coef = np.linalg.solve(X.T @ (w[:, None] * X) + np.eye(3) * 1e-12, X.T @ (w * y_f2))
        u, v, w0 = [float(c) for c in coef]
        # Verify positive on [q_min, q_max]; otherwise stabilize with linear fit
        test_q = np.linspace(q_min, q_max, 40)
        if np.any(u * test_q ** 2 + v * test_q + w0 <= 0):
            Xl = np.column_stack([pq_a, np.ones_like(pq_a)])
            cl = np.linalg.solve(Xl.T @ (w[:, None] * Xl) + np.eye(2) * 1e-12, Xl.T @ (w * y_f2))
            u, v, w0 = 0.0, float(cl[0]), float(cl[1])
    else:
        u = 0.0
        v, w0 = [float(c) for c in np.polyfit(pq_a, y_f2, 1)]

    return CagliotiCalibrationResult(
        u=u,
        v=v,
        w=w0,
        peaks_q=pq_a,
        peaks_fwhm=pf_a,
        peaks_fwhm_err=pfe_a,
        peaks_eta=pe_a,
        peaks_r2=pr2_a,
        mean_eta=float(np.mean(pe_a)),
        q_range=(q_min, q_max),
    )


def williamson_hall_analysis(
    peaks_q: np.ndarray | list[float],
    peaks_fwhm_obs: np.ndarray | list[float],
    fwhm_inst: np.ndarray | list[float] | CagliotiCalibrationResult | None = None,
    k_scherrer: float = 0.9,
    deconv_mode: str = "quadrature",
) -> dict[str, Any]:
    """
    Instrumental-resolution-corrected Williamson-Hall analysis in q-space:

        beta_sample(q) = 2*pi*K / D  +  epsilon_micro * q

    (equivalently derived from beta_2theta cos(theta) = K*lambda/D + 4*eps*sin(theta)
    since q = 4*pi/lambda * sin(theta) and beta_q = 2*pi/lambda * cos(theta) * beta_2theta).

    Parameters
    ----------
    deconv_mode : 'quadrature' (sqrt(obs^2 - inst^2)), 'linear' (obs - inst), or 'voigt' (approx)
    """
    pq = np.asarray(peaks_q, dtype=np.float64)
    f_obs = np.asarray(peaks_fwhm_obs, dtype=np.float64)
    if pq.size < 2:
        raise ValueError("Williamson-Hall analysis requires at least 2 reflections.")

    if fwhm_inst is None:
        f_inst = np.zeros_like(f_obs)
    elif isinstance(fwhm_inst, CagliotiCalibrationResult):
        f_inst = np.asarray(fwhm_inst.fwhm_at(pq), dtype=np.float64)
    else:
        f_inst = np.asarray(fwhm_inst, dtype=np.float64)

    if deconv_mode == "quadrature":
        beta_s = np.sqrt(np.maximum(f_obs ** 2 - f_inst ** 2, 1e-10))
    elif deconv_mode == "linear":
        beta_s = np.maximum(f_obs - f_inst, 1e-6)
    elif deconv_mode == "voigt":
        # Olivero-Longbothum style intermediate between Gaussian and Lorentzian deconvolution
        beta_g = np.sqrt(np.maximum(f_obs ** 2 - f_inst ** 2, 1e-10))
        beta_l = np.maximum(f_obs - f_inst, 1e-6)
        beta_s = 0.5 * (beta_g + beta_l)
    else:
        raise ValueError("deconv_mode must be 'quadrature', 'linear', or 'voigt'.")

    # Linear regression: beta_s = slope * q + intercept
    X = np.column_stack([pq, np.ones_like(pq)])
    coef, *_ = np.linalg.lstsq(X, beta_s, rcond=None)
    slope, intercept = float(coef[0]), float(coef[1])

    # Residuals -> parameter standard errors
    pred = X @ coef
    resid = beta_s - pred
    dof = max(pq.size - 2, 1)
    s2 = float(np.sum(resid ** 2)) / dof
    cov = np.linalg.pinv(X.T @ X) * s2
    slope_err = float(np.sqrt(max(cov[0, 0], 0.0)))
    intercept_err = float(np.sqrt(max(cov[1, 1], 0.0)))

    # Domain size D (Angstrom if q is A^-1; nm = D / 10)
    if intercept > 1e-8:
        D_A = float(2.0 * np.pi * k_scherrer / intercept)
        D_A_err = float(D_A * (intercept_err / intercept))
    else:
        D_A = float("inf")
        D_A_err = float("inf")

    # Single-peak Scherrer median (for comparison when microstrain is small)
    scherrer_single_A = 2.0 * np.pi * k_scherrer / np.maximum(beta_s, 1e-9)
    scherrer_naive_A = 2.0 * np.pi * k_scherrer / np.maximum(f_obs, 1e-9)

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((beta_s - np.mean(beta_s)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)

    return {
        "peaks_q": pq,
        "fwhm_obs": f_obs,
        "fwhm_inst": f_inst,
        "beta_sample": beta_s,
        "slope_microstrain": slope,
        "slope_microstrain_err": slope_err,
        "microstrain_pct": slope * 100.0,
        "intercept": intercept,
        "intercept_err": intercept_err,
        "domain_size_A": D_A,
        "domain_size_nm": D_A / 10.0 if np.isfinite(D_A) else float("inf"),
        "domain_size_nm_err": D_A_err / 10.0 if np.isfinite(D_A_err) else float("inf"),
        "scherrer_corrected_median_nm": float(np.median(scherrer_single_A) / 10.0),
        "scherrer_naive_median_nm": float(np.median(scherrer_naive_A) / 10.0),
        "deconv_mode": deconv_mode,
        "r2": float(r2),
    }
