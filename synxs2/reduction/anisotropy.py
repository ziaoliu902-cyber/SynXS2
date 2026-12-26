# -*- coding: utf-8 -*-
"""
2D Azimuthal Cake Regrouping, Harmonic Anisotropy Decomposition & Herman's Orientation Function.

For fiber-textured polymers, sheared soft matter, stretched elastomers, and textured thin films,
standard isotropic 1D integration averages away directional information. This module computes:
  1. Full 2D polar cake I(q, chi) via pyFAI.integrate2d.
  2. Azimuthal harmonic decomposition:
         I(q, chi) ≈ a0(q) + a2(q) * cos(2*(chi - chi0)) + a4(q) * cos(4*(chi - chi0))
     yielding quantitative Anisotropy Index AI(q) = sqrt(a2^2 + a4^2) / a0 and preferred angle chi0(q).
  3. Herman's Orientation Function f_H = (3 * <cos^2(phi)> - 1) / 2 over any Bragg/lamellar q-band.
  4. Automatic equatorial & meridional sector integration aligned to the detected axis chi0.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("PYFAI_OPENCL", "False")

import numpy as np
import pyFAI

pyFAI.use_opencl = False


@dataclass
class Cake2DResult:
    """2D azimuthal regrouping I(q, chi)."""

    q: np.ndarray               # (Nq,)
    chi_deg: np.ndarray         # (Nchi,)
    intensity_2d: np.ndarray    # (Nchi, Nq)
    unit: str
    mask_status: str


@dataclass
class AnisotropyResult:
    """Azimuthal harmonic anisotropy decomposition across q."""

    q: np.ndarray
    a0: np.ndarray
    a2: np.ndarray
    a4: np.ndarray
    chi0_deg: np.ndarray
    anisotropy_index: np.ndarray
    global_chi0_deg: float
    global_anisotropy_index: float
    is_anisotropic: bool


@dataclass
class HermanOrientationResult:
    """Herman's orientation parameter over a selected q-band."""

    q_range: tuple[float, float]
    chi_deg: np.ndarray
    profile_i: np.ndarray
    chi0_deg: float
    mean_cos2_phi: float
    herman_f: float
    herman_f_err: float
    n_valid_sectors: int


def integrate_cake_2d(
    img: np.ndarray,
    ai: pyFAI.AzimuthalIntegrator,
    npt_rad: int = 400,
    npt_azim: int = 180,
    mask: np.ndarray | None = None,
    unit: str = "q_A^-1",
    radial_range: tuple[float, float] | None = None,
    azimuth_range: tuple[float, float] = (-180.0, 180.0),
    polarization_factor: float | None = 0.95,
    correct_solid_angle: bool = True,
) -> Cake2DResult:
    """Regroup a 2D detector image into polar coordinates (q, chi_deg)."""
    arr = np.asarray(img, dtype=np.float64)
    use_mask = None
    mask_status = "none"
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape == arr.shape:
            use_mask = m
            mask_status = "applied"
        else:
            mask_status = "shape_mismatch_not_applied"

    kwargs: dict[str, Any] = {
        "npt_rad": int(npt_rad),
        "npt_azim": int(npt_azim),
        "unit": unit,
        "mask": use_mask,
        "azimuth_range": tuple(azimuth_range),
        "correctSolidAngle": bool(correct_solid_angle),
    }
    if radial_range is not None:
        kwargs["radial_range"] = tuple(radial_range)
    if polarization_factor is not None:
        kwargs["polarization_factor"] = float(polarization_factor)

    res = ai.integrate2d(arr, **kwargs)
    # pyFAI returns intensity shape (npt_azim, npt_rad)
    return Cake2DResult(
        q=np.asarray(res.radial, dtype=np.float64),
        chi_deg=np.asarray(res.azimuthal, dtype=np.float64),
        intensity_2d=np.asarray(res.intensity, dtype=np.float64),
        unit=unit,
        mask_status=mask_status,
    )


def decompose_azimuthal_harmonics(
    cake: Cake2DResult,
    min_valid_sectors: int = 12,
    anisotropy_threshold: float = 0.15,
) -> AnisotropyResult:
    """
    Fit azimuthal Fourier harmonics at every q-bin:
        I(chi) = a0 + c2*cos(2*chi) + s2*sin(2*chi) + c4*cos(4*chi) + s4*sin(4*chi)
    Equivalent to a0 + a2*cos(2*(chi - chi0)) + a4*cos(4*(chi - chi0)).
    """
    chi_rad = np.radians(cake.chi_deg)
    I2d = cake.intensity_2d  # (Nchi, Nq)
    Nq = cake.q.size

    a0 = np.full(Nq, np.nan, dtype=np.float64)
    a2 = np.zeros(Nq, dtype=np.float64)
    a4 = np.zeros(Nq, dtype=np.float64)
    chi0_deg = np.zeros(Nq, dtype=np.float64)
    ai_idx = np.zeros(Nq, dtype=np.float64)

    X_full = np.column_stack([
        np.ones_like(chi_rad),
        np.cos(2.0 * chi_rad),
        np.sin(2.0 * chi_rad),
        np.cos(4.0 * chi_rad),
        np.sin(4.0 * chi_rad),
    ])

    for j in range(Nq):
        col = I2d[:, j]
        # pyFAI marks empty/masked bins as 0 or NaN
        valid = np.isfinite(col) & (col != 0.0)
        if np.count_nonzero(valid) < min_valid_sectors:
            continue
        X = X_full[valid]
        y = col[valid]
        try:
            coeff, *_ = np.linalg.lstsq(X, y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        c0, c2, s2, c4, s4 = coeff
        amp2 = float(np.hypot(c2, s2))
        amp4 = float(np.hypot(c4, s4))
        a0[j] = float(c0)
        a2[j] = amp2
        a4[j] = amp4
        chi0_deg[j] = float(np.degrees(0.5 * np.arctan2(s2, c2)))
        if abs(c0) > 1e-12:
            ai_idx[j] = float(np.hypot(amp2, amp4) / max(abs(c0), 1e-12))

    # Global anisotropy summary weighted by a0^2 over valid bins
    ok = np.isfinite(a0) & (a0 > 0)
    if np.any(ok):
        w = a0[ok] ** 2
        global_ai = float(np.sum(w * ai_idx[ok]) / np.sum(w))
        # Circular mean of 2*chi0
        ang2 = np.radians(2.0 * chi0_deg[ok])
        global_chi0 = float(np.degrees(0.5 * np.arctan2(np.sum(w * np.sin(ang2)), np.sum(w * np.cos(ang2)))))
    else:
        global_ai = 0.0
        global_chi0 = 0.0

    return AnisotropyResult(
        q=cake.q,
        a0=a0,
        a2=a2,
        a4=a4,
        chi0_deg=chi0_deg,
        anisotropy_index=ai_idx,
        global_chi0_deg=global_chi0,
        global_anisotropy_index=global_ai,
        is_anisotropic=bool(global_ai >= anisotropy_threshold),
    )


def compute_hermans_orientation(
    cake: Cake2DResult,
    q_range: tuple[float, float],
    reference_chi_deg: float | None = None,
    subtract_baseline: bool = True,
) -> HermanOrientationResult:
    """
    Compute Herman's orientation function over a selected q-band:
        f_H = (3 * <cos^2(phi)> - 1) / 2
    where <cos^2(phi)> = integral I(phi) cos^2(phi) sin(phi) dphi / integral I(phi) sin(phi) dphi
    for phi in [0, pi/2] folded around reference_chi_deg (or auto-detected peak axis).

    Values:
        f_H = +1.0  -> perfect uniaxial alignment along reference axis
        f_H =  0.0  -> isotropic random orientation
        f_H = -0.5  -> perfect perpendicular alignment
    """
    qm = (cake.q >= float(q_range[0])) & (cake.q <= float(q_range[1]))
    if np.count_nonzero(qm) == 0:
        raise ValueError(f"No q bins inside q_range={q_range}.")

    sub = cake.intensity_2d[:, qm]
    valid_px = np.isfinite(sub) & (sub != 0.0)
    with np.errstate(invalid="ignore"):
        prof = np.where(np.any(valid_px, axis=1), np.nanmean(np.where(valid_px, sub, np.nan), axis=1), np.nan)

    ok = np.isfinite(prof)
    n_ok = int(np.count_nonzero(ok))
    if n_ok < 8:
        raise ValueError(f"Only {n_ok} valid azimuthal sectors in q_range={q_range}.")

    chi = cake.chi_deg[ok]
    I_prof = prof[ok].copy()
    if subtract_baseline:
        base = float(np.percentile(I_prof, 5))
        I_prof = np.maximum(I_prof - base, 0.0)
    else:
        I_prof = np.maximum(I_prof, 0.0)

    if reference_chi_deg is None:
        # Auto-detect principal orientation axis using 2-fold harmonic phase
        cr = np.radians(chi)
        c2 = float(np.sum(I_prof * np.cos(2.0 * cr)))
        s2 = float(np.sum(I_prof * np.sin(2.0 * cr)))
        chi0 = float(np.degrees(0.5 * np.arctan2(s2, c2)))
    else:
        chi0 = float(reference_chi_deg)

    # Fold angular distance phi into [0, pi/2] using pi-periodicity (Friedel symmetry)
    dchi = (chi - chi0 + 180.0) % 180.0
    phi_deg = np.minimum(dchi, 180.0 - dchi)
    phi_rad = np.radians(phi_deg)
    order = np.argsort(phi_rad)
    phi_s = phi_rad[order]
    I_s = I_prof[order]

    sin_phi = np.sin(phi_s)
    num = float(np.trapezoid(I_s * (np.cos(phi_s) ** 2) * sin_phi, phi_s))
    den = float(np.trapezoid(I_s * sin_phi, phi_s))
    mean_cos2 = num / max(den, 1e-30) if den > 1e-30 else (1.0 / 3.0)
    f_h = float(0.5 * (3.0 * mean_cos2 - 1.0))

    # Bootstrap uncertainty estimate by resampling azimuthal sectors
    rng = np.random.default_rng(7)
    draws = []
    for _ in range(40):
        idx = rng.integers(0, phi_s.size, size=phi_s.size)
        p_b = phi_s[idx]
        I_b = I_s[idx]
        sb = np.sin(p_b)
        d_b = float(np.sum(I_b * sb))
        if d_b > 1e-30:
            mc2_b = float(np.sum(I_b * (np.cos(p_b) ** 2) * sb)) / d_b
            draws.append(0.5 * (3.0 * mc2_b - 1.0))
    f_err = float(np.std(draws, ddof=1)) if len(draws) > 1 else 0.0

    return HermanOrientationResult(
        q_range=(float(q_range[0]), float(q_range[1])),
        chi_deg=chi,
        profile_i=I_prof,
        chi0_deg=chi0,
        mean_cos2_phi=float(mean_cos2),
        herman_f=f_h,
        herman_f_err=f_err,
        n_valid_sectors=n_ok,
    )


def integrate_sector_pair(
    cake: Cake2DResult,
    axis_chi_deg: float = 0.0,
    half_width_deg: float = 20.0,
) -> dict[str, np.ndarray]:
    """
    Extract aligned equatorial (around axis_chi_deg and +180°) and meridional
    (around axis_chi_deg + 90° and -90°) 1D curves from a 2D polar cake.
    """
    def _sector_mean(center_deg: float) -> np.ndarray:
        d1 = np.abs(((cake.chi_deg - center_deg + 180.0) % 360.0) - 180.0)
        d2 = np.abs(((cake.chi_deg - (center_deg + 180.0) + 180.0) % 360.0) - 180.0)
        sel = (d1 <= half_width_deg) | (d2 <= half_width_deg)
        if not np.any(sel):
            return np.full(cake.q.size, np.nan)
        sub = cake.intensity_2d[sel]
        valid = np.isfinite(sub) & (sub != 0.0)
        cnt = np.sum(valid, axis=0)
        total = np.sum(np.where(valid, sub, 0.0), axis=0)
        return np.where(cnt > 0, total / np.maximum(cnt, 1), np.nan)

    I_eq = _sector_mean(axis_chi_deg)
    I_mer = _sector_mean(axis_chi_deg + 90.0)
    return {
        "q": cake.q,
        "I_equatorial": I_eq,
        "I_meridional": I_mer,
        "axis_chi_deg": float(axis_chi_deg),
        "half_width_deg": float(half_width_deg),
    }
