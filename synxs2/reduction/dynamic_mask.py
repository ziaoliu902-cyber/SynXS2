# -*- coding: utf-8 -*-
"""
Anisotropy-Aware Per-Frame 2D Dynamic Zinger / Outlier Masking.

Cosmic-ray zingers, hot/dead transient pixels, and stray single-crystal spots create
sharp false spikes in 1D azimuthally integrated SAXS/WAXS curves (for example, the real
spike observed at q ≈ 0.52 A^-1 in the POPC synchrotron dataset).

Algorithm:
  1. For each frame, compute every valid detector pixel's exact (q, chi) coordinates.
  2. Within each radial ring (q-bin), subtract either:
       - the robust ring median (isotropic mode), OR
       - a smooth 2-fold + 4-fold azimuthal harmonic baseline (anisotropy-aware mode,
         so genuine fiber/oriented arcs are NEVER falsely masked!).
  3. Compute robust ring dispersion MAD (1.4826 * median(|r - median(r)|)).
  4. Flag pixels with positive (or two-sided) modified z-score exceeding `sigma_thresh`
     AND absolute excess above `min_abs_excess` (protects ultra-low-count photon-counting rings).
  5. Return augmented dynamic mask `mask_static | mask_outliers` plus re-integrated 1D curve.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

os.environ.setdefault("PYFAI_OPENCL", "False")

import numpy as np
import pyFAI

from .pauw_pipeline import ReductionConfig, ReductionResult, integrate_frame

pyFAI.use_opencl = False


@dataclass
class DynamicMaskResult:
    """Output of per-frame 2D dynamic outlier/zinger masking."""

    mask_dynamic: np.ndarray
    mask_outliers: np.ndarray
    n_outlier_pixels: int
    outlier_fraction: float
    outlier_coords_yx: np.ndarray          # (N_out, 2)
    outlier_q_values: np.ndarray           # (N_out,)
    result_raw: ReductionResult
    result_clean: ReductionResult
    diagnostics: dict[str, Any] = field(default_factory=dict)


def detect_dynamic_2d_outliers(
    img: np.ndarray,
    ai: pyFAI.AzimuthalIntegrator,
    static_mask: np.ndarray | None = None,
    n_rad_bins: int = 200,
    sigma_thresh: float = 5.5,
    two_sided: bool = False,
    anisotropy_aware: bool = True,
    min_pixels_per_ring: int = 16,
    min_abs_excess: float | None = None,
    max_iter: int = 2,
    unit: str = "q_A^-1",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Detect transient 2D zingers/hot-pixels/spurious spots per radial ring.

    Returns
    -------
    mask_outliers : bool array matching img.shape (True = outlier pixel)
    outlier_coords_yx : (N, 2) int array
    outlier_q_values : (N,) float array
    diagnostics : dict with summary statistics
    """
    arr = np.asarray(img, dtype=np.float64)
    ny, nx = arr.shape
    base_mask = np.zeros((ny, nx), dtype=bool)
    if static_mask is not None:
        sm = np.asarray(static_mask, dtype=bool)
        if sm.shape == arr.shape:
            base_mask = sm.copy()

    q_2d = np.asarray(ai.array_from_unit(shape=(ny, nx), typ="center", unit=unit), dtype=np.float64)
    chi_2d = np.asarray(ai.array_from_unit(shape=(ny, nx), typ="center", unit="chi_rad"), dtype=np.float64)

    valid_all = np.isfinite(arr) & np.isfinite(q_2d) & (~base_mask)
    if not np.any(valid_all):
        return np.zeros((ny, nx), dtype=bool), np.empty((0, 2), dtype=int), np.empty(0), {"n_outliers": 0}

    q_min = float(np.min(q_2d[valid_all]))
    q_max = float(np.max(q_2d[valid_all]))
    edges = np.linspace(q_min, q_max, int(n_rad_bins) + 1)
    bin_id = np.searchsorted(edges, q_2d, side="right") - 1
    bin_id = np.clip(bin_id, 0, int(n_rad_bins) - 1)

    if min_abs_excess is None:
        # Adaptive floor preventing false triggers on ultra-low integer photon-counting noise
        global_mad = float(1.4826 * np.median(np.abs(arr[valid_all] - np.median(arr[valid_all]))))
        abs_floor = max(4.0 * global_mad, 3.0) if np.max(arr[valid_all]) > 5 else max(3.0 * global_mad, 0.5)
    else:
        abs_floor = float(min_abs_excess)

    mask_outliers = np.zeros((ny, nx), dtype=bool)
    # Precompute pixel indices per radial bin for fast looping
    flat_valid = np.flatnonzero(valid_all)
    flat_bins = bin_id.ravel()[flat_valid]
    order = np.argsort(flat_bins)
    sorted_idx = flat_valid[order]
    sorted_bins = flat_bins[order]
    splits = np.searchsorted(sorted_bins, np.arange(int(n_rad_bins) + 1))

    flat_arr = arr.ravel()
    flat_chi = chi_2d.ravel()
    flat_out = np.zeros(ny * nx, dtype=bool)
    n_aniso_rings = 0

    for b in range(int(n_rad_bins)):
        lo, hi = int(splits[b]), int(splits[b + 1])
        pix = sorted_idx[lo:hi]
        if pix.size < min_pixels_per_ring:
            continue

        for _it in range(max_iter):
            active = ~flat_out[pix]
            p_act = pix[active]
            if p_act.size < min_pixels_per_ring:
                break
            vals = flat_arr[p_act]
            med = float(np.median(vals))

            if anisotropy_aware:
                # Fit robust low-order azimuthal harmonics (2-fold + 4-fold) only when ring shows real spread
                mad_raw = float(1.4826 * np.median(np.abs(vals - med)))
                if mad_raw > 1e-9:
                    c = flat_chi[p_act]
                    X = np.column_stack([
                        np.ones_like(c),
                        np.cos(2.0 * c),
                        np.sin(2.0 * c),
                        np.cos(4.0 * c),
                        np.sin(4.0 * c),
                    ])
                    try:
                        # Clip extreme spikes before estimating harmonic background so zingers don't tilt baseline
                        trim = np.abs(vals - med) <= max(4.0 * mad_raw, abs_floor)
                        if np.count_nonzero(trim) >= 12:
                            coef, *_ = np.linalg.lstsq(X[trim], vals[trim], rcond=None)
                            baseline = X @ coef
                            amp_harm = float(np.hypot(coef[1], coef[2]) + np.hypot(coef[3], coef[4]))
                            if amp_harm > 0.3 * max(abs(coef[0]), 1e-6):
                                n_aniso_rings += 1
                                resid = vals - baseline
                            else:
                                resid = vals - med
                        else:
                            resid = vals - med
                    except np.linalg.LinAlgError:
                        resid = vals - med
                else:
                    resid = vals - med
            else:
                resid = vals - med

            mad = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
            # Robust minimum scale avoids division by zero in flat integer-count rings
            scale = max(mad, abs_floor / max(sigma_thresh, 1.0))
            if two_sided:
                bad = (np.abs(resid) > sigma_thresh * scale) & (np.abs(resid) >= abs_floor)
            else:
                bad = (resid > sigma_thresh * scale) & (resid >= abs_floor)

            if not np.any(bad):
                break
            flat_out[p_act[bad]] = True

    mask_outliers = flat_out.reshape(ny, nx)
    ys, xs = np.nonzero(mask_outliers)
    coords = np.column_stack([ys, xs]) if ys.size else np.empty((0, 2), dtype=int)
    q_vals = q_2d[ys, xs] if ys.size else np.empty(0, dtype=np.float64)
    n_valid = int(np.count_nonzero(valid_all))

    diag = {
        "n_valid_pixels": n_valid,
        "n_outliers": int(ys.size),
        "outlier_fraction": float(ys.size / max(n_valid, 1)),
        "sigma_thresh": float(sigma_thresh),
        "abs_floor": float(abs_floor),
        "anisotropy_aware": bool(anisotropy_aware),
        "n_anisotropic_rings_modeled": int(n_aniso_rings),
        "top_outlier_q": [float(q) for q in np.sort(q_vals)[-10:]] if q_vals.size else [],
    }
    return mask_outliers, coords, q_vals, diag


def apply_dynamic_zinger_mask(
    img: np.ndarray,
    ai: pyFAI.AzimuthalIntegrator,
    config: ReductionConfig | None = None,
    static_mask: np.ndarray | None = None,
    source_name: str = "",
    sigma_thresh: float = 5.5,
    anisotropy_aware: bool = True,
    n_rad_bins: int = 200,
    min_abs_excess: float | None = None,
) -> DynamicMaskResult:
    """
    Detect transient 2D outliers on `img` and return both raw and dynamically-cleaned
    Pauw (2017) 1D reductions with full provenance.
    """
    cfg = config or ReductionConfig()
    res_raw = integrate_frame(img, ai, cfg, mask=static_mask, source_name=source_name)
    m_out, coords, q_vals, diag = detect_dynamic_2d_outliers(
        img,
        ai,
        static_mask=static_mask,
        n_rad_bins=n_rad_bins,
        sigma_thresh=sigma_thresh,
        anisotropy_aware=anisotropy_aware,
        min_abs_excess=min_abs_excess,
        unit=cfg.unit,
    )
    if static_mask is not None and np.asarray(static_mask).shape == img.shape:
        mask_dyn = np.asarray(static_mask, dtype=bool) | m_out
    else:
        mask_dyn = m_out.copy()

    res_clean = integrate_frame(img, ai, cfg, mask=mask_dyn, source_name=source_name)
    res_clean.metadata["static_mask_status"] = res_raw.metadata["mask_status"]
    if res_raw.metadata["mask_status"] == "shape_mismatch_not_applied":
        res_clean.metadata["warnings"].extend(res_raw.metadata["warnings"])
        res_clean.metadata["mask_status"] = "shape_mismatch_not_applied"
    res_clean.metadata["dynamic_mask_applied"] = True
    res_clean.metadata["dynamic_outlier_pixels"] = int(diag["n_outliers"])
    res_clean.metadata["dynamic_sigma_thresh"] = float(sigma_thresh)
    res_clean.metadata["dynamic_anisotropy_aware"] = bool(anisotropy_aware)

    return DynamicMaskResult(
        mask_dynamic=mask_dyn,
        mask_outliers=m_out,
        n_outlier_pixels=int(diag["n_outliers"]),
        outlier_fraction=float(diag["outlier_fraction"]),
        outlier_coords_yx=coords,
        outlier_q_values=q_vals,
        result_raw=res_raw,
        result_clean=res_clean,
        diagnostics=diag,
    )
