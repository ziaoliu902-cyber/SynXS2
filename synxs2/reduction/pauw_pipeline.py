# -*- coding: utf-8 -*-
"""
Modular Pauw et al. (2017) SAXS/WAXS Reduction Pipeline & Auditable Frame Curation.

Fixes all five mandatory Referee 2 issues:
1. Works directly on HDF5/NeXus + FabIO frames loaded via synxs2.io.
2. Applies polarization, solid-angle, monitor flux (I0), transmission (T), exposure (t),
   sample thickness (d), and absolute-scale calibration with propagated uncertainties.
3. Preserves negative values after background subtraction by DEFAULT (`clip_negative=False`).
4. Flags mask shape mismatches explicitly in both warnings and output metadata
   (`mask_status='shape_mismatch_not_applied'`), or raises when `strict_mask=True`.
5. Replaces the ambiguous "error correction / Replace Mode" terminology with
   `curate_replace_curve()` (Auditable Frame Curation), recording replacement source,
   interpolation method, out-of-range policy (never silent zero-fill!), and error handling.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

os.environ.setdefault("PYFAI_OPENCL", "False")

import numpy as np
import pyFAI
from scipy.interpolate import interp1d

from .. import __version__

pyFAI.use_opencl = False


@dataclass
class ReductionConfig:
    """Configuration for Pauw (2017) modular 2D -> 1D reduction."""

    poni_path: str = ""
    mask_path: str | None = None
    npt: int = 1000
    unit: str = "q_A^-1"
    radial_range: tuple[float, float] | None = None
    azimuth_range: tuple[float, float] | None = None
    polarization_factor: float | None = 0.95
    correct_solid_angle: bool = True
    error_model: str | None = "poisson"
    monitor_counts: float = 1.0
    transmission: float = 1.0
    exposure_time: float = 1.0
    thickness: float = 1.0
    absolute_scale: float = 1.0
    dark_current: float = 0.0
    clip_negative: bool = False  # DEFAULT FALSE for unbiased quantitative SAXS!
    strict_mask: bool = False
    dummy: float | None = None
    bg_q: np.ndarray | None = None
    bg_intensity: np.ndarray | None = None
    bg_sigma: np.ndarray | None = None
    bg_scale: float = 1.0
    bg_scale_err: float = 0.0
    method: tuple[str, str, str] = ("bbox", "csr", "cython")
    monitor_counts_err: float = 0.0
    transmission_err: float = 0.0
    exposure_time_err: float = 0.0
    thickness_err: float = 0.0
    absolute_scale_err: float = 0.0


@dataclass
class ReductionResult:
    """Reduced 1D scattering curve with propagated uncertainties and full provenance."""

    q: np.ndarray
    intensity: np.ndarray
    sigma_i: np.ndarray | None = None
    sigma_q: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _compute_norm_factor(config: ReductionConfig) -> float:
    if config.monitor_counts <= 0:
        raise ValueError("monitor_counts must be positive.")
    if config.transmission <= 0:
        raise ValueError("transmission must be positive.")
    if config.exposure_time <= 0:
        raise ValueError("exposure_time must be positive.")
    if config.thickness <= 0:
        raise ValueError("thickness must be positive.")
    return config.absolute_scale / (
        config.monitor_counts * config.transmission * config.exposure_time * config.thickness
    )


def _sigma_interp(x, sigma, q, edge=False):
    """Independent input bins. Adjacent output bins may share inputs."""
    x, sigma = np.asarray(x), np.asarray(sigma)
    order = np.argsort(x)
    x, sigma = x[order], sigma[order]
    if len(x) < 2 or np.any(np.diff(x) <= 0) or np.any(sigma < 0):
        raise ValueError("Need distinct coordinates and nonnegative errors")
    j = np.clip(np.searchsorted(x, q), 1, len(x)-1)
    t = np.clip((q-x[j-1])/(x[j]-x[j-1]), 0, 1)
    result = np.hypot((1-t)*sigma[j-1], t*sigma[j])
    return result if edge else np.where((q >= x[0]) & (q <= x[-1]), result, np.nan)


def integrate_frame(
    img: np.ndarray,
    ai: pyFAI.AzimuthalIntegrator,
    config: ReductionConfig | None = None,
    mask: np.ndarray | None = None,
    source_name: str = "",
) -> ReductionResult:
    """
    Integrate a single 2D detector image using pyFAI with Pauw (2017) modular corrections,
    explicit mask validation, unbiased negative-value preservation, and full provenance.
    """
    cfg = config or ReductionConfig()
    arr = np.asarray(img, dtype=np.float64)
    if cfg.dark_current != 0.0:
        arr = arr - float(cfg.dark_current)

    warnings_list: list[str] = []
    use_mask: np.ndarray | None = None
    mask_status = "none"
    masked_pixels = 0

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != arr.shape:
            msg = (
                f"Mask shape {m.shape} does not match image shape {arr.shape} "
                f"for '{source_name}'. Mask was NOT applied!"
            )
            if cfg.strict_mask:
                raise ValueError(msg)
            mask_status = "shape_mismatch_not_applied"
            warnings_list.append(msg)
        else:
            use_mask = m
            mask_status = "applied"
            masked_pixels = int(np.count_nonzero(m))

    kwargs: dict[str, Any] = {
        "npt": int(cfg.npt),
        "unit": cfg.unit,
        "correctSolidAngle": bool(cfg.correct_solid_angle),
        "mask": use_mask,
    }
    if cfg.polarization_factor is not None:
        kwargs["polarization_factor"] = float(cfg.polarization_factor)
    if cfg.radial_range is not None:
        kwargs["radial_range"] = tuple(cfg.radial_range)
    if cfg.azimuth_range is not None:
        kwargs["azimuth_range"] = tuple(cfg.azimuth_range)
    if cfg.error_model:
        kwargs["error_model"] = cfg.error_model
    if cfg.dummy is not None:
        kwargs["dummy"] = float(cfg.dummy)

    res = ai.integrate1d(arr, **kwargs)
    q = np.asarray(res.radial, dtype=np.float64)
    intensity = np.asarray(res.intensity, dtype=np.float64)
    sigma_i = np.asarray(res.sigma, dtype=np.float64) if getattr(res, "sigma", None) is not None else None

    # Pauw (2017) modular normalization: I_abs = S_abs * I_int / (I0 * T * t * d)
    norm_factor = _compute_norm_factor(cfg)
    intensity = intensity * norm_factor
    if sigma_i is not None:
        sigma_i = sigma_i * abs(norm_factor)

    errors = {k: float(getattr(cfg, k + "_err")) for k in
              ("monitor_counts", "transmission", "exposure_time", "thickness", "absolute_scale")}
    if any(v < 0 or not np.isfinite(v) for v in errors.values()) or not np.isfinite(norm_factor):
        raise ValueError("Invalid normalization or uncertainty")
    variance_factor = sum((norm_factor * v / getattr(cfg, k))**2
                          for k, v in errors.items() if k != "absolute_scale")
    variance_factor += (cfg.absolute_scale_err / (cfg.monitor_counts * cfg.transmission *
                                                cfg.exposure_time * cfg.thickness))**2
    if variance_factor:
        sigma_i = np.hypot(0 if sigma_i is None else sigma_i, np.asarray(res.intensity)*np.sqrt(variance_factor))

    # Optional background subtraction with full error propagation
    bg_applied = False
    if cfg.bg_q is not None and cfg.bg_intensity is not None:
        bg_q = np.asarray(cfg.bg_q, dtype=np.float64)
        bg_i = np.asarray(cfg.bg_intensity, dtype=np.float64)
        f_bg = interp1d(bg_q, bg_i, kind="linear", bounds_error=False, fill_value=np.nan)
        bg_interp = f_bg(q)
        intensity = intensity - cfg.bg_scale * bg_interp
        if sigma_i is not None or cfg.bg_sigma is not None or cfg.bg_scale_err:
            var = np.zeros_like(q) if sigma_i is None else sigma_i ** 2
            if cfg.bg_sigma is not None:
                bs_interp = _sigma_interp(bg_q, cfg.bg_sigma, q)
                var = var + (cfg.bg_scale * bs_interp) ** 2
            if cfg.bg_scale_err > 0.0:
                var = var + (cfg.bg_scale_err * bg_interp) ** 2
            sigma_i = np.sqrt(np.maximum(var, 0.0))
        bg_applied = True

    # Negative-value handling (PRESERVED by default!)
    negative_clipped_count = 0
    if cfg.clip_negative:
        neg_mask = np.isfinite(intensity) & (intensity < 0.0)
        negative_clipped_count = int(np.count_nonzero(neg_mask))
        intensity = np.where(neg_mask, 0.0, intensity)
        warnings_list.append(
            f"clip_negative=True zeroed {negative_clipped_count} bins; "
            "this biases weak signals upward in quantitative SAXS."
        )

    metadata: dict[str, Any] = {
        "software": f"SynXS {__version__}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_name": source_name,
        "image_shape": list(arr.shape),
        "poni_path": cfg.poni_path,
        "detector": getattr(ai.detector, "name", str(ai.detector)),
        "distance_m": float(ai.dist),
        "wavelength_A": float(ai.wavelength) * 1e10 if ai.wavelength else None,
        "mask_path": cfg.mask_path or "",
        "mask_status": mask_status,
        "mask_shape": list(mask.shape) if mask is not None else None,
        "masked_pixels": masked_pixels,
        "unit": cfg.unit,
        "npt": int(cfg.npt),
        "correct_solid_angle": bool(cfg.correct_solid_angle),
        "polarization_factor": cfg.polarization_factor,
        "error_model": cfg.error_model or "none",
        "monitor_counts": float(cfg.monitor_counts),
        "transmission": float(cfg.transmission),
        "exposure_time": float(cfg.exposure_time),
        "thickness": float(cfg.thickness),
        "normalization_errors": errors,
        "normalization_factor_variance": variance_factor,
        "absolute_scale": float(cfg.absolute_scale),
        "norm_factor_applied": float(norm_factor),
        "dark_current": float(cfg.dark_current),
        "bg_subtracted": bg_applied,
        "bg_scale": float(cfg.bg_scale) if bg_applied else None,
        "bg_scale_err": float(cfg.bg_scale_err) if bg_applied else None,
        "clip_negative": bool(cfg.clip_negative),
        "negative_clipped_count": negative_clipped_count,
        "warnings": warnings_list,
        "curation_history": [],
    }

    return ReductionResult(q=q, intensity=intensity, sigma_i=sigma_i, sigma_q=None, metadata=metadata)


def curate_replace_curve(
    target: ReductionResult,
    replacement: ReductionResult,
    out_of_range: str = "nan",
    reason: str = "user_curated_replacement",
) -> ReductionResult:
    """
    Auditable Frame Curation (replaces ambiguous 'error correction / Replace Mode').

    Replaces a corrupted/flagged 1D curve with an explicit user-supplied replacement curve.
    NOTE: This does NOT recover the original lost measurement; it records full provenance:
    - original & replacement source names
    - whether interpolation was performed (and grid mismatch)
    - exact out-of-range policy ('nan' or 'edge_hold' — NEVER silent zero-fill)
    - uncertainty propagation policy
    """
    if out_of_range not in ("nan", "edge_hold"):
        raise ValueError("out_of_range must be 'nan' or 'edge_hold' (silent zero-fill is forbidden).")

    q_tgt = np.asarray(target.q, dtype=np.float64)
    q_rep = np.asarray(replacement.q, dtype=np.float64)
    i_rep = np.asarray(replacement.intensity, dtype=np.float64)
    si_rep = np.asarray(replacement.sigma_i, dtype=np.float64) if replacement.sigma_i is not None else None
    sq_rep = np.asarray(replacement.sigma_q, dtype=np.float64) if replacement.sigma_q is not None else None

    same_grid = (q_tgt.shape == q_rep.shape) and np.allclose(q_tgt, q_rep, rtol=1e-7, atol=1e-10)
    if same_grid:
        new_i = i_rep.copy()
        new_si = si_rep.copy() if si_rep is not None else None
        new_sq = sq_rep.copy() if sq_rep is not None else None
        interp_used = False
        oor_count = 0
        uncertainty_policy = "copied_from_replacement" if si_rep is not None else "unavailable"
    else:
        interp_used = True
        in_bounds = (q_tgt >= q_rep.min()) & (q_tgt <= q_rep.max())
        oor_count = int(np.count_nonzero(~in_bounds))
        if out_of_range == "nan":
            f_i = interp1d(q_rep, i_rep, kind="linear", bounds_error=False, fill_value=np.nan)
            new_i = f_i(q_tgt)
            if si_rep is not None:
                new_si = _sigma_interp(q_rep, si_rep, q_tgt, edge=False)
                uncertainty_policy = "independent_variance_nan_oor"
            else:
                new_si = None
                uncertainty_policy = "unavailable"
            if sq_rep is not None:
                f_sq = interp1d(q_rep, sq_rep, kind="linear", bounds_error=False, fill_value=np.nan)
                new_sq = f_sq(q_tgt)
            else:
                new_sq = None
        else:  # edge_hold
            f_i = interp1d(
                q_rep, i_rep, kind="linear", bounds_error=False,
                fill_value=(float(i_rep[0]), float(i_rep[-1])),
            )
            new_i = f_i(q_tgt)
            if si_rep is not None:
                new_si = _sigma_interp(q_rep, si_rep, q_tgt, edge=True)
                uncertainty_policy = "independent_variance_edge_hold_oor"
            else:
                new_si = None
                uncertainty_policy = "unavailable"
            if sq_rep is not None:
                f_sq = interp1d(
                    q_rep, sq_rep, kind="linear", bounds_error=False,
                    fill_value=(float(sq_rep[0]), float(sq_rep[-1])),
                )
                new_sq = f_sq(q_tgt)
            else:
                new_sq = None

    meta = dict(target.metadata)
    history = list(meta.get("curation_history", []))
    history.append({
        "action": "curate_replace_curve",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "original_source": target.metadata.get("source_name", ""),
        "replacement_source": replacement.metadata.get("source_name", ""),
        "interpolated": interp_used,
        "interpolation_method": "linear" if interp_used else "none",
        "out_of_range_policy": out_of_range,
        "out_of_range_bins": oor_count,
        "uncertainty_policy": uncertainty_policy,
        "note": "Replaces curve with user-supplied data; does not recover original measurement.",
    })
    meta["curation_history"] = history
    meta["is_curated_replacement"] = True

    return ReductionResult(q=q_tgt.copy(), intensity=new_i, sigma_i=new_si, sigma_q=new_sq, metadata=meta)
