# -*- coding: utf-8 -*-
"""
Physics Guardrail Audit Engine (Pauw et al., 2017, J. Appl. Cryst. 50, 1800-1811).

Validates machine-readable SynXS 2.1 JSON recipes before execution or AI-agent invocation,
preventing silent physical mistakes such as clipping negative values in quantitative SAXS,
ignoring mask shape mismatches, or omitting transmission/flux normalization without enabling
Bayesian self-calibration.
"""

from __future__ import annotations

from typing import Any


ALLOWED_UNITS = {"q_A^-1", "q_nm^-1", "2th_deg", "2th_rad", "r_mm"}


def audit_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    """
    Audit a reduction/analysis recipe dictionary against Pauw (2017) best practices.

    Returns
    -------
    dict with keys: passed (bool), score (int, 0-100), errors (list[str]), warnings (list[str])
    """
    errors: list[str] = []
    warnings: list[str] = []
    score = 100

    task = str(recipe.get("task", "quantitative_saxs")).lower()

    # 1. Negative clipping check
    clip_neg = bool(recipe.get("clip_negative", False))
    if clip_neg:
        if "quant" in task or "saxs" in task:
            errors.append(
                "clip_negative=True biases weak signals upwards after background subtraction "
                "(violates unbiased noise statistics). Set clip_negative=False for quantitative SAXS."
            )
            score -= 30
        else:
            warnings.append("clip_negative=True is enabled; weak features near zero will be biased upward.")
            score -= 10

    # 2. Polarization factor check
    pol = recipe.get("polarization_factor", 0.95)
    if pol is not None:
        try:
            pol_f = float(pol)
            if not (-1.0 <= pol_f <= 1.0):
                errors.append(f"polarization_factor={pol_f} is outside physical bounds [-1, 1].")
                score -= 25
        except (TypeError, ValueError):
            errors.append(f"polarization_factor={pol!r} is not numeric.")
            score -= 25
    else:
        warnings.append("polarization_factor is None; polarization correction is disabled.")
        score -= 8

    # 3. Solid-angle correction check
    if not bool(recipe.get("correct_solid_angle", True)):
        warnings.append("correct_solid_angle=False; high-q intensities will be geometrically distorted.")
        score -= 10

    # 4. Normalization / transmission check
    has_monitor = float(recipe.get("monitor_counts", 1.0)) != 1.0 or bool(recipe.get("monitor_file"))
    has_trans = float(recipe.get("transmission", 1.0)) != 1.0
    bayesian_bg = bool(recipe.get("bayesian_bg_enabled", False))
    if recipe.get("transmission") is not None:
        tr = float(recipe.get("transmission", 1.0))
        if tr <= 0.0 or tr > 1.5:
            errors.append(f"transmission={tr} is unphysical (expected 0 < T <= 1.0).")
            score -= 25
    if float(recipe.get("monitor_counts", 1.0)) <= 0.0:
        errors.append("monitor_counts must be strictly positive.")
        score -= 25
    if float(recipe.get("exposure_time", 1.0)) <= 0.0:
        errors.append("exposure_time must be strictly positive.")
        score -= 25
    if float(recipe.get("thickness", 1.0)) <= 0.0:
        errors.append("thickness must be strictly positive.")
        score -= 25
    if recipe.get("subtract_background", False) and not (has_monitor or has_trans or bayesian_bg):
        warnings.append(
            "Background subtraction requested with unit monitor/transmission and "
            "bayesian_bg_enabled=False. Supply monitor/transmission logs or enable Engine 1 "
            "self-calibrating Bayesian background subtraction."
        )
        score -= 15

    # 5. Mask mismatch check
    mask_shape = recipe.get("mask_shape")
    img_shape = recipe.get("image_shape")
    if mask_shape is not None and img_shape is not None:
        if tuple(mask_shape) != tuple(img_shape):
            msg = f"Mask shape {tuple(mask_shape)} != image shape {tuple(img_shape)}."
            if recipe.get("strict_mask", False):
                errors.append(msg + " Aborting under strict_mask=True.")
                score -= 30
            else:
                warnings.append(msg + " Curve will be flagged as mask_status='shape_mismatch_not_applied'.")
                score -= 15

    # 6. Unit consistency check
    unit = str(recipe.get("unit", "q_A^-1"))
    if unit not in ALLOWED_UNITS:
        warnings.append(f"Non-standard unit '{unit}'; expected one of {sorted(ALLOWED_UNITS)}.")
        score -= 5

    # 7. Geometry format check
    poni_path = str(recipe.get("poni_path", ""))
    if poni_path.lower().endswith(".cif"):
        errors.append("poni_path ends with .cif; CIF files describe crystal structures, not detector geometry.")
        score -= 40

    # 8. Error model check
    if not recipe.get("error_model"):
        warnings.append("error_model is disabled; output intensities will lack propagated uncertainties.")
        score -= 10

    score = max(0, min(100, int(score)))
    return {
        "passed": len(errors) == 0,
        "score": score,
        "errors": errors,
        "warnings": warnings,
    }
