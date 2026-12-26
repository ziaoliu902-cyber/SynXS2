# -*- coding: utf-8 -*-
"""Built-in example plugins demonstrating the SynXS 2.1 extension API."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from .registry import register_exporter, register_monitor, register_qc_rule, register_saxs_model


@register_saxs_model(
    name="power_law_bg",
    param_names=["scale", "exponent", "bg"],
    description="Simple power-law scattering model I(q) = scale * q^(-exponent) + bg",
)
def power_law_bg_model(q: np.ndarray, scale: float = 1.0, exponent: float = 4.0, bg: float = 0.0) -> np.ndarray:
    """Power-law Porod/surface scattering model."""
    q_np = np.maximum(np.asarray(q, dtype=np.float64), 1e-8)
    return float(scale) * (q_np ** (-float(exponent))) + float(bg)


@register_monitor(
    name="esrf_bm29_json",
    extensions=(".json",),
    description="Parse ESRF BM29-style JSON beamline monitor metadata files.",
)
def parse_esrf_bm29_json(path: str) -> dict[str, Any]:
    """Parse JSON beamline monitor file containing diode_current, transmission, exposure_time."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {
        "format": "esrf_bm29_json",
        "source": os.path.basename(path),
        "monitor_counts": float(raw.get("diode_current", raw.get("I0", 1.0))),
        "transmission": float(raw.get("transmission", 1.0)),
        "exposure_time": float(raw.get("exposure_time", 1.0)),
        "raw": raw,
    }


@register_exporter(
    name="json_curve",
    extension=".curve.json",
    description="Export reduced 1D scattering curve and provenance metadata as compact JSON.",
)
def export_json_curve(
    path: str,
    q: np.ndarray,
    intensity: np.ndarray,
    sigma_i: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Write reduced 1D curve to JSON."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "q": np.asarray(q, dtype=float).tolist(),
        "intensity": np.asarray(intensity, dtype=float).tolist(),
        "sigma_i": np.asarray(sigma_i, dtype=float).tolist() if sigma_i is not None else None,
        "metadata": metadata or {},
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path


@register_qc_rule(
    name="high_q_flatness",
    description="Flag curves whose high-q tail has excessive relative variance (indicating unmasked zingers or beamstop bleed).",
)
def qc_rule_high_q_flatness(q: np.ndarray, intensity: np.ndarray, max_rel_std: float = 0.35) -> dict[str, Any]:
    """Check high-q plateau flatness."""
    q_np = np.asarray(q, dtype=np.float64)
    y_np = np.asarray(intensity, dtype=np.float64)
    n_hi = max(5, int(0.2 * q_np.size))
    tail = y_np[-n_hi:]
    tail = tail[np.isfinite(tail)]
    if tail.size < 3:
        return {"passed": False, "metric": float("nan"), "reason": "insufficient_high_q_points"}
    med = float(np.median(tail))
    std = float(1.4826 * np.median(np.abs(tail - med)))
    rel = std / max(abs(med), 1e-6)
    return {"passed": bool(rel <= max_rel_std), "metric": round(rel, 4), "threshold": float(max_rel_std)}
