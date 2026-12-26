# -*- coding: utf-8 -*-
"""
GIWAXS / GISAXS Reciprocal-Space ``(q_r, q_z)`` Remapping & Pole Figures (`synxs2.reciprocal.giwaxs_remap`).

Transforms 2D area-detector images from pixel coordinates into sample-frame reciprocal
space ``(q_x, q_y, q_z, q_r)`` using exact Ewald-sphere geometry rotated by grazing
incidence angle ``alpha_i``. Explicitly tracks the geometrically inaccessible
``missing_wedge_mask`` near ``q_r = 0``, applies optional Lorentz / polarization /
solid-angle corrections, and extracts quantitative pole figures & linecuts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..reduction.anisotropy import HermanOrientationResult, compute_hermans_orientation


@dataclass
class GIWAXSGeometry:
    """Grazing-incidence sample geometry metadata."""

    alpha_i_deg: float
    wavelength_A: float
    sample_tilt_deg: float = 0.0
    sample_roll_deg: float = 0.0


@dataclass
class ReciprocalSpaceMap:
    """Remapped 2D reciprocal-space intensity map ``I(q_z, q_r)``."""

    qr: np.ndarray                      # (n_qr,) bin centers in A^-1
    qz: np.ndarray                      # (n_qz,) bin centers in A^-1
    intensity: np.ndarray               # (n_qz, n_qr), NaN where unobserved / missing wedge
    counts: np.ndarray                  # (n_qz, n_qr) detector pixel coverage
    missing_wedge_mask: np.ndarray      # (n_qz, n_qr) bool, True where unmapped/wedge
    geometry: GIWAXSGeometry
    signed_qr: bool
    corrections: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "qr_range": [float(self.qr[0]), float(self.qr[-1])],
            "qz_range": [float(self.qz[0]), float(self.qz[-1])],
            "shape": list(self.intensity.shape),
            "alpha_i_deg": self.geometry.alpha_i_deg,
            "wavelength_A": self.geometry.wavelength_A,
            "missing_wedge_fraction": round(float(np.mean(self.missing_wedge_mask)), 4),
            "signed_qr": self.signed_qr,
            "corrections": self.corrections,
        }


def compute_giwaxs_q_grid(
    ai: Any,
    image_shape: tuple[int, int],
    alpha_i_deg: float = 0.15,
    signed_qr: bool = True,
) -> dict[str, np.ndarray]:
    """
    Compute per-pixel sample-frame scattering vectors ``(qx, qy, qz, qr, q_mag)`` in ``A^-1``.

    Convention:
      - Lab beam along ``+x`` (horizontal), detector vertical along ``+z`` (out-of-plane),
        horizontal transverse along ``+y`` (in-plane).
      - Grazing incidence rotates the incoming beam downward by ``alpha_i`` relative to
        the substrate plane (``k_i = k0 * (cos(alpha_i), 0, -sin(alpha_i))``).
    """
    wl_A = float(ai.wavelength) * 1e10
    k0 = 2.0 * np.pi / wl_A
    if hasattr(ai, "center_array"):
        tth = np.asarray(ai.center_array(image_shape, unit="2th_rad"), dtype=np.float64)
        chi = np.asarray(ai.center_array(image_shape, unit="chi_rad"), dtype=np.float64)
    else:
        tth = np.asarray(ai.twoThetaArray(image_shape), dtype=np.float64)
        chi = np.asarray(ai.chiArray(image_shape), dtype=np.float64)

    # Exiting wavevector direction in lab frame
    # Note: pyFAI chi=0 points downward or along detector axis depending on convention;
    # mapping cos(chi) -> vertical (z), sin(chi) -> horizontal (y) preserves standard ring orientation.
    sin_tth = np.sin(tth)
    ux = np.cos(tth)
    uy = sin_tth * np.sin(chi)
    uz = sin_tth * np.cos(chi)

    ai_rad = np.radians(float(alpha_i_deg))
    ca, sa = np.cos(ai_rad), np.sin(ai_rad)

    # Rotate outgoing unit vector from lab to sample frame by -alpha_i around y-axis
    # and subtract k_i = (1, 0, 0) rotated into sample frame -> (ca, 0, -sa)
    qx = k0 * (ux * ca + uz * sa - ca)
    qy = k0 * uy
    qz = k0 * (-ux * sa + uz * ca + sa)

    qr_mag = np.sqrt(qx ** 2 + qy ** 2)
    qr = np.where(qy >= 0.0, qr_mag, -qr_mag) if signed_qr else qr_mag
    q_mag = np.sqrt(qr_mag ** 2 + qz ** 2)
    # Missing-wedge condition: pure vertical qz at qr=0 is geometrically forbidden for reflection GIWAXS
    # when total exit angle is non-negative and incidence angle > 0.
    return {
        "qx": qx,
        "qy": qy,
        "qz": qz,
        "qr": qr,
        "q_mag": q_mag,
        "two_theta": tth,
        "chi": chi,
    }


def remap_to_qr_qz(
    img: np.ndarray,
    ai: Any,
    alpha_i_deg: float = 0.15,
    mask: np.ndarray | None = None,
    n_qr: int = 220,
    n_qz: int = 220,
    qr_range: tuple[float, float] | None = None,
    qz_range: tuple[float, float] | None = None,
    signed_qr: bool = True,
    polarization_factor: float | None = 0.95,
    correct_solid_angle: bool = True,
    lorentz_corr: bool = True,
) -> ReciprocalSpaceMap:
    """Remap a 2D detector image onto a uniform ``(q_r, q_z)`` reciprocal-space grid."""
    data = np.asarray(img, dtype=np.float64).copy()
    shape = data.shape
    wl_A = float(ai.wavelength) * 1e10
    grid = compute_giwaxs_q_grid(ai, shape, alpha_i_deg=alpha_i_deg, signed_qr=signed_qr)

    # Apply detector corrections before rebinning
    if correct_solid_angle:
        sa = np.asarray(ai.solidAngleArray(shape), dtype=np.float64)
        data = data / np.maximum(sa, 1e-12)
    if polarization_factor is not None:
        pol = np.asarray(ai.polarization(shape, factor=float(polarization_factor)), dtype=np.float64)
        data = data / np.maximum(np.abs(pol), 1e-6)
    if lorentz_corr:
        # Standard fiber-texture Lorentz factor sin(chi_polar) with soft floor to prevent blow-up at pole
        q_safe = np.maximum(grid["q_mag"], 1e-6)
        sin_polar = np.clip(np.abs(grid["qr"]) / q_safe, 0.05, 1.0)
        data = data * sin_polar

    valid = np.isfinite(data)
    if mask is not None and mask.shape == shape:
        valid &= ~np.asarray(mask, dtype=bool)

    qr_v = grid["qr"][valid]
    qz_v = grid["qz"][valid]
    val_v = data[valid]
    if qr_v.size == 0:
        raise ValueError("No valid unmasked pixels left for GIWAXS remapping.")

    if qr_range is None:
        qmin, qmax = float(np.percentile(qr_v, 0.5)), float(np.percentile(qr_v, 99.5))
        qr_range = (qmin, qmax)
    if qz_range is None:
        zmin, zmax = float(np.percentile(qz_v, 0.5)), float(np.percentile(qz_v, 99.5))
        qz_range = (zmin, zmax)

    qr_edges = np.linspace(qr_range[0], qr_range[1], int(n_qr) + 1)
    qz_edges = np.linspace(qz_range[0], qz_range[1], int(n_qz) + 1)
    qr_centers = 0.5 * (qr_edges[:-1] + qr_edges[1:])
    qz_centers = 0.5 * (qz_edges[:-1] + qz_edges[1:])

    counts, _, _ = np.histogram2d(qz_v, qr_v, bins=[qz_edges, qr_edges])
    weighted, _, _ = np.histogram2d(qz_v, qr_v, bins=[qz_edges, qr_edges], weights=val_v)

    missing_wedge = counts == 0
    intensity = np.where(~missing_wedge, weighted / np.maximum(counts, 1.0), np.nan)

    return ReciprocalSpaceMap(
        qr=qr_centers,
        qz=qz_centers,
        intensity=intensity,
        counts=counts.astype(np.int32),
        missing_wedge_mask=missing_wedge,
        geometry=GIWAXSGeometry(alpha_i_deg=float(alpha_i_deg), wavelength_A=wl_A),
        signed_qr=bool(signed_qr),
        corrections={
            "solid_angle": bool(correct_solid_angle),
            "polarization_factor": polarization_factor,
            "lorentz_sin_chi": bool(lorentz_corr),
        },
    )


def extract_pole_figure_cut(
    rmap: ReciprocalSpaceMap,
    q_center: float,
    q_width: float = 0.08,
    n_chi: int = 90,
) -> dict[str, Any]:
    """
    Extract an azimuthal pole figure ``I(chi)`` along a ring ``|q| = q_center +/- q_width/2``
    on a remapped ``(q_r, q_z)`` grid (``chi = 0`` along ``q_z`` out-of-plane axis).
    """
    QR, QZ = np.meshgrid(rmap.qr, rmap.qz)
    Q = np.sqrt(QR ** 2 + QZ ** 2)
    sel = (np.abs(Q - q_center) <= q_width * 0.5) & np.isfinite(rmap.intensity) & (QZ >= 0.0)
    if not np.any(sel):
        raise ValueError(f"No valid pixels in pole-figure shell q={q_center:.3f} +/- {q_width*0.5:.3f} A^-1.")

    chi_deg = np.degrees(np.arctan2(np.abs(QR[sel]), np.maximum(QZ[sel], 1e-9)))  # [0, 90] deg
    vals = rmap.intensity[sel]
    edges = np.linspace(0.0, 90.0, int(n_chi) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cnt, _ = np.histogram(chi_deg, bins=edges)
    wsum, _ = np.histogram(chi_deg, bins=edges, weights=vals)
    prof = np.where(cnt > 0, wsum / np.maximum(cnt, 1), np.nan)

    valid_p = np.isfinite(prof)
    hermans_fh = float("nan")
    mean_cos2 = float("nan")
    if int(np.sum(valid_p)) >= 5:
        chi_v = np.radians(centers[valid_p])
        wt_v = np.maximum(prof[valid_p], 0.0) * np.sin(chi_v)
        denom = float(np.trapezoid(wt_v, chi_v))
        if denom > 1e-12:
            mean_cos2 = float(np.trapezoid(wt_v * (np.cos(chi_v) ** 2), chi_v) / denom)
            hermans_fh = float(0.5 * (3.0 * mean_cos2 - 1.0))

    return {
        "q_center": float(q_center),
        "q_width": float(q_width),
        "chi_deg": centers,
        "intensity": prof,
        "counts": cnt,
        "hermans_fH": hermans_fh,
        "hermans_mean_cos2": mean_cos2,
    }


def extract_q_linecut(
    rmap: ReciprocalSpaceMap,
    axis: str = "qr",
    fixed_range: tuple[float, float] = (0.05, 0.25),
) -> dict[str, np.ndarray]:
    """Integrate a 1D in-plane (``axis='qr'``) or out-of-plane (``axis='qz'``) linecut."""
    if axis == "qr":
        sel = (rmap.qz >= fixed_range[0]) & (rmap.qz <= fixed_range[1])
        sub = rmap.intensity[sel, :]
        valid = np.isfinite(sub)
        cnt = np.sum(valid, axis=0)
        tot = np.sum(np.where(valid, sub, 0.0), axis=0)
        return {"q": rmap.qr.copy(), "intensity": np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan), "axis": np.array(["qr"])}
    elif axis == "qz":
        sel = (rmap.qr >= fixed_range[0]) & (rmap.qr <= fixed_range[1])
        sub = rmap.intensity[:, sel]
        valid = np.isfinite(sub)
        cnt = np.sum(valid, axis=1)
        tot = np.sum(np.where(valid, sub, 0.0), axis=1)
        return {"q": rmap.qz.copy(), "intensity": np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan), "axis": np.array(["qz"])}
    raise ValueError(f"axis must be 'qr' or 'qz', got {axis!r}.")
