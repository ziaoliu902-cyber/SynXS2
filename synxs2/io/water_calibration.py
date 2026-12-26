# -*- coding: utf-8 -*-
"""
Absolute-intensity water calibration module following Orthaber, Bergmann & Glatter (2000),
J. Appl. Cryst. 33, 218-225, and Dreiss, Jack & Heenan (2006).

Pure water exhibits an almost q-independent isothermal-compressibility forward scattering:
    dSigma/dOmega(0, T) = rho(T)^2 * k_B * T * beta_T(T) * (N_A * b_w / M_w)^2   [cm^-1]

Standard values:
    20 °C : 0.01632 cm^-1
    25 °C : 0.01647 cm^-1
    37 °C : 0.01701 cm^-1

Given reduced water and empty-capillary curves measured in identical geometry, this module
estimates the absolute calibration factor K_abs (cm^-1 per detector intensity unit) and its
propagated uncertainty sigma_K_abs over a flat plateau q-window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


# Physical constants (SI)
_KB = 1.380649e-23          # J / K
_NA = 6.02214076e23         # mol^-1
_R0_CM = 2.8179403262e-13   # classical electron radius in cm
_M_H2O_KG = 0.01801528      # kg / mol
_Z_H2O = 10.0               # electrons per water molecule


# Tabulated NIST/IAPWS liquid water density (kg/m^3) & isothermal compressibility (10^-10 Pa^-1)
# from 5 to 80 °C (1 atm)
_WATER_TEMP_C = np.array([5, 10, 15, 20, 22, 25, 30, 35, 37, 40, 50, 60, 70, 80], dtype=np.float64)
_WATER_RHO_KGM3 = np.array([
    999.965, 999.700, 999.100, 998.207, 997.773, 997.048,
    995.650, 994.035, 993.332, 992.219, 988.036, 983.199,
    977.765, 971.790,
], dtype=np.float64)
_WATER_BETA_T_GPAINV = np.array([
    0.4917, 0.4781, 0.4673, 0.4589, 0.4562, 0.4525,
    0.4477, 0.4445, 0.4437, 0.4424, 0.4417, 0.4450,
    0.4516, 0.4614,
], dtype=np.float64)  # 1/GPa = 10^-9 Pa^-1


def water_density_kg_m3(temperature_c: float) -> float:
    """Interpolated pure liquid water density in kg/m^3 for 5 <= T <= 80 °C."""
    if not (0.0 <= temperature_c <= 95.0):
        raise ValueError(f"Temperature {temperature_c} °C outside valid range [0, 95] °C.")
    return float(np.interp(temperature_c, _WATER_TEMP_C, _WATER_RHO_KGM3))


def water_isothermal_compressibility(temperature_c: float) -> float:
    """Interpolated isothermal compressibility beta_T of pure water in Pa^-1."""
    if not (0.0 <= temperature_c <= 95.0):
        raise ValueError(f"Temperature {temperature_c} °C outside valid range [0, 95] °C.")
    beta_gpa_inv = float(np.interp(temperature_c, _WATER_TEMP_C, _WATER_BETA_T_GPAINV))
    return beta_gpa_inv * 1e-9


def water_absolute_scattering_cm_inv(temperature_c: float = 20.0) -> float:
    """
    Compute theoretical absolute forward X-ray scattering of pure water in cm^-1
    using the Orthaber, Bergmann & Glatter (2000) thermodynamic formula:

        I_w(0, T) = rho_n(T) * k_B * T * beta_T(T) * (Z_H2O * r_0)^2 * rho_n(T)
                  = n(T)^2 * k_B * T * beta_T(T) * (10 * r_0)^2   [cm^-1]
    """
    T_K = float(temperature_c) + 273.15
    rho = water_density_kg_m3(temperature_c)         # kg/m^3
    beta_t = water_isothermal_compressibility(temperature_c)  # Pa^-1
    # Number density in molecules / m^3
    n_m3 = rho * _NA / _M_H2O_KG
    # Number density in molecules / cm^3
    n_cm3 = n_m3 * 1e-6
    # Wait: units check -> k_B * T [J], beta_T [Pa^-1 = m^3/J], so k_B*T*beta_T is in m^3.
    # Multiply by n_m3^2 -> m^-3; multiply by r_0_m^2 [m^2] -> m^-1; divide by 100 -> cm^-1.
    r0_m = _R0_CM * 1e-2
    ds_do_m_inv = (n_m3 ** 2) * _KB * T_K * beta_t * ((_Z_H2O * r0_m) ** 2)
    ds_do_cm_inv = ds_do_m_inv * 1e-2
    # Sanity cross-check: at 20 °C this yields ~0.01632 cm^-1
    _ = n_cm3
    return float(ds_do_cm_inv)


@dataclass
class WaterCalibrationResult:
    """Result of secondary-standard absolute intensity calibration using water."""

    temperature_c: float
    thickness_cm: float
    i_water_theory_cm_inv: float
    i_water_net_plateau: float
    sigma_water_net_plateau: float
    k_abs_cm_inv: float
    sigma_k_abs_cm_inv: float
    q_range_used: tuple[float, float]
    n_bins_used: int
    plateau_flatness_slope: float
    transmission_water: float
    transmission_empty: float
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature_c": self.temperature_c,
            "thickness_cm": self.thickness_cm,
            "i_water_theory_cm_inv": self.i_water_theory_cm_inv,
            "i_water_net_plateau": self.i_water_net_plateau,
            "sigma_water_net_plateau": self.sigma_water_net_plateau,
            "k_abs_cm_inv": self.k_abs_cm_inv,
            "sigma_k_abs_cm_inv": self.sigma_k_abs_cm_inv,
            "q_range_used": list(self.q_range_used),
            "n_bins_used": self.n_bins_used,
            "plateau_flatness_slope": self.plateau_flatness_slope,
            "transmission_water": self.transmission_water,
            "transmission_empty": self.transmission_empty,
            "warnings": self.warnings,
        }


def compute_water_abs_scale(
    q_water: np.ndarray,
    I_water: np.ndarray,
    sigma_water: np.ndarray | None,
    q_empty: np.ndarray,
    I_empty: np.ndarray,
    sigma_empty: np.ndarray | None = None,
    temperature_c: float = 20.0,
    thickness_cm: float = 0.1,
    q_plateau: tuple[float, float] = (0.10, 0.35),
    transmission_water: float = 1.0,
    transmission_empty: float = 1.0,
) -> WaterCalibrationResult:
    """
    Compute the absolute calibration scale factor K_abs (cm^-1 per detector unit) so that:
        I_abs(q) [cm^-1] = K_abs * I_sample_net(q) / (thickness_sample_cm / thickness_cm)

    Assumes I_water and I_empty are already normalized by monitor counts and exposure time;
    transmission scaling (I_water / T_water - I_empty / T_empty) is applied if provided.
    """
    if thickness_cm <= 0:
        raise ValueError("thickness_cm must be strictly positive.")
    if transmission_water <= 0 or transmission_empty <= 0:
        raise ValueError("Transmissions must be strictly positive.")

    qw = np.asarray(q_water, dtype=np.float64)
    Iw = np.asarray(I_water, dtype=np.float64) / float(transmission_water)
    sw = (
        np.asarray(sigma_water, dtype=np.float64) / float(transmission_water)
        if sigma_water is not None
        else None
    )

    qe = np.asarray(q_empty, dtype=np.float64)
    Ie = np.interp(qw, qe, np.asarray(I_empty, dtype=np.float64)) / float(transmission_empty)
    se = (
        np.interp(qw, qe, np.asarray(sigma_empty, dtype=np.float64)) / float(transmission_empty)
        if sigma_empty is not None
        else None
    )

    I_net = Iw - Ie
    if sw is not None and se is not None:
        s_net = np.sqrt(np.maximum(sw ** 2 + se ** 2, 1e-24))
    elif sw is not None:
        s_net = np.maximum(sw, 1e-12)
    else:
        s_net = None

    q_lo, q_hi = float(q_plateau[0]), float(q_plateau[1])
    mask = np.isfinite(qw) & np.isfinite(I_net) & (qw >= q_lo) & (qw <= q_hi)
    n_bins = int(np.count_nonzero(mask))
    if n_bins < 5:
        raise ValueError(
            f"Fewer than 5 valid bins in water plateau q_range=[{q_lo}, {q_hi}] "
            f"(available q=[{qw.min():.4f}, {qw.max():.4f}])."
        )

    qp = qw[mask]
    Ip = I_net[mask]
    if s_net is not None:
        sp = np.where(np.isfinite(s_net[mask]) & (s_net[mask] > 0), s_net[mask], np.nanmedian(s_net[mask]))
        w = 1.0 / np.maximum(sp ** 2, 1e-24)
        mean_net = float(np.sum(w * Ip) / np.sum(w))
        stat_err = float(np.sqrt(1.0 / np.sum(w)))
        disp_err = float(np.std(Ip, ddof=1) / np.sqrt(n_bins))
        err_net = max(stat_err, disp_err)
    else:
        mean_net = float(np.mean(Ip))
        err_net = float(np.std(Ip, ddof=1) / np.sqrt(n_bins))

    if mean_net <= 0:
        raise ValueError(
            f"Net water scattering on plateau [{q_lo}, {q_hi}] is non-positive ({mean_net:.4e}). "
            "Check empty-cell subtraction or transmission scaling."
        )

    # Check plateau flatness (linear slope relative to mean level)
    slope = float(np.polyfit(qp, Ip, 1)[0])
    warnings: list[str] = []
    rel_tilt = abs(slope * (q_hi - q_lo)) / mean_net
    if rel_tilt > 0.10:
        warnings.append(
            f"Water plateau exhibits {rel_tilt * 100:.1f}% relative variation across [{q_lo}, {q_hi}]; "
            "verify empty-capillary subtraction or choose a flatter q-window."
        )

    i_theory = water_absolute_scattering_cm_inv(temperature_c)
    # K_abs * (mean_net / thickness_cm) = i_theory  =>  K_abs = i_theory * thickness_cm / mean_net
    k_abs = float(i_theory * float(thickness_cm) / mean_net)
    sigma_k_abs = float(k_abs * (err_net / mean_net))

    return WaterCalibrationResult(
        temperature_c=float(temperature_c),
        thickness_cm=float(thickness_cm),
        i_water_theory_cm_inv=i_theory,
        i_water_net_plateau=mean_net,
        sigma_water_net_plateau=err_net,
        k_abs_cm_inv=k_abs,
        sigma_k_abs_cm_inv=sigma_k_abs,
        q_range_used=(float(qp.min()), float(qp.max())),
        n_bins_used=n_bins,
        plateau_flatness_slope=slope,
        transmission_water=float(transmission_water),
        transmission_empty=float(transmission_empty),
        warnings=warnings,
    )


def apply_water_abs_scale(
    intensity: np.ndarray,
    sigma_i: np.ndarray | None,
    calib: WaterCalibrationResult,
    sample_thickness_cm: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Convert normalized net sample intensity to absolute units (cm^-1) with propagated uncertainty."""
    d_cm = calib.thickness_cm if sample_thickness_cm is None else float(sample_thickness_cm)
    if d_cm <= 0:
        raise ValueError("sample_thickness_cm must be strictly positive.")
    scale = calib.k_abs_cm_inv / d_cm
    I_np = np.asarray(intensity, dtype=np.float64)
    I_abs = I_np * scale
    if sigma_i is None:
        return I_abs, None
    si_np = np.asarray(sigma_i, dtype=np.float64)
    sig_scale = calib.sigma_k_abs_cm_inv / d_cm
    sig_abs = np.sqrt(np.maximum((scale * si_np) ** 2 + (sig_scale * I_np) ** 2, 0.0))
    return I_abs, sig_abs
