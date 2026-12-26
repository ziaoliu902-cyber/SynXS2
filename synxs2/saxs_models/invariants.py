# -*- coding: utf-8 -*-
"""
Model-independent SAXS invariants and shape diagnostics:
- Auto-Guinier (`auto_guinier`): scans valid low-q windows enforcing q_max * Rg <= 1.3
- Porod analysis (`porod_analysis`): Porod constant Kp, fluctuation background B,
  scattering invariant Q, Porod volume Vp, specific surface S/V
- Dimensionless Kratky & Porod-Debye transforms
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class GuinierResult:
    """Result of automated Guinier window search."""

    rg: float
    rg_err: float
    i0: float
    i0_err: float
    q_min_used: float
    q_max_used: float
    q_min_rg: float
    q_max_rg: float
    n_points: int
    r2: float
    chi2_red: float
    quality_score: float
    q_window: np.ndarray
    ln_i_obs: np.ndarray
    ln_i_fit: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "rg": self.rg,
            "rg_err": self.rg_err,
            "i0": self.i0,
            "i0_err": self.i0_err,
            "q_min_used": self.q_min_used,
            "q_max_used": self.q_max_used,
            "q_min_rg": self.q_min_rg,
            "q_max_rg": self.q_max_rg,
            "n_points": self.n_points,
            "r2": self.r2,
            "chi2_red": self.chi2_red,
            "quality_score": self.quality_score,
        }


@dataclass
class PorodResult:
    """Model-independent Porod & invariant analysis."""

    kp_porod: float
    kp_porod_err: float
    b_fluct: float
    b_fluct_err: float
    q_invariant: float
    porod_volume: float
    specific_surface_ratio: float
    porod_q_range: tuple[float, float]
    r2_porod_fit: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "kp_porod": self.kp_porod,
            "kp_porod_err": self.kp_porod_err,
            "b_fluct": self.b_fluct,
            "b_fluct_err": self.b_fluct_err,
            "q_invariant": self.q_invariant,
            "porod_volume": self.porod_volume,
            "specific_surface_ratio": self.specific_surface_ratio,
            "porod_q_range": list(self.porod_q_range),
            "r2_porod_fit": self.r2_porod_fit,
        }


def auto_guinier(
    q: np.ndarray,
    I: np.ndarray,
    sigma_i: np.ndarray | None = None,
    q_rg_max: float = 1.30,
    min_points: int = 8,
    max_start_idx: int = 25,
) -> GuinierResult:
    """
    Automatically identify the optimal low-q Guinier window satisfying:
        ln I(q) = ln I(0) - (Rg^2 / 3) * q^2,   with q_max * Rg <= q_rg_max (default 1.3).
    """
    q_np = np.asarray(q, dtype=np.float64)
    I_np = np.asarray(I, dtype=np.float64)
    valid = np.isfinite(q_np) & np.isfinite(I_np) & (q_np > 0) & (I_np > 0)
    qv = q_np[valid]
    Iv = I_np[valid]
    if qv.size < min_points:
        raise ValueError(f"Need at least {min_points} positive points for Guinier analysis.")

    if sigma_i is not None:
        sv = np.asarray(sigma_i, dtype=np.float64)[valid]
        pos = sv[np.isfinite(sv) & (sv > 0)]
        med = float(np.median(pos)) if pos.size else max(float(np.std(Iv)) * 0.02, 1e-6)
        sv = np.where(np.isfinite(sv) & (sv > 0), sv, med)
    else:
        sv = np.maximum(np.abs(Iv) * 0.02, 1e-6)

    y = np.log(Iv)
    sig_y = sv / np.maximum(Iv, 1e-12)
    x = qv ** 2
    w = 1.0 / np.maximum(sig_y ** 2, 1e-24)

    best: tuple[float, GuinierResult] | None = None
    n_max = min(qv.size, 120)
    s_lim = min(max_start_idx, n_max - min_points)

    for i0 in range(max(1, s_lim)):
        for i1 in range(i0 + min_points, n_max + 1):
            xw = x[i0:i1]
            yw = y[i0:i1]
            ww = w[i0:i1]
            X = np.column_stack([xw, np.ones_like(xw)])
            XtWX = X.T @ (ww[:, None] * X)
            det = float(np.linalg.det(XtWX))
            if det <= 1e-24:
                continue
            cov = np.linalg.inv(XtWX)
            slope, intercept = cov @ (X.T @ (ww * yw))
            if slope >= 0:
                continue
            rg = float(np.sqrt(-3.0 * slope))
            q_max_rg = float(qv[i1 - 1] * rg)
            if q_max_rg > q_rg_max * 1.05:
                break  # extending window further only increases q*Rg

            q_min_rg = float(qv[i0] * rg)
            if q_min_rg > 0.9:
                continue

            pred = slope * xw + intercept
            resid = yw - pred
            chi2 = float(np.sum(ww * (resid ** 2)))
            dof = max((i1 - i0) - 2, 1)
            chi2_red = chi2 / dof

            ss_res = float(np.sum(resid ** 2))
            ss_tot = float(np.sum((yw - np.mean(yw)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-30)

            # Scoring favors long windows, high R^2, low chi2_red, and q_max*Rg close to ideal 1.2
            len_bonus = min((i1 - i0) / 25.0, 1.0)
            chi_term = 1.0 / (1.0 + abs(np.log10(max(chi2_red, 0.05))))
            range_term = 1.0 - 0.5 * abs(q_max_rg - min(1.2, q_rg_max))
            score = max(0.0, (0.45 * r2 + 0.25 * len_bonus + 0.20 * chi_term + 0.10 * range_term))

            if best is None or score > best[0]:
                i0_val = float(np.exp(intercept))
                slope_err = float(np.sqrt(max(cov[0, 0], 0.0)))
                int_err = float(np.sqrt(max(cov[1, 1], 0.0)))
                rg_err = float(1.5 * slope_err / max(rg, 1e-9))
                i0_err = float(i0_val * int_err)
                best = (
                    score,
                    GuinierResult(
                        rg=rg,
                        rg_err=rg_err,
                        i0=i0_val,
                        i0_err=i0_err,
                        q_min_used=float(qv[i0]),
                        q_max_used=float(qv[i1 - 1]),
                        q_min_rg=q_min_rg,
                        q_max_rg=q_max_rg,
                        n_points=int(i1 - i0),
                        r2=float(r2),
                        chi2_red=float(chi2_red),
                        quality_score=float(score),
                        q_window=qv[i0:i1].copy(),
                        ln_i_obs=yw.copy(),
                        ln_i_fit=pred.copy(),
                    ),
                )

    if best is None:
        raise ValueError("No valid Guinier region found satisfying q_max * Rg <= 1.3.")
    return best[1]


def porod_analysis(
    q: np.ndarray,
    I: np.ndarray,
    sigma_i: np.ndarray | None = None,
    porod_q_range: tuple[float, float] | None = None,
    i0: float | None = None,
) -> PorodResult:
    """
    Fit high-q Porod law I(q) = Kp * q^-4 + B_fluct and compute invariant Q,
    Porod volume Vp = 2 * pi^2 * I(0) / Q, and specific surface ratio S/V = pi * Kp / Q.
    """
    q_np = np.asarray(q, dtype=np.float64)
    I_np = np.asarray(I, dtype=np.float64)
    valid = np.isfinite(q_np) & np.isfinite(I_np) & (q_np > 0)
    qv, Iv = q_np[valid], I_np[valid]
    if qv.size < 15:
        raise ValueError("Need at least 15 valid points for Porod analysis.")

    if sigma_i is not None:
        sv = np.asarray(sigma_i, dtype=np.float64)[valid]
        pos = sv[np.isfinite(sv) & (sv > 0)]
        med = float(np.median(pos)) if pos.size else max(float(np.std(Iv)) * 0.02, 1e-6)
        sv = np.where(np.isfinite(sv) & (sv > 0), sv, med)
    else:
        sv = np.maximum(np.abs(Iv) * 0.02, 1e-6)

    if porod_q_range is not None:
        pm = (qv >= float(porod_q_range[0])) & (qv <= float(porod_q_range[1]))
    else:
        q_lo = float(qv.min() + 0.65 * (qv.max() - qv.min()))
        pm = qv >= q_lo
    if np.count_nonzero(pm) < 5:
        pm = np.arange(qv.size) >= max(0, qv.size - 15)

    qp, Ip, sp = qv[pm], Iv[pm], sv[pm]
    # Linear fit in Porod space: q^4 * I(q) = Kp + B_fluct * q^4 (unbiased weighted OLS in I-space)
    X = np.column_stack([qp ** (-4), np.ones_like(qp)])
    w = 1.0 / np.maximum(sp ** 2, 1e-24)
    cov = np.linalg.pinv(X.T @ (w[:, None] * X))
    kp, b_fluct = [float(v) for v in cov @ (X.T @ (w * Ip))]
    kp_err, b_err = [float(np.sqrt(max(cov[k, k], 0.0))) for k in (0, 1)]
    pred = kp * (qp ** (-4)) + b_fluct
    ss_res = float(np.sum((Ip - pred) ** 2))
    ss_tot = float(np.sum((Ip - np.mean(Ip)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)

    # Scattering invariant Q = integral_0^inf q^2 * (I(q) - B_fluct) dq
    I_corr = Iv - b_fluct
    q_inv_meas = float(np.trapezoid((qv ** 2) * I_corr, qv))
    # Analytical Porod tail integral from q_max to infinity: integral Kp * q^-2 dq = Kp / q_max
    q_tail = max(kp, 0.0) / max(float(qv.max()), 1e-9)
    q_inv = max(q_inv_meas + q_tail, 1e-18)

    i0_eff = float(i0) if i0 is not None else float(np.max(I_corr[: max(5, qv.size // 10)]))
    vp = float(2.0 * (np.pi ** 2) * max(i0_eff, 0.0) / q_inv)
    sv_ratio = float(np.pi * max(kp, 0.0) / q_inv)

    return PorodResult(
        kp_porod=kp,
        kp_porod_err=kp_err,
        b_fluct=b_fluct,
        b_fluct_err=b_err,
        q_invariant=q_inv,
        porod_volume=vp,
        specific_surface_ratio=sv_ratio,
        porod_q_range=(float(qp.min()), float(qp.max())),
        r2_porod_fit=r2,
    )


def dimensionless_kratky(
    q: np.ndarray,
    I: np.ndarray,
    rg: float,
    i0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return dimensionless Kratky coordinates (q*Rg, (q*Rg)^2 * I(q)/I(0))."""
    q_rg = np.asarray(q, dtype=np.float64) * float(rg)
    dk = (q_rg ** 2) * (np.asarray(I, dtype=np.float64) / max(float(i0), 1e-30))
    return q_rg, dk


def porod_debye_transform(q: np.ndarray, I: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Porod-Debye flexibility plot coordinates (q^4, q^4 * I(q))."""
    q_np = np.asarray(q, dtype=np.float64)
    return q_np ** 4, (q_np ** 4) * np.asarray(I, dtype=np.float64)
