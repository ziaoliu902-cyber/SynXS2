# -*- coding: utf-8 -*-
"""
Regularized Bayesian Indirect Fourier Transform (BIFT) for SAXS P(r) Extraction.

Follows Hansen (2000), J. Appl. Cryst. 33, 1415-1421:
Represent the pair-distance distribution function P(r) on a uniform radial grid r in [0, D_max]
with boundary conditions P(0) = P(D_max) = 0. The forward scattering operator is:

    I(q_i) = 4 * pi * integral_0^{D_max} P(r) * sinc(q_i * r / pi) dr  =  (A p)_i

Under a Gaussian smoothness prior with precision alpha * L (second-difference operator L = D2^T D2)
and data likelihood precision W = diag(1 / sigma_I^2), the exact MAP solution is:

    p_MAP = (A^T W A + alpha * L)^-1 A^T W I

and the exact Laplace log-evidence (marginal likelihood) is:

    log p(I | alpha, D_max) = -0.5 * chi^2 - 0.5 * alpha * p^T L p
                              + 0.5 * log|alpha * L_eff| - 0.5 * log|A^T W A + alpha * L|

We automatically maximize log-evidence over a grid of (D_max, alpha) to yield an objective,
bias-free P(r), error bands sigma_P(r), Rg^IFT, and I(0)^IFT!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class BIFTResult:
    """Result of Bayesian Indirect Fourier Transform P(r) inversion."""

    r: np.ndarray
    p_r: np.ndarray
    sigma_p_r: np.ndarray
    q: np.ndarray
    I_obs: np.ndarray
    I_fit: np.ndarray
    d_max: float
    alpha_opt: float
    log_evidence: float
    rg_ift: float
    rg_ift_err: float
    i0_ift: float
    i0_ift_err: float
    chi2_red: float
    n_points: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "d_max": self.d_max,
            "alpha_opt": self.alpha_opt,
            "log_evidence": self.log_evidence,
            "rg_ift": self.rg_ift,
            "rg_ift_err": self.rg_ift_err,
            "i0_ift": self.i0_ift,
            "i0_ift_err": self.i0_ift_err,
            "chi2_red": self.chi2_red,
            "n_points": self.n_points,
        }


def _build_bift_operators(q: np.ndarray, d_max: float, n_r: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build forward kernel A (Nq, n_int) and second-difference smoothness matrix L (n_int, n_int)."""
    r_full = np.linspace(0.0, float(d_max), int(n_r))
    dr = float(r_full[1] - r_full[0])
    # Interior points enforce P(0) = P(D_max) = 0 cleanly
    r_int = r_full[1:-1]
    # np.sinc(x) = sin(pi*x)/(pi*x) -> sin(q*r)/(q*r) = np.sinc(q*r / pi)
    A = 4.0 * np.pi * dr * np.sinc(np.outer(q, r_int) / np.pi)

    m = r_int.size
    D2 = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        D2[i, i] = -2.0
        if i > 0:
            D2[i, i - 1] = 1.0
        if i < m - 1:
            D2[i, i + 1] = 1.0
    # Smoothness matrix L = D2^T D2 (strictly positive definite under zero boundary conditions!)
    L = D2.T @ D2
    return r_full, r_int, A, dr, L


def _solve_single_bift(
    q: np.ndarray,
    I: np.ndarray,
    w: np.ndarray,
    d_max: float,
    alpha: float,
    n_r: int,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    r_full, r_int, A, dr, L = _build_bift_operators(q, d_max, n_r)
    AtWA = A.T @ (w[:, None] * A)
    AtWI = A.T @ (w * I)
    B = AtWA + alpha * L
    try:
        cov = np.linalg.inv(B)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(B)
    p_int = cov @ AtWI
    I_fit = A @ p_int
    chi2 = float(np.sum(w * (I - I_fit) ** 2))
    reg = float(p_int @ (L @ p_int))

    sign_L, logdet_L = np.linalg.slogdet(alpha * L)
    sign_B, logdet_B = np.linalg.slogdet(B)
    if sign_L <= 0 or sign_B <= 0:
        log_ev = -1e30
    else:
        log_ev = -0.5 * chi2 - 0.5 * alpha * reg + 0.5 * float(logdet_L) - 0.5 * float(logdet_B)

    return log_ev, r_full, p_int, cov, I_fit, chi2


def bayesian_indirect_fourier_transform(
    q: np.ndarray,
    I: np.ndarray,
    sigma_i: np.ndarray | None = None,
    d_max_candidates: list[float] | np.ndarray | None = None,
    n_r: int = 52,
    n_alpha: int = 18,
    alpha_range: tuple[float, float] = (1e-2, 1e8),
    rg_guess: float | None = None,
) -> BIFTResult:
    """
    Compute objective Bayesian P(r) maximizing exact marginal log-evidence over (D_max, alpha).
    """
    q_np = np.asarray(q, dtype=np.float64)
    I_np = np.asarray(I, dtype=np.float64)
    valid = np.isfinite(q_np) & np.isfinite(I_np) & (q_np > 0)
    qv, Iv = q_np[valid], I_np[valid]
    if qv.size < 15:
        raise ValueError("Need at least 15 valid points for BIFT.")

    if sigma_i is not None:
        sv = np.asarray(sigma_i, dtype=np.float64)[valid]
        pos = sv[np.isfinite(sv) & (sv > 0)]
        med = float(np.median(pos)) if pos.size else max(float(np.std(Iv)) * 0.02, 1e-6)
        sv = np.where(np.isfinite(sv) & (sv > 0), sv, med)
    else:
        sv = np.maximum(np.abs(Iv) * 0.02, 1e-6)
    w = 1.0 / np.maximum(sv ** 2, 1e-24)

    if d_max_candidates is None:
        if rg_guess is not None and rg_guess > 0:
            d_grid = np.linspace(2.4 * rg_guess, 4.4 * rg_guess, 7)
        else:
            d_nyq = np.pi / max(float(qv.min()), 1e-6)
            d_grid = np.linspace(max(15.0, 0.25 * d_nyq), min(250.0, 0.9 * d_nyq), 7)
    else:
        d_grid = np.asarray(d_max_candidates, dtype=np.float64)

    # Scale alpha relative to mean diagonal of AtWA for scale invariance
    alphas = np.logspace(np.log10(alpha_range[0]), np.log10(alpha_range[1]), int(n_alpha))

    best_ev = -np.inf
    best_pack = None
    for d_max in d_grid:
        if d_max <= 0:
            continue
        _, _, A0, _, L0 = _build_bift_operators(qv, float(d_max), int(n_r))
        ref_scale = max(float(np.trace(A0.T @ (w[:, None] * A0))) / max(L0.shape[0], 1), 1e-12)
        for a_rel in alphas:
            a_abs = float(a_rel) * ref_scale
            ev, r_full, p_int, cov, I_fit, chi2 = _solve_single_bift(qv, Iv, w, float(d_max), a_abs, int(n_r))
            if ev > best_ev:
                best_ev = ev
                best_pack = (float(d_max), a_abs, ev, r_full, p_int, cov, I_fit, chi2)

    if best_pack is None:
        raise RuntimeError("BIFT optimization failed to produce a valid solution.")

    d_opt, a_opt, ev_opt, r_full, p_int, cov, I_fit, chi2 = best_pack
    dr = float(r_full[1] - r_full[0])
    r_int = r_full[1:-1]

    p_full = np.zeros_like(r_full)
    p_full[1:-1] = p_int
    sig_full = np.zeros_like(r_full)
    sig_full[1:-1] = np.sqrt(np.maximum(np.diag(cov), 0.0))

    # Forward intensity I(0) = 4*pi * integral P(r) dr
    g_i0 = np.full_like(r_int, 4.0 * np.pi * dr)
    i0_ift = float(g_i0 @ p_int)
    i0_err = float(np.sqrt(max(float(g_i0 @ cov @ g_i0), 0.0)))

    # Radius of gyration Rg^2 = integral r^2 P(r) dr / (2 * integral P(r) dr)
    m0 = float(dr * np.sum(p_int))
    m2 = float(dr * np.sum((r_int ** 2) * p_int))
    if m0 > 1e-18 and m2 > 0:
        rg2 = m2 / (2.0 * m0)
        rg_ift = float(np.sqrt(rg2))
        grad_rg = (dr * (r_int ** 2) * m0 - dr * m2) / (2.0 * (m0 ** 2) * 2.0 * max(rg_ift, 1e-9))
        rg_err = float(np.sqrt(max(float(grad_rg @ cov @ grad_rg), 0.0)))
    else:
        rg_ift, rg_err = 0.0, 0.0

    dof = max(qv.size - 2, 1)
    return BIFTResult(
        r=r_full,
        p_r=p_full,
        sigma_p_r=sig_full,
        q=qv,
        I_obs=Iv,
        I_fit=I_fit,
        d_max=d_opt,
        alpha_opt=a_opt,
        log_evidence=ev_opt,
        rg_ift=rg_ift,
        rg_ift_err=rg_err,
        i0_ift=i0_ift,
        i0_ift_err=i0_err,
        chi2_red=float(chi2 / dof),
        n_points=int(qv.size),
    )
