# -*- coding: utf-8 -*-
"""
Textbook Iterative MCR-ALS (Multivariate Curve Resolution - Alternating Least Squares)
baseline implemented in pure NumPy/SciPy with non-negativity, closure, and optional
unimodality constraints.

Used for rigorous head-to-head benchmarking of SynXS 2.1 `WarpedDifferentiableMCR`
against BOTH `sklearn.decomposition.NMF` AND authentic iterative `MCR-ALS`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import nnls


def _enforce_unimodality(vec: np.ndarray) -> np.ndarray:
    """Project a 1D non-negative concentration profile onto a single-peak unimodal curve."""
    v = np.maximum(vec.copy(), 0.0)
    idx_max = int(np.argmax(v))
    for i in range(idx_max - 1, -1, -1):
        if v[i] > v[i + 1]:
            v[i] = v[i + 1]
    for i in range(idx_max + 1, v.size):
        if v[i] > v[i - 1]:
            v[i] = v[i - 1]
    return v


def _simplisma_init(Y: np.ndarray, k: int, noise_frac: float = 0.05) -> np.ndarray:
    """Pure-variable (SIMPLISMA) initial spectral estimate for MCR-ALS."""
    X = np.maximum(Y, 0.0)
    mu = np.mean(X, axis=0)
    sig = np.std(X, axis=0)
    offset = float(np.max(mu)) * noise_frac + 1e-12
    purity = sig / (mu + offset)

    selected: list[int] = []
    S0 = np.zeros((k, X.shape[1]), dtype=np.float64)
    # Gram-Schmidt orthogonalized purity selection
    work = X.copy()
    for j in range(k):
        if j == 0:
            idx = int(np.argmax(purity))
        else:
            # Penalize columns strongly correlated with already picked pure variables
            proj = np.zeros(X.shape[1], dtype=np.float64)
            basis = X[:, selected]
            for c_idx in range(X.shape[1]):
                col = X[:, c_idx]
                coef, *_ = np.linalg.lstsq(basis, col, rcond=None)
                res = col - basis @ coef
                proj[c_idx] = float(np.linalg.norm(res) / max(float(np.linalg.norm(col)), 1e-12))
            idx = int(np.argmax(purity * proj))
        selected.append(idx)
        # Pick the frame maximizing this pure variable
        t_best = int(np.argmax(work[:, idx]))
        S0[j] = np.maximum(X[t_best], 1e-9)
        S0[j] /= max(float(np.mean(S0[j])), 1e-12)
    return S0


@dataclass
class MCRALSResult:
    """Output of iterative MCR-ALS decomposition."""

    components_S: np.ndarray       # (K, Nq)
    concentrations_C: np.ndarray   # (T, K)
    I_recon: np.ndarray            # (T, Nq)
    r2: float
    rmse: float
    lof_pct: float                 # Lack of Fit (%)
    n_iters: int
    converged: bool
    loss_history: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "r2": self.r2,
            "rmse": self.rmse,
            "lof_pct": self.lof_pct,
            "n_iters": self.n_iters,
            "converged": self.converged,
        }


def run_mcr_als(
    I_series: np.ndarray,
    n_components: int = 2,
    closure: bool = True,
    unimodal: bool = False,
    max_iter: int = 120,
    tol: float = 1e-6,
    init_S: np.ndarray | None = None,
) -> MCRALSResult:
    """
    Solve D ≈ C @ S^T subject to C >= 0, S >= 0, optional closure sum_k C_tk = 1,
    and optional unimodality on C[:, k] via alternating NNLS updates.
    """
    D = np.asarray(I_series, dtype=np.float64)
    if D.ndim != 2:
        raise ValueError(f"Expected 2D matrix (T, Nq), got {D.shape}.")
    T, Nq = D.shape
    K = int(n_components)
    D_pos = np.maximum(D, 0.0)
    d_norm = max(float(np.linalg.norm(D)), 1e-12)

    S = _simplisma_init(D_pos, K) if init_S is None else np.maximum(np.asarray(init_S, dtype=np.float64).copy(), 1e-9)
    # Normalize spectra rows to unit mean
    s_mean = np.maximum(np.mean(S, axis=1, keepdims=True), 1e-12)
    S = S / s_mean

    C = np.zeros((T, K), dtype=np.float64)
    loss_hist: list[float] = []
    converged = False
    n_done = 0

    for it in range(1, int(max_iter) + 1):
        # 1. Solve for C >= 0 given S (row-wise NNLS: D[t] ≈ S.T @ C[t])
        A_c = S.T  # (Nq, K)
        for t in range(T):
            C[t], _ = nnls(A_c, D_pos[t])
        if unimodal:
            for k in range(K):
                C[:, k] = _enforce_unimodality(C[:, k])
        if closure:
            row_sum = np.maximum(np.sum(C, axis=1, keepdims=True), 1e-12)
            # Track average amplitude in S if closure enforced directly
            C = C / row_sum

        # 2. Solve for S >= 0 given C (col-wise NNLS: D[:, j] ≈ C @ S[:, j])
        for j in range(Nq):
            S[:, j], _ = nnls(C, D_pos[:, j])
        if not closure:
            # Keep unit-mean gauge on S
            sm = np.maximum(np.mean(S, axis=1, keepdims=True), 1e-12)
            S = S / sm
            C = C * sm.T

        recon = C @ S
        resid_norm = float(np.linalg.norm(D - recon))
        lof = 100.0 * resid_norm / d_norm
        loss_hist.append(lof)
        n_done = it
        if it >= 3 and abs(loss_hist[-2] - loss_hist[-1]) < tol * max(loss_hist[-2], 1.0):
            converged = True
            break

    recon = C @ S
    ss_res = float(np.sum((D - recon) ** 2))
    ss_tot = float(np.sum((D - np.mean(D)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    rmse = float(np.sqrt(np.mean((D - recon) ** 2)))
    lof_pct = float(100.0 * np.sqrt(ss_res) / d_norm)

    return MCRALSResult(
        components_S=S,
        concentrations_C=C,
        I_recon=recon,
        r2=r2,
        rmse=rmse,
        lof_pct=lof_pct,
        n_iters=n_done,
        converged=converged,
        loss_history=loss_hist,
    )
