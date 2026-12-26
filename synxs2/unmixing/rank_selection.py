# -*- coding: utf-8 -*-
"""
Automated Chemical-Rank (Component Count K) Selection for SAXS/WAXS Series.

Implements three complementary diagnostics:
  1. SVD Scree & Cumulative Explained Variance
  2. Malinowski's Empirical Indicator Function (IND):
         RE(k)  = sqrt( sum_{j=k+1}^{r} s_j^2 / (c * (r - k)) )
         IND(k) = RE(k) / (r - k)^2
     which achieves a sharp minimum at the true number of stationary components!
  3. Warped Differentiable MCR BIC scan across K = 1..K_max:
     correctly detects LOWER effective rank than rigid SVD when peak shifts inflate
     the apparent rigid singular-value count (the classic "ghost rank" phenomenon!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .warped_mcr import WarpedDifferentiableMCR


@dataclass
class RankSelectionResult:
    """Result of SVD/Malinowski and optional Warped-MCR BIC rank selection."""

    singular_values: np.ndarray
    explained_var_ratio: np.ndarray
    malinowski_ind: np.ndarray
    svd_suggested_k: int
    warped_k_values: list[int]
    warped_r2: list[float]
    warped_bic: list[float]
    warped_suggested_k: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "singular_values": [float(x) for x in self.singular_values[:10]],
            "explained_var_ratio": [float(x) for x in self.explained_var_ratio[:10]],
            "malinowski_ind": [float(x) for x in self.malinowski_ind[:10]],
            "svd_suggested_k": self.svd_suggested_k,
            "warped_k_values": self.warped_k_values,
            "warped_r2": self.warped_r2,
            "warped_bic": self.warped_bic,
            "warped_suggested_k": self.warped_suggested_k,
        }


def select_chemical_rank(
    q: np.ndarray,
    I_series: np.ndarray,
    sigma_series: np.ndarray | None = None,
    k_max: int = 5,
    run_warped_bic: bool = False,
    device: str = "auto",
) -> RankSelectionResult:
    """
    Estimate the intrinsic number of independent phases K in `(T, Nq)` series.
    """
    Y = np.asarray(I_series, dtype=np.float64)
    T, Nq = Y.shape
    r_max = min(T, Nq)
    k_lim = min(int(k_max), max(1, r_max - 1))

    # 1. SVD + Malinowski IND
    _, s, _ = np.linalg.svd(np.nan_to_num(Y, nan=0.0), full_matrices=False)
    s2 = s ** 2
    tot = max(float(np.sum(s2)), 1e-30)
    evr = s2 / tot

    ind = np.full(k_lim, np.inf, dtype=np.float64)
    r_eff = min(T, Nq)
    c_eff = max(T, Nq)
    for k in range(1, k_lim + 1):
        denom = r_eff - k
        if denom <= 0:
            continue
        rem_ss = float(np.sum(s2[k:]))
        re_k = np.sqrt(rem_ss / max(c_eff * denom, 1e-12))
        ind[k - 1] = re_k / float(denom ** 2)

    svd_k = int(np.argmin(ind) + 1)

    # 2. Optional Warped-MCR BIC scan (penalizes adding unnecessary components)
    wk_vals: list[int] = []
    wr2_vals: list[float] = []
    wbic_vals: list[float] = []
    w_k_opt: int | None = None

    if run_warped_bic:
        n_obs = T * Nq
        for k in range(1, k_lim + 1):
            eng = WarpedDifferentiableMCR(
                n_components=k,
                n_warmup_rigid=25,
                n_adam=180,
                n_lbfgs=40,
                device=device,
            )
            res = eng.fit(q, Y, sigma_series)
            rss = float(np.sum((res.I_obs_logq - res.I_recon_logq) ** 2))
            # Effective parameter count: K * N_q/4 (smoothed spectra) + T*K (concentrations) + T*K (shifts)
            p_eff = k * max(10, res.I_obs_logq.shape[1] // 4) + 2 * T * k
            bic = float(n_obs * np.log(max(rss / n_obs, 1e-18)) + p_eff * np.log(max(n_obs, 2)))
            wk_vals.append(k)
            wr2_vals.append(float(res.r2))
            wbic_vals.append(bic)
        w_k_opt = wk_vals[int(np.argmin(wbic_vals))]

    return RankSelectionResult(
        singular_values=s,
        explained_var_ratio=evr,
        malinowski_ind=ind,
        svd_suggested_k=svd_k,
        warped_k_values=wk_vals,
        warped_r2=wr2_vals,
        warped_bic=wbic_vals,
        warped_suggested_k=w_k_opt,
    )
