# -*- coding: utf-8 -*-
"""
GPU Identifiability & Failure-Boundary Phase-Diagram Engine.

Systematically sweeps (strain_amplitude x SNR) grids and multi-phase (K=2, 3) benchmarks,
comparing:
  - SynXS 2.1 `WarpedDifferentiableMCR`
  - Authentic iterative `MCR-ALS`
  - Rigid `sklearn.decomposition.NMF`

Establishes the exact empirical operating envelope & failure boundary of strain-decoupled
phase unmixing (analogous to the geometric identifiability study in pyFAI-ZeroShot).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .mcr_als_baseline import run_mcr_als
from .warped_mcr import WarpedDifferentiableMCR, compare_standard_nmf_mcr


def _align_components(C_est: np.ndarray, C_true: np.ndarray) -> tuple[np.ndarray, float]:
    """Permute estimated components to best match ground-truth C_true and return (aligned_C, mae)."""
    from itertools import permutations
    K = C_true.shape[1]
    best_mae = np.inf
    best_C = C_est
    for perm in permutations(range(K)):
        cand = C_est[:, list(perm)]
        mae = float(np.mean(np.abs(cand - C_true)))
        if mae < best_mae:
            best_mae = mae
            best_C = cand
    return best_C, best_mae


def generate_shifted_benchmark_series(
    n_components: int = 2,
    strain_max: float = 0.03,
    noise_sigma: float = 0.015,
    n_frames: int = 20,
    n_q: int = 240,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a controlled K-phase (K=2 or K=3) evolving scattering series with progressive
    isotropic lattice expansion `q -> q / (1 + eps(t))`.
    """
    rng = np.random.default_rng(seed)
    q = np.linspace(1.0, 3.0, int(n_q))
    t = np.linspace(0.0, 40.0, int(n_frames))
    eps = strain_max * (t / max(t[-1], 1e-9))

    if n_components == 2:
        c1 = 0.85 * (1.0 - np.exp(-0.06 * t))
        c0 = 1.0 - c1
        C_true = np.column_stack([c0, c1])
        S_fns = [
            lambda qv: 1.2 * np.exp(-0.5 * ((qv - 1.70) / 0.32) ** 2) + 0.05,
            lambda qv: 2.6 * np.exp(-0.5 * ((qv - 1.50) / 0.04) ** 2) + 2.0 * np.exp(-0.5 * ((qv - 2.15) / 0.045) ** 2) + 0.05,
        ]
        eps_mat = np.column_stack([np.zeros(n_frames), eps])
    elif n_components == 3:
        # Sequential A -> B (intermediate) -> C reaction with independent strain on B & C
        k1, k2 = 0.09, 0.055
        c_a = np.exp(-k1 * t)
        c_b = (k1 / (k1 - k2)) * (np.exp(-k2 * t) - np.exp(-k1 * t))
        c_c = np.maximum(1.0 - c_a - c_b, 0.0)
        C_true = np.column_stack([c_a, c_b, c_c])
        S_fns = [
            lambda qv: 1.2 * np.exp(-0.5 * ((qv - 1.65) / 0.32) ** 2) + 0.05,
            lambda qv: 2.2 * np.exp(-0.5 * ((qv - 1.42) / 0.045) ** 2) + 1.8 * np.exp(-0.5 * ((qv - 2.00) / 0.045) ** 2) + 0.05,
            lambda qv: 2.6 * np.exp(-0.5 * ((qv - 1.82) / 0.04) ** 2) + 2.1 * np.exp(-0.5 * ((qv - 2.48) / 0.045) ** 2) + 0.05,
        ]
        eps_mat = np.column_stack([np.zeros(n_frames), 0.7 * eps, eps])
    else:
        raise ValueError("generate_shifted_benchmark_series supports n_components=2 or 3.")

    Y_clean = np.zeros((n_frames, n_q), dtype=np.float64)
    for i in range(n_frames):
        for k in range(n_components):
            Y_clean[i] += C_true[i, k] * S_fns[k](q * (1.0 + eps_mat[i, k]))
    Y = Y_clean + rng.normal(0.0, noise_sigma, size=Y_clean.shape)
    sig = np.full_like(Y, max(noise_sigma, 1e-4))
    return q, t, Y, sig, C_true, eps_mat


@dataclass
class PhaseDiagramResult:
    """Grid sweep comparing Warped MCR vs iterative MCR-ALS vs rigid NMF."""

    strains_pct: list[float]
    noise_sigmas: list[float]
    warped_r2: np.ndarray
    als_r2: np.ndarray
    nmf_r2: np.ndarray
    warped_c_mae: np.ndarray
    als_c_mae: np.ndarray
    nmf_c_mae: np.ndarray
    warped_strain_mae_pct: np.ndarray
    device: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "strains_pct": self.strains_pct,
            "noise_sigmas": self.noise_sigmas,
            "warped_r2": self.warped_r2.tolist(),
            "als_r2": self.als_r2.tolist(),
            "nmf_r2": self.nmf_r2.tolist(),
            "warped_c_mae": self.warped_c_mae.tolist(),
            "als_c_mae": self.als_c_mae.tolist(),
            "nmf_c_mae": self.nmf_c_mae.tolist(),
            "warped_strain_mae_pct": self.warped_strain_mae_pct.tolist(),
            "device": self.device,
        }


def run_identifiability_phase_diagram(
    strains_pct: list[float] = (0.0, 1.0, 2.0, 3.5, 5.0),
    noise_sigmas: list[float] = (0.005, 0.015, 0.035),
    n_frames: int = 18,
    n_q: int = 200,
    n_adam: int = 220,
    n_lbfgs: int = 50,
    device: str = "auto",
) -> PhaseDiagramResult:
    """Run a 2D (strain x noise) identifiability grid comparing all 3 unmixing methods."""
    ns = len(strains_pct)
    nn = len(noise_sigmas)
    w_r2 = np.zeros((ns, nn))
    a_r2 = np.zeros((ns, nn))
    n_r2 = np.zeros((ns, nn))
    w_cmae = np.zeros((ns, nn))
    a_cmae = np.zeros((ns, nn))
    n_cmae = np.zeros((ns, nn))
    w_smae = np.zeros((ns, nn))
    used_dev = device

    for i, sp in enumerate(strains_pct):
        eps_max = float(sp) / 100.0
        for j, sig_n in enumerate(noise_sigmas):
            q, t, Y, sig, C_true, eps_mat = generate_shifted_benchmark_series(
                n_components=2,
                strain_max=eps_max,
                noise_sigma=float(sig_n),
                n_frames=n_frames,
                n_q=n_q,
                seed=42 + i * 10 + j,
            )
            nmf = compare_standard_nmf_mcr(Y, n_components=2)
            als = run_mcr_als(Y, n_components=2, closure=True, max_iter=100)
            eng = WarpedDifferentiableMCR(
                n_components=2,
                max_strain=max(0.06, eps_max * 1.6),
                n_warmup_rigid=30,
                n_adam=n_adam,
                n_lbfgs=n_lbfgs,
                device=device,
            )
            res = eng.fit(q, Y, sig, t_coords=t)
            used_dev = res.device

            _, n_mae = _align_components(nmf["concentrations_C"], C_true)
            _, a_mae = _align_components(als.concentrations_C, C_true)
            C_w_al, w_mae = _align_components(res.concentrations_C, C_true)

            # Match crystalline component index
            idx_c = int(np.argmax([np.corrcoef(res.concentrations_C[:, k], C_true[:, 1])[0, 1] for k in range(2)]))
            pop = C_true[:, 1] >= 0.20
            if np.any(pop):
                ref_i = int(np.where(pop)[0][0])
                e_al = res.strain_eps[:, idx_c] - res.strain_eps[ref_i, idx_c] + eps_mat[ref_i, 1]
                s_mae = float(np.mean(np.abs(e_al[pop] - eps_mat[pop, 1]))) * 100.0
            else:
                s_mae = 0.0

            w_r2[i, j], a_r2[i, j], n_r2[i, j] = res.r2, als.r2, nmf["r2"]
            w_cmae[i, j], a_cmae[i, j], n_cmae[i, j] = w_mae, a_mae, n_mae
            w_smae[i, j] = s_mae
            _ = C_w_al

    return PhaseDiagramResult(
        strains_pct=[float(x) for x in strains_pct],
        noise_sigmas=[float(x) for x in noise_sigmas],
        warped_r2=w_r2,
        als_r2=a_r2,
        nmf_r2=n_r2,
        warped_c_mae=w_cmae,
        als_c_mae=a_cmae,
        nmf_c_mae=n_cmae,
        warped_strain_mae_pct=w_smae,
        device=used_dev,
    )
