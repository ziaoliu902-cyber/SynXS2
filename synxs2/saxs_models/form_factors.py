# -*- coding: utf-8 -*-
"""
Analytical & Resolution-Smeared SAXS Form Factors, Structure Factors & Unified Fitter.

Models included (all support optional Engine 2 resolution matrix R(q, q') smearing):
  - `sphere_form_factor`            : homogeneous monodisperse/polydisperse sphere
  - `core_shell_sphere_form_factor` : concentric core-shell nanoparticle
  - `cylinder_form_factor`          : randomly oriented cylinder (Gauss-Legendre quadrature)
  - `guinier_porod_model`           : Hammouda (2010) empirical Guinier-Porod model
  - `unified_beaucage_model`        : Beaucage (1995) single-level unified scattering function
  - `lamellar_bilayer_3slab_model`  : 3-slab headgroup-tail-headgroup lipid bilayer EDP + Caille S(q)
                                      (directly tailored to POPC / phospholipid membrane SAXS!)
  - `hard_sphere_percus_yevick_sq`  : Percus-Yevick hard-sphere structure factor S(q)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.optimize import least_squares
from scipy.special import j1


def _sphere_amp(q: np.ndarray, r: np.ndarray | float) -> np.ndarray:
    """Normalized sphere amplitude F(qR) = 3 [sin(qR) - qR cos(qR)] / (qR)^3."""
    x = np.asarray(q, dtype=np.float64) * r
    out = np.ones_like(x)
    m = np.abs(x) > 1e-4
    xm = x[m]
    out[m] = 3.0 * (np.sin(xm) - xm * np.cos(xm)) / (xm ** 3)
    return out


def sphere_form_factor(
    q: np.ndarray,
    scale: float = 1.0,
    radius: float = 30.0,
    sld_diff: float = 1.0,
    bg: float = 0.0,
    pd_sigma: float = 0.0,
    n_pd: int = 15,
) -> np.ndarray:
    """Sphere scattering intensity with optional Gaussian polydispersity `pd_sigma` (relative std)."""
    q_np = np.asarray(q, dtype=np.float64)
    if pd_sigma <= 1e-4 or n_pd <= 1:
        vol = (4.0 / 3.0) * np.pi * (radius ** 3)
        f = _sphere_amp(q_np, radius)
        return scale * (vol * sld_diff * f) ** 2 * 1e-6 + bg

    r_min = max(radius * (1.0 - 3.0 * pd_sigma), 0.1 * radius)
    r_max = radius * (1.0 + 3.0 * pd_sigma)
    r_grid = np.linspace(r_min, r_max, int(n_pd))
    wts = np.exp(-0.5 * ((r_grid - radius) / (radius * pd_sigma)) ** 2)
    wts /= np.sum(wts)

    acc = np.zeros_like(q_np)
    for r_i, w_i in zip(r_grid, wts):
        vol = (4.0 / 3.0) * np.pi * (r_i ** 3)
        acc += w_i * (vol * sld_diff * _sphere_amp(q_np, r_i)) ** 2
    return scale * acc * 1e-6 + bg


def core_shell_sphere_form_factor(
    q: np.ndarray,
    scale: float = 1.0,
    r_core: float = 20.0,
    thickness: float = 8.0,
    sld_core: float = 0.5,
    sld_shell: float = 1.5,
    sld_solv: float = 1.0,
    bg: float = 0.0,
) -> np.ndarray:
    """Concentric core-shell sphere form factor."""
    q_np = np.asarray(q, dtype=np.float64)
    r_tot = r_core + thickness
    v_c = (4.0 / 3.0) * np.pi * (r_core ** 3)
    v_t = (4.0 / 3.0) * np.pi * (r_tot ** 3)
    amp = (
        v_c * (sld_core - sld_shell) * _sphere_amp(q_np, r_core)
        + v_t * (sld_shell - sld_solv) * _sphere_amp(q_np, r_tot)
    )
    return scale * (amp ** 2) * 1e-6 + bg


def cylinder_form_factor(
    q: np.ndarray,
    scale: float = 1.0,
    radius: float = 15.0,
    length: float = 120.0,
    bg: float = 0.0,
    n_alpha: int = 24,
) -> np.ndarray:
    """Orientationally averaged solid cylinder form factor using Gauss-Legendre quadrature."""
    q_np = np.asarray(q, dtype=np.float64)
    nodes, weights = np.polynomial.legendre.leggauss(int(n_alpha))
    # Map [-1, 1] -> [0, pi/2]
    alpha = 0.25 * np.pi * (nodes + 1.0)
    w_a = 0.25 * np.pi * weights
    sin_a = np.sin(alpha)[:, None]
    cos_a = np.cos(alpha)[:, None]

    qr = q_np[None, :] * radius * sin_a
    ql = 0.5 * q_np[None, :] * length * cos_a
    f_rad = np.ones_like(qr)
    mr = np.abs(qr) > 1e-6
    f_rad[mr] = 2.0 * j1(qr[mr]) / qr[mr]
    f_ax = np.sinc(ql / np.pi)
    f2 = (f_rad * f_ax) ** 2
    p_q = np.sum((w_a[:, None] * sin_a) * f2, axis=0)
    return scale * p_q + bg


def guinier_porod_model(
    q: np.ndarray,
    scale: float = 1.0,
    rg: float = 25.0,
    porod_exp: float = 4.0,
    dim: float = 0.0,
    bg: float = 0.0,
) -> np.ndarray:
    """Hammouda (2010) empirical Guinier-Porod model."""
    q_np = np.maximum(np.asarray(q, dtype=np.float64), 1e-12)
    s = float(dim)
    d = float(porod_exp)
    if d <= s:
        d = s + 0.1
    q1 = (1.0 / max(rg, 1e-6)) * np.sqrt(max(3.0 * (d - s) / 2.0, 1e-6))
    low = q_np <= q1
    out = np.empty_like(q_np)
    out[low] = (scale / (q_np[low] ** s)) * np.exp(-((q_np[low] * rg) ** 2) / max(3.0 - s, 1e-3))
    D_fac = scale * np.exp(-(d - s) / 2.0) * (max(3.0 * (d - s) / 2.0, 1e-6) ** ((d - s) / 2.0)) / (max(rg, 1e-6) ** (d - s))
    out[~low] = D_fac / (q_np[~low] ** d)
    return out + bg


def unified_beaucage_model(
    q: np.ndarray,
    G: float = 10.0,
    rg: float = 25.0,
    B: float = 1e-3,
    P: float = 4.0,
    bg: float = 0.0,
) -> np.ndarray:
    """Single-level Beaucage (1995) unified Guinier + power-law model."""
    from scipy.special import erf
    q_np = np.maximum(np.asarray(q, dtype=np.float64), 1e-12)
    q_rg = q_np * rg
    guinier = G * np.exp(-(q_rg ** 2) / 3.0)
    q_star = q_np / np.maximum(erf(q_rg / np.sqrt(6.0)) ** 3, 1e-12)
    porod = B * (q_star ** (-P))
    return guinier + porod + bg


def hard_sphere_percus_yevick_sq(
    q: np.ndarray,
    radius_hs: float = 30.0,
    vol_frac: float = 0.15,
) -> np.ndarray:
    """Percus-Yevick hard-sphere structure factor S(q)."""
    phi = float(np.clip(vol_frac, 0.0, 0.55))
    if phi < 1e-6:
        return np.ones_like(q, dtype=np.float64)
    A = 2.0 * np.maximum(np.asarray(q, dtype=np.float64), 1e-8) * float(radius_hs)
    alpha = ((1.0 + 2.0 * phi) ** 2) / ((1.0 - phi) ** 4)
    beta = -6.0 * phi * ((1.0 + 0.5 * phi) ** 2) / ((1.0 - phi) ** 4)
    gamma = 0.5 * phi * alpha

    G = (
        alpha * (np.sin(A) - A * np.cos(A)) / (A ** 2)
        + beta * (2.0 * A * np.sin(A) + (2.0 - A ** 2) * np.cos(A) - 2.0) / (A ** 3)
        + gamma * (-A ** 4 * np.cos(A) + 4.0 * ((3.0 * A ** 2 - 6.0) * np.cos(A) + (A ** 3 - 6.0 * A) * np.sin(A) + 6.0)) / (A ** 5)
    )
    sq = 1.0 / np.maximum(1.0 + 24.0 * phi * G / A, 1e-6)
    return sq


def lamellar_bilayer_3slab_model(
    q: np.ndarray,
    scale: float = 1.0,
    d_head: float = 8.0,
    d_tail: float = 14.0,
    rho_ratio: float = -0.6,
    d_spacing: float = 64.0,
    n_layers: int = 4,
    caille_eta: float = 0.08,
    bg: float = 0.0,
) -> np.ndarray:
    """
    3-slab symmetric phospholipid bilayer form factor (headgroup - hydrophobic core - headgroup)
    multiplied by a paracrystalline / Caille-like lamellar structure factor S_lam(q):

        F(q) = [sin(q * (d_tail + d_head)) - (1 - rho_ratio) * sin(q * d_tail)] / q
        I(q) = scale * (F(q)^2 / q^2) * S_lam(q) + bg

    where d_tail is the half-thickness of the hydrophobic core, d_head is the headgroup slab
    thickness, and rho_ratio = (rho_tail - rho_water) / (rho_head - rho_water) < 0 typically.
    """
    q_np = np.maximum(np.asarray(q, dtype=np.float64), 1e-6)
    z_tot = d_tail + d_head
    # Exact Fourier transform of symmetric 3-slab excess electron-density profile
    F_q = (np.sin(q_np * z_tot) - (1.0 - rho_ratio) * np.sin(q_np * d_tail)) / q_np
    P_q = (F_q ** 2) / (q_np ** 2)

    # Caille-damped finite lamellar stack structure factor (modified Nallet formula)
    N = max(int(round(n_layers)), 1)
    if N <= 1:
        S_q = np.ones_like(q_np)
    else:
        S_q = np.ones_like(q_np)
        qd = q_np * float(d_spacing)
        q2d2 = qd ** 2
        for k in range(1, N):
            # Debye-Waller / Caille damping increases with order k
            damping = np.exp(-0.5 * (caille_eta * k) * q2d2 / ((2.0 * np.pi) ** 2))
            S_q += 2.0 * (1.0 - k / N) * np.cos(k * qd) * damping
        S_q = np.maximum(S_q / N, 0.05)

    # Normalize lightly so scale is O(1) for typical intensities
    return scale * P_q * S_q + bg


MODEL_REGISTRY: dict[str, tuple[Callable[..., np.ndarray], list[str]]] = {
    "sphere": (sphere_form_factor, ["scale", "radius", "sld_diff", "bg", "pd_sigma"]),
    "core_shell": (core_shell_sphere_form_factor, ["scale", "r_core", "thickness", "sld_core", "sld_shell", "sld_solv", "bg"]),
    "cylinder": (cylinder_form_factor, ["scale", "radius", "length", "bg"]),
    "guinier_porod": (guinier_porod_model, ["scale", "rg", "porod_exp", "dim", "bg"]),
    "beaucage": (unified_beaucage_model, ["G", "rg", "B", "P", "bg"]),
    "lamellar_bilayer_3slab": (lamellar_bilayer_3slab_model, ["scale", "d_head", "d_tail", "rho_ratio", "d_spacing", "n_layers", "caille_eta", "bg"]),
}


@dataclass
class SAXSModelFitResult:
    """Result returned by `SAXSModelFitter.fit`."""

    model_name: str
    params: dict[str, float]
    param_errors: dict[str, float]
    q: np.ndarray
    I_obs: np.ndarray
    I_fit: np.ndarray
    residuals: np.ndarray
    chi2_red: float
    r2: float
    resolution_smeared: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "params": self.params,
            "param_errors": self.param_errors,
            "chi2_red": self.chi2_red,
            "r2": self.r2,
            "resolution_smeared": self.resolution_smeared,
        }


class SAXSModelFitter:
    """Unified nonlinear least-squares fitter with optional Engine 2 resolution smearing."""

    def __init__(self, model_name: str, resolution_matrix_R: np.ndarray | None = None) -> None:
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model '{model_name}'. Available: {sorted(MODEL_REGISTRY.keys())}")
        self.model_name = model_name
        self.model_fn, self.param_names = MODEL_REGISTRY[model_name]
        self.R = np.asarray(resolution_matrix_R, dtype=np.float64) if resolution_matrix_R is not None else None

    def fit(
        self,
        q: np.ndarray,
        I: np.ndarray,
        sigma_i: np.ndarray | None = None,
        initial: dict[str, float] | None = None,
        bounds: dict[str, tuple[float, float]] | None = None,
        fixed: dict[str, float] | None = None,
    ) -> SAXSModelFitResult:
        q_np = np.asarray(q, dtype=np.float64)
        I_np = np.asarray(I, dtype=np.float64)
        valid = np.isfinite(q_np) & np.isfinite(I_np)
        if self.R is not None and self.R.shape == (q_np.size, q_np.size):
            use_R = True
            qv, Iv = q_np, np.where(valid, I_np, 0.0)
            if sigma_i is not None:
                sv = np.asarray(sigma_i, dtype=np.float64)
                pos = sv[np.isfinite(sv) & (sv > 0)]
                med = float(np.median(pos)) if pos.size else max(float(np.std(Iv[valid])) * 0.02, 1e-6)
                sv = np.where(valid & np.isfinite(sv) & (sv > 0), sv, med * 1e6)
            else:
                sv = np.where(valid, max(float(np.std(Iv[valid])) * 0.02, 1e-6), 1e6)
        else:
            use_R = False
            qv, Iv = q_np[valid], I_np[valid]
            if sigma_i is not None:
                sv = np.asarray(sigma_i, dtype=np.float64)[valid]
                pos = sv[np.isfinite(sv) & (sv > 0)]
                med = float(np.median(pos)) if pos.size else max(float(np.std(Iv)) * 0.02, 1e-6)
                sv = np.where(np.isfinite(sv) & (sv > 0), sv, med)
            else:
                sv = np.full_like(Iv, max(float(np.std(Iv)) * 0.02, 1e-6))

        init_map = dict(initial or {})
        fix_map = dict(fixed or {})
        bnd_map = dict(bounds or {})

        free_names = [nm for nm in self.param_names if nm not in fix_map]
        x0 = [float(init_map.get(nm, 1.0)) for nm in free_names]
        lb = [float(bnd_map[nm][0]) if nm in bnd_map else -np.inf for nm in free_names]
        ub = [float(bnd_map[nm][1]) if nm in bnd_map else np.inf for nm in free_names]

        def _eval(x_vec: np.ndarray) -> np.ndarray:
            kw = dict(fix_map)
            for nm, val in zip(free_names, x_vec):
                kw[nm] = float(val)
            pred = self.model_fn(qv, **kw)
            if use_R and self.R is not None:
                pred = self.R @ pred
            return pred

        def _resid(x_vec: np.ndarray) -> np.ndarray:
            return (_eval(x_vec) - Iv) / sv

        sol = least_squares(_resid, x0=x0, bounds=(lb, ub), max_nfev=6000)
        I_fit = _eval(sol.x)

        dof = max(int(np.count_nonzero(valid)) - len(free_names), 1)
        chi2 = float(np.sum(((I_fit[valid] if use_R else I_fit) - (I_np[valid])) ** 2 / np.maximum((sv[valid] if use_R else sv) ** 2, 1e-24)))
        chi2_red = chi2 / dof

        try:
            J = sol.jac
            s2 = float(np.sum(sol.fun ** 2)) / dof
            cov = np.linalg.pinv(J.T @ J) * s2
            errs = {nm: float(np.sqrt(max(cov[i, i], 0.0))) for i, nm in enumerate(free_names)}
        except Exception:
            errs = {nm: 0.0 for nm in free_names}

        params_out = dict(fix_map)
        param_errs_out = {nm: 0.0 for nm in fix_map}
        for nm, val in zip(free_names, sol.x):
            params_out[nm] = float(val)
            param_errs_out[nm] = errs[nm]

        obs_cmp = I_np[valid]
        fit_cmp = I_fit[valid] if use_R else I_fit
        ss_res = float(np.sum((obs_cmp - fit_cmp) ** 2))
        ss_tot = float(np.sum((obs_cmp - np.mean(obs_cmp)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-30)

        return SAXSModelFitResult(
            model_name=self.model_name,
            params=params_out,
            param_errors=param_errs_out,
            q=q_np,
            I_obs=I_np,
            I_fit=I_fit if use_R else np.interp(q_np, qv, I_fit),
            residuals=(I_np - (I_fit if use_R else np.interp(q_np, qv, I_fit))),
            chi2_red=chi2_red,
            r2=r2,
            resolution_smeared=use_R,
        )
