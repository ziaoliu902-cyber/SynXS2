# -*- coding: utf-8 -*-
"""
Advanced SAXS Modeling: Ellipsoid, Mass-Fractal, Polydispersity, Composite Models,
Global Multi-Frame Simultaneous Fitting, and Affine-Invariant MCMC (`synxs2.saxs_models.advanced_fitting`).

Uses pure NumPy/SciPy (no external `emcee` dependency required) with exact
Goodman & Weare (2010) stretch-move ensemble sampling for posterior credible intervals
and correlation corner plots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.special import gamma as gamma_fn

from .form_factors import MODEL_REGISTRY, sphere_form_factor


def _sphere_amp(x: np.ndarray) -> np.ndarray:
    x_s = np.maximum(np.abs(x), 1e-10)
    return np.where(x_s < 1e-4, 1.0 - x_s ** 2 / 10.0, 3.0 * (np.sin(x_s) - x_s * np.cos(x_s)) / (x_s ** 3))


def ellipsoid_form_factor(
    q: np.ndarray,
    scale: float = 1.0,
    r_polar: float = 20.0,
    r_equatorial: float = 40.0,
    sld_diff: float = 1.0,
    bg: float = 0.0,
    n_quad: int = 24,
) -> np.ndarray:
    """
    Orientationally averaged ellipsoid of revolution form factor (Gauss-Legendre quadrature).
    Reduces identically to ``sphere_form_factor`` when ``r_polar == r_equatorial``.
    """
    q_np = np.maximum(np.asarray(q, dtype=np.float64), 1e-12)
    rp = max(float(r_polar), 1e-6)
    re = max(float(r_equatorial), 1e-6)
    vol = (4.0 / 3.0) * np.pi * rp * (re ** 2)
    mu, w = np.polynomial.legendre.leggauss(int(n_quad))
    # Map [-1, 1] -> [0, 1] exploiting even symmetry in cos(alpha)
    u = 0.5 * (mu + 1.0)
    wu = 0.5 * w
    r_eff = np.sqrt((rp * u) ** 2 + (re ** 2) * (1.0 - u ** 2))  # (n_quad,)
    amp = _sphere_amp(q_np[:, None] * r_eff[None, :])
    p_avg = (amp ** 2) @ wu
    return float(scale) * ((vol * float(sld_diff)) ** 2) * 1e-6 * p_avg + float(bg)


def fractal_aggregate_model(
    q: np.ndarray,
    scale: float = 1.0,
    radius: float = 15.0,
    fractal_dim: float = 2.3,
    corr_length: float = 120.0,
    bg: float = 0.0,
) -> np.ndarray:
    """
    Teixeira (1988) mass-fractal structure factor multiplied by spherical primary-particle form factor.
    """
    q_np = np.maximum(np.asarray(q, dtype=np.float64), 1e-12)
    R = max(float(radius), 1e-6)
    D = float(np.clip(fractal_dim, 1.05, 2.99))
    xi = max(float(corr_length), R)

    p_q = sphere_form_factor(q_np, scale=1.0, radius=R, sld_diff=1.0, bg=0.0)
    qr = q_np * xi
    pref = D * gamma_fn(D - 1.0) / ((q_np * R) ** D)
    term = np.sin((D - 1.0) * np.arctan(qr)) / np.maximum((1.0 + 1.0 / (qr ** 2)) ** ((D - 1.0) / 2.0), 1e-12)
    s_q = 1.0 + pref * term
    s_q = np.maximum(s_q, 0.0)
    return float(scale) * p_q * s_q + float(bg)


def polydisperse_model(
    q: np.ndarray,
    base_fn: Callable[..., np.ndarray],
    size_param: str = "radius",
    mean_val: float = 30.0,
    rel_sigma: float = 0.15,
    dist: str = "schulz",
    n_quad: int = 25,
    **kwargs: Any,
) -> np.ndarray:
    """
    Integrate any 1D SAXS model over a Schulz-Zimm or LogNormal size distribution.
    Reduces smoothly to the monodisperse call when ``rel_sigma <= 1e-4``.
    """
    q_np = np.asarray(q, dtype=np.float64)
    pdi = max(float(rel_sigma), 0.0)
    mu = max(float(mean_val), 1e-6)
    if pdi <= 1e-4:
        return np.asarray(base_fn(q_np, **{**kwargs, size_param: mu}), dtype=np.float64)

    n = max(int(n_quad), 7)
    r_min = max(mu * (1.0 - 4.0 * pdi), mu * 0.05)
    r_max = mu * (1.0 + 4.5 * pdi)
    r_grid = np.linspace(r_min, r_max, n)

    d_low = dist.lower()
    if d_low == "lognormal":
        sig_ln = np.sqrt(np.log(1.0 + pdi ** 2))
        mu_ln = np.log(mu) - 0.5 * (sig_ln ** 2)
        pdf = np.exp(-0.5 * ((np.log(r_grid) - mu_ln) / sig_ln) ** 2) / (r_grid * sig_ln * np.sqrt(2.0 * np.pi))
    elif d_low == "schulz":
        # Stable log-space Schulz-Zimm PDF with z = 1/pdi^2 - 1
        z = max(1.0 / (pdi ** 2) - 1.0, 0.05)
        log_pdf = (z + 1.0) * np.log((z + 1.0) / mu) + z * np.log(r_grid) - ((z + 1.0) * r_grid / mu) - np.log(max(gamma_fn(z + 1.0), 1e-300))
        log_pdf -= np.max(log_pdf)
        pdf = np.exp(log_pdf)
    else:
        raise ValueError(f"Unsupported distribution {dist!r}; choose 'schulz' or 'lognormal'.")

    weights = pdf * np.gradient(r_grid)
    weights /= max(float(np.sum(weights)), 1e-18)

    # Preserve additive background outside quadrature
    bg = float(kwargs.get("bg", 0.0))
    kw_nobg = {k: v for k, v in kwargs.items() if k != "bg"}
    if "bg" in base_fn.__code__.co_varnames:
        kw_nobg["bg"] = 0.0

    acc = np.zeros_like(q_np, dtype=np.float64)
    for r_val, wt in zip(r_grid, weights):
        if wt <= 1e-10:
            continue
        acc += wt * np.asarray(base_fn(q_np, **{**kw_nobg, size_param: float(r_val)}), dtype=np.float64)
    return acc + bg


class CompositeModel:
    """Composable sum or product of multiple named or callable SAXS models."""

    def __init__(
        self,
        components: Sequence[tuple[str, Callable[..., np.ndarray], list[str]]],
        mode: str = "sum",
    ) -> None:
        if mode not in ("sum", "product"):
            raise ValueError("mode must be 'sum' or 'product'.")
        if not components:
            raise ValueError("CompositeModel requires at least one component.")
        self.components = list(components)
        self.mode = mode

    @property
    def param_names(self) -> list[str]:
        names: list[str] = []
        for prefix, _, pnames in self.components:
            names.extend([f"{prefix}_{p}" for p in pnames])
        return names

    def __call__(self, q: np.ndarray, **params: float) -> np.ndarray:
        out = None
        for prefix, fn, pnames in self.components:
            sub = {p: params[f"{prefix}_{p}"] for p in pnames if f"{prefix}_{p}" in params}
            y = np.asarray(fn(q, **sub), dtype=np.float64)
            if out is None:
                out = y.copy()
            elif self.mode == "sum":
                out = out + y
            else:
                out = out * y
        return out if out is not None else np.zeros_like(q, dtype=np.float64)


@dataclass
class GlobalSAXSResult:
    """Result from simultaneous multi-frame global SAXS model fitting."""

    model_name: str
    shared_params: dict[str, float]
    shared_errors: dict[str, float]
    local_params: list[dict[str, float]]
    local_errors: list[dict[str, float]]
    curves_fit: list[np.ndarray]
    frame_r2: list[float]
    global_r2: float
    global_chi2_red: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "shared_params": {k: round(v, 6) for k, v in self.shared_params.items()},
            "shared_errors": {k: round(v, 6) for k, v in self.shared_errors.items()},
            "local_params": [{k: round(v, 6) for k, v in d.items()} for d in self.local_params],
            "frame_r2": [round(r, 4) for r in self.frame_r2],
            "global_r2": round(self.global_r2, 4),
            "global_chi2_red": round(self.global_chi2_red, 3),
        }


class GlobalSAXSFitter:
    """Simultaneous multi-dataset fitter tying physical ``shared_params`` across frames."""

    def __init__(self, model: str | Callable[..., np.ndarray], param_names: list[str] | None = None) -> None:
        if isinstance(model, str):
            if model not in MODEL_REGISTRY:
                raise KeyError(f"Unknown SAXS model {model!r}.")
            self.model_fn, self.param_names = MODEL_REGISTRY[model]
            self.model_name = model
        else:
            if param_names is None:
                raise ValueError("param_names required when passing a custom callable.")
            self.model_fn = model
            self.param_names = list(param_names)
            self.model_name = getattr(model, "__name__", "custom_model")

    def fit(
        self,
        datasets: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
        shared_params: Sequence[str],
        initial: dict[str, float],
        bounds: dict[str, tuple[float, float]] | None = None,
        fixed: dict[str, float] | None = None,
        local_initial: Sequence[dict[str, float]] | None = None,
    ) -> GlobalSAXSResult:
        n_ds = len(datasets)
        if n_ds < 2:
            raise ValueError("GlobalSAXSFitter requires at least 2 datasets.")
        fixed = dict(fixed or {})
        shared_set = set(shared_params)
        free_shared = [p for p in self.param_names if p in shared_set and p not in fixed]
        free_local = [p for p in self.param_names if p not in shared_set and p not in fixed]

        # Build packed optimization vector: [shared..., ds0_local..., ds1_local..., ...]
        p0_list, lb_list, ub_list = [], [], []
        bmap = bounds or {}
        for p in free_shared:
            p0_list.append(float(initial.get(p, 1.0)))
            lo, hi = bmap.get(p, (-np.inf, np.inf))
            lb_list.append(float(lo)); ub_list.append(float(hi))
        for i in range(n_ds):
            loc_i = local_initial[i] if (local_initial is not None and i < len(local_initial)) else {}
            for p in free_local:
                p0_list.append(float(loc_i.get(p, initial.get(p, 1.0))))
                lo, hi = bmap.get(p, (-np.inf, np.inf))
                lb_list.append(float(lo)); ub_list.append(float(hi))

        p0 = np.asarray(p0_list, dtype=np.float64)
        lb = np.asarray(lb_list, dtype=np.float64)
        ub = np.asarray(ub_list, dtype=np.float64)

        clean_ds = []
        for q, y, s in datasets:
            qn = np.asarray(q, dtype=np.float64)
            yn = np.asarray(y, dtype=np.float64)
            sn = np.asarray(s, dtype=np.float64) if s is not None else np.full_like(yn, max(float(np.std(yn)) * 0.02, 1e-6))
            m = np.isfinite(qn) & np.isfinite(yn) & np.isfinite(sn) & (sn > 0)
            clean_ds.append((qn[m], yn[m], sn[m]))

        n_sh = len(free_shared)
        n_lo = len(free_local)

        def _unpack_frame(vec: np.ndarray, idx: int) -> dict[str, float]:
            kw = dict(fixed)
            for j, p in enumerate(free_shared):
                kw[p] = float(vec[j])
            off = n_sh + idx * n_lo
            for j, p in enumerate(free_local):
                kw[p] = float(vec[off + j])
            return kw

        def _resid(vec: np.ndarray) -> np.ndarray:
            parts = []
            for i, (q, y, s) in enumerate(clean_ds):
                kw = _unpack_frame(vec, i)
                parts.append((self.model_fn(q, **kw) - y) / s)
            return np.concatenate(parts)

        opt = least_squares(_resid, p0, bounds=(lb, ub), max_nfev=800)
        res_all = opt.fun
        dof = max(res_all.size - p0.size, 1)
        chi2_red = float(np.sum(res_all ** 2) / dof)
        try:
            cov = np.linalg.pinv(opt.jac.T @ opt.jac) * chi2_red
            perr = np.sqrt(np.maximum(np.diag(cov), 0.0))
        except Exception:
            perr = np.zeros_like(opt.x)

        sh_params = {p: float(opt.x[j]) for j, p in enumerate(free_shared)}
        sh_errors = {p: float(perr[j]) for j, p in enumerate(free_shared)}
        loc_params, loc_errors, fits, r2s = [], [], [], []
        y_concat, f_concat = [], []
        for i, (q, y, _) in enumerate(clean_ds):
            kw = _unpack_frame(opt.x, i)
            yf = np.asarray(self.model_fn(q, **kw), dtype=np.float64)
            fits.append(yf)
            ss_res = float(np.sum((y - yf) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-18
            r2s.append(1.0 - ss_res / ss_tot)
            off = n_sh + i * n_lo
            loc_params.append({p: float(opt.x[off + j]) for j, p in enumerate(free_local)})
            loc_errors.append({p: float(perr[off + j]) for j, p in enumerate(free_local)})
            y_concat.append(y); f_concat.append(yf)

        yc = np.concatenate(y_concat)
        fc = np.concatenate(f_concat)
        g_r2 = float(1.0 - np.sum((yc - fc) ** 2) / (np.sum((yc - np.mean(yc)) ** 2) + 1e-18))

        return GlobalSAXSResult(
            model_name=self.model_name,
            shared_params=sh_params,
            shared_errors=sh_errors,
            local_params=loc_params,
            local_errors=loc_errors,
            curves_fit=fits,
            frame_r2=r2s,
            global_r2=g_r2,
            global_chi2_red=chi2_red,
        )


@dataclass
class MCMCResult:
    """Posterior samples and summary statistics from Goodman-Weare affine-invariant MCMC."""

    param_names: list[str]
    samples_flat: np.ndarray            # (n_eff_samples, n_dim) after burn-in
    medians: dict[str, float]
    err_minus: dict[str, float]         # median - p16
    err_plus: dict[str, float]          # p84 - median
    means: dict[str, float]
    stds: dict[str, float]
    corr_matrix: np.ndarray             # (n_dim, n_dim)
    acceptance_fraction: float
    ess: dict[str, float]
    log_prob_max: float
    map_params: dict[str, float]
    n_walkers: int
    n_steps: int
    burn_in: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "param_names": self.param_names,
            "medians": {k: round(v, 6) for k, v in self.medians.items()},
            "err_minus": {k: round(v, 6) for k, v in self.err_minus.items()},
            "err_plus": {k: round(v, 6) for k, v in self.err_plus.items()},
            "stds": {k: round(v, 6) for k, v in self.stds.items()},
            "acceptance_fraction": round(self.acceptance_fraction, 3),
            "ess": {k: round(v, 1) for k, v in self.ess.items()},
            "map_params": {k: round(v, 6) for k, v in self.map_params.items()},
            "log_prob_max": round(self.log_prob_max, 3),
            "n_samples_flat": int(self.samples_flat.shape[0]),
            "corr_matrix": np.round(self.corr_matrix, 3).tolist(),
        }


def _estimate_ess_1d(x: np.ndarray) -> float:
    n = x.size
    if n < 20:
        return float(n)
    xc = x - np.mean(x)
    var = float(np.var(xc))
    if var <= 1e-18:
        return 1.0
    max_lag = min(60, n // 4)
    tau = 1.0
    for lag in range(1, max_lag):
        rho = float(np.mean(xc[:-lag] * xc[lag:]) / var)
        if rho <= 0.0:
            break
        tau += 2.0 * rho
    return float(max(n / tau, 1.0))


def run_affine_invariant_mcmc(
    log_prob_fn: Callable[[np.ndarray], float],
    init_params: Sequence[float] | np.ndarray,
    param_names: Sequence[str],
    bounds: Sequence[tuple[float, float]] | None = None,
    n_walkers: int = 24,
    n_steps: int = 400,
    burn_in: int = 120,
    stretch_a: float = 2.0,
    seed: int = 42,
) -> MCMCResult:
    """
    Pure-NumPy Goodman & Weare (2010) affine-invariant ensemble stretch-move sampler.

    Returns flattened post-burn-in chains, credible intervals (16th / 50th / 84th),
    effective sample size (ESS), and correlation matrix for corner plots.
    """
    rng = np.random.default_rng(int(seed))
    p0 = np.asarray(init_params, dtype=np.float64)
    ndim = int(p0.size)
    names = list(param_names)
    if len(names) != ndim:
        raise ValueError("len(param_names) must match len(init_params).")

    n_w = max(int(n_walkers), 2 * ndim + 2)
    if n_w % 2 == 1:
        n_w += 1
    n_s = max(int(n_steps), 20)
    b_in = min(max(int(burn_in), 0), n_s - 10)

    if bounds is not None:
        lb = np.array([float(b[0]) for b in bounds], dtype=np.float64)
        ub = np.array([float(b[1]) for b in bounds], dtype=np.float64)
        span = np.where(np.isfinite(ub - lb), ub - lb, np.maximum(np.abs(p0), 1.0))
    else:
        lb = np.full(ndim, -np.inf)
        ub = np.full(ndim, np.inf)
        span = np.maximum(np.abs(p0), 1.0)

    def _safe_lp(theta: np.ndarray) -> float:
        if np.any(theta < lb) or np.any(theta > ub):
            return -np.inf
        val = float(log_prob_fn(theta))
        return val if np.isfinite(val) else -np.inf

    # Initialize tight ball around p0 strictly inside bounds
    walkers = np.zeros((n_w, ndim), dtype=np.float64)
    lp = np.full(n_w, -np.inf, dtype=np.float64)
    for w_idx in range(n_w):
        for attempt in range(50):
            jitter = rng.normal(0.0, 0.015 * (0.5 ** (attempt // 15)), size=ndim) * span
            cand = np.clip(p0 + jitter, lb + 1e-12, ub - 1e-12)
            lpc = _safe_lp(cand)
            if np.isfinite(lpc):
                walkers[w_idx] = cand
                lp[w_idx] = lpc
                break
        if not np.isfinite(lp[w_idx]):
            walkers[w_idx] = p0.copy()
            lp[w_idx] = _safe_lp(p0)

    chain = np.zeros((n_s, n_w, ndim), dtype=np.float64)
    n_acc = 0
    n_tot = 0
    best_lp = float(np.max(lp))
    best_p = walkers[int(np.argmax(lp))].copy()
    half = n_w // 2
    a = float(stretch_a)

    for step in range(n_s):
        # Two-subensemble parallel-safe stretch update
        for grp in (0, 1):
            active = np.arange(0, half) if grp == 0 else np.arange(half, n_w)
            comp = np.arange(half, n_w) if grp == 0 else np.arange(0, half)
            partners = comp[rng.integers(0, comp.size, size=active.size)]
            u = rng.random(active.size)
            z = ((a - 1.0) * u + 1.0) ** 2 / a
            proposals = walkers[partners] + z[:, None] * (walkers[active] - walkers[partners])
            for idx_loc, wi in enumerate(active):
                prop = proposals[idx_loc]
                lp_prop = _safe_lp(prop)
                n_tot += 1
                if np.isfinite(lp_prop):
                    log_r = (ndim - 1.0) * np.log(z[idx_loc]) + (lp_prop - lp[wi])
                    if np.log(rng.random()) < log_r:
                        walkers[wi] = prop
                        lp[wi] = lp_prop
                        n_acc += 1
                        if lp_prop > best_lp:
                            best_lp = lp_prop
                            best_p = prop.copy()
        chain[step] = walkers

    flat = chain[b_in:].reshape(-1, ndim)
    medians, err_m, err_p, means, stds, ess = {}, {}, {}, {}, {}, {}
    for d, nm in enumerate(names):
        col = flat[:, d]
        p16, p50, p84 = np.percentile(col, [16, 50, 84])
        medians[nm] = float(p50)
        err_m[nm] = float(p50 - p16)
        err_p[nm] = float(p84 - p50)
        means[nm] = float(np.mean(col))
        stds[nm] = float(np.std(col))
        ess[nm] = _estimate_ess_1d(chain[b_in:, 0, d]) * min(n_w, 8)

    corr = np.corrcoef(flat.T) if ndim > 1 else np.array([[1.0]])
    corr = np.nan_to_num(corr, nan=0.0)

    return MCMCResult(
        param_names=names,
        samples_flat=flat,
        medians=medians,
        err_minus=err_m,
        err_plus=err_p,
        means=means,
        stds=stds,
        corr_matrix=corr,
        acceptance_fraction=float(n_acc / max(n_tot, 1)),
        ess=ess,
        log_prob_max=best_lp,
        map_params={nm: float(best_p[d]) for d, nm in enumerate(names)},
        n_walkers=n_w,
        n_steps=n_s,
        burn_in=b_in,
    )


# Register advanced analytical models into the unified MODEL_REGISTRY
MODEL_REGISTRY["ellipsoid"] = (ellipsoid_form_factor, ["scale", "r_polar", "r_equatorial", "sld_diff", "bg"])
MODEL_REGISTRY["fractal"] = (fractal_aggregate_model, ["scale", "radius", "fractal_dim", "corr_length", "bg"])
