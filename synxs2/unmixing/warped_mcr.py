# -*- coding: utf-8 -*-
"""
Engine 4: Strain / Swelling-Decoupled Differentiable Phase Resolution & Kinetic Inversion.

Standard chemometric blind-source separation (PCA, NMF, MCR-ALS / pyMCR) assumes rigid,
stationary component spectra:
    I(q, t) = sum_k c_k(t) * S_k(q)

When thermal expansion, lattice microstrain, or lipid/polymer swelling shifts diffraction
peaks by even ~1-3%, rigid NMF/MCR-ALS breaks down and fabricates "ghost" intermediate
phases.

Here we operate on a uniform logarithmic coordinate u = ln(q), where multiplicative
isotropic lattice strain / lamellar swelling  q -> q / (1 + eps_k(t))  becomes an EXACT
translation  u -> u - ln(1 + eps_k(t)).

Differentiable forward model on GPU/CPU (PyTorch):
    I_hat(u, t) = sum_{k=1}^K c_k(t) * W_{delta_k(t)}[ S_k(u) ]

where:
  - S_k(u) >= 0 are pure component spectra (unit-integral normalized via softplus)
  - delta_k(t) = ln(1 + eps_k(t)) is the continuous sub-pixel shift implemented with
    differentiable `F.grid_sample(..., mode='bilinear', padding_mode='border', align_corners=True)`
  - c_k(t) >= 0 are phase fractions (optionally constrained to sum_k c_k(t) = 1, and
    optionally coupled directly to differentiable first-order or Avrami kinetic laws!)
  -Weighted by inverse measurement variance 1 / sigma_I(q, t)^2 propagated from reduction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import NMF


def _select_device(device: str) -> torch.device:
    from ..reduction.hardware_backends import select_torch_device_and_dtype
    dev, _ = select_torch_device_and_dtype(device, prefer_fp64=True)
    return dev


@dataclass
class WarpedMCRResult:
    """Result of strain/swelling-decoupled differentiable phase unmixing."""

    q: np.ndarray
    u_logq: np.ndarray
    I_obs_logq: np.ndarray
    I_recon_logq: np.ndarray
    I_recon_q: np.ndarray
    components_S_logq: np.ndarray   # (K, Nu)
    components_S_q: np.ndarray      # (K, Nq)
    concentrations_C: np.ndarray    # (T, K)
    strain_eps: np.ndarray          # (T, K), fractional d-spacing change (q' = q / (1 + eps))
    delta_logq: np.ndarray          # (T, K), ln(1 + eps)
    t_coords: np.ndarray
    r2: float
    chi2_red: float
    kinetic_params: dict[str, Any] | None
    sigma_C: np.ndarray | None
    sigma_strain: np.ndarray | None
    loss_history: list[float]
    device: str


def _warp_spectra_1d(S: torch.Tensor, delta: torch.Tensor, u_span: float) -> torch.Tensor:
    """
    Evaluate S_k(u - delta_k(t)) for all (t, k) continuously via 1D bilinear grid_sample.

    Parameters
    ----------
    S : (K, Nu) tensor of pure component spectra
    delta : (T, K) tensor of shifts in ln(q)
    u_span : u_max - u_min

    Returns
    -------
    warped : (T, K, Nu) tensor
    """
    T, K = delta.shape
    Nu = S.shape[1]
    # Normalize u to [-1, 1]
    base_x = torch.linspace(-1.0, 1.0, Nu, device=S.device, dtype=S.dtype)  # (Nu,)
    # Shift in normalized grid coordinates: delta_x = 2 * delta / u_span
    shift_x = 2.0 * delta / max(u_span, 1e-12)  # (T, K)
    # Sample S_k at x_src = x - shift_x so positive eps (d expands, q decreases) shifts peak left
    # Wait: if d' = d*(1+eps), then q' = q/(1+eps) -> u' = u - delta -> S_warped(u') = S(u' + delta)
    grid_x = base_x[None, None, :] + shift_x[:, :, None]  # (T, K, Nu)
    grid_y = torch.zeros_like(grid_x)

    # Reshape to batch size K, H=1, W=Nu for grid_sample: input (K, 1, 1, Nu), grid (K, T, Nu, 2)
    S_img = S[:, None, None, :]  # (K, 1, 1, Nu)
    grid = torch.stack([grid_x.permute(1, 0, 2), grid_y.permute(1, 0, 2)], dim=-1)  # (K, T, Nu, 2)
    sampled = F.grid_sample(
        S_img, grid, mode="bilinear", padding_mode="border", align_corners=True
    )  # (K, 1, T, Nu)
    return sampled[:, 0, :, :].permute(1, 0, 2)  # (T, K, Nu)


class WarpedDifferentiableMCR:
    """PyTorch GPU/CPU strain/swelling-decoupled differentiable MCR-NMF engine."""

    def __init__(
        self,
        n_components: int = 2,
        n_logq: int | None = None,
        closure: bool = True,
        max_strain: float = 0.08,
        strain_smooth_weight: float = 3e-3,
        strain_l2_weight: float = 0.0,
        spec_smooth_weight: float = 8e-5,
        conc_smooth_weight: float = 1e-4,
        spectral_sep_weight: float = 0.0,
        kinetic_model: str | None = None,  # None | "first_order" | "avrami"
        kinetic_weight: float = 0.05,
        kinetic_phase_idx: int = 1,
        n_warmup_rigid: int = 40,
        n_adam: int = 400,
        n_lbfgs: int = 100,
        lr: float = 0.03,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        self.n_components = int(n_components)
        self.n_logq = n_logq
        self.closure = bool(closure)
        self.max_strain = float(max_strain)
        self.strain_smooth_weight = float(strain_smooth_weight)
        self.strain_l2_weight = float(strain_l2_weight)
        self.spec_smooth_weight = float(spec_smooth_weight)
        self.conc_smooth_weight = float(conc_smooth_weight)
        self.spectral_sep_weight = float(spectral_sep_weight)
        self.kinetic_model = kinetic_model
        self.kinetic_weight = float(kinetic_weight)
        self.kinetic_phase_idx = int(kinetic_phase_idx)
        self.n_warmup_rigid = int(n_warmup_rigid)
        self.n_adam = int(n_adam)
        self.n_lbfgs = int(n_lbfgs)
        self.lr = float(lr)
        self.device_str = device
        self.seed = int(seed)

    def _to_logq(
        self,
        q: np.ndarray,
        Y: np.ndarray,
        sigma: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_pos = q > 0
        q_p = q[q_pos]
        Y_p = Y[:, q_pos]
        T, Nq = Y_p.shape
        Nu = int(self.n_logq) if self.n_logq is not None else Nq
        u_grid = np.linspace(np.log(q_p.min()), np.log(q_p.max()), Nu, dtype=np.float64)
        q_u = np.exp(u_grid)
        Y_u = np.vstack([np.interp(q_u, q_p, Y_p[t]) for t in range(T)])
        if sigma is not None:
            sig_p = sigma[:, q_pos]
            sig_u = np.vstack([np.interp(q_u, q_p, sig_p[t]) for t in range(T)])
            pos = sig_u[np.isfinite(sig_u) & (sig_u > 0)]
            med = float(np.median(pos)) if pos.size else max(float(np.std(Y_u)) * 0.01, 1e-6)
            sig_u = np.where(np.isfinite(sig_u) & (sig_u > 0), sig_u, med)
        else:
            sig_est = max(float(np.std(Y_u)) * 0.01, 1e-6)
            sig_u = np.full_like(Y_u, sig_est)
        return u_grid, Y_u, sig_u

    def _init_from_data(self, Y_u: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
        """Initialize S and C from endpoint / extreme frames or NMF."""
        T, Nu = Y_u.shape
        Y_pos = np.maximum(Y_u, 1e-9)
        if K == 2:
            # Purest endpoints tend to lie at start and end of an evolving series
            s0 = Y_pos[0].copy()
            s1 = Y_pos[-1].copy()
            # Ensure distinct initialization
            if np.allclose(s0, s1, rtol=1e-2):
                nmf = NMF(n_components=K, init="nndsvda", max_iter=500, random_state=self.seed)
                C0 = nmf.fit_transform(Y_pos)
                S0 = nmf.components_
            else:
                S0 = np.vstack([s0, s1])
                C0 = np.column_stack([np.linspace(0.9, 0.1, T), np.linspace(0.1, 0.9, T)])
        else:
            nmf = NMF(n_components=K, init="nndsvda", max_iter=500, random_state=self.seed)
            C0 = nmf.fit_transform(Y_pos)
            S0 = nmf.components_

        S0 = np.maximum(S0, 1e-6)
        C0 = np.maximum(C0, 1e-4)
        # Scale normalization: keep S mean ~ 1
        scales = np.maximum(np.mean(S0, axis=1, keepdims=True), 1e-9)
        S0 = S0 / scales
        C0 = C0 * scales.T
        if self.closure:
            C0 = C0 / np.maximum(np.sum(C0, axis=1, keepdims=True), 1e-9)
        return S0, C0

    def _fit_core(
        self,
        q_np: np.ndarray,
        u_grid: np.ndarray,
        Y_u: np.ndarray,
        sig_u: np.ndarray,
        t_np: np.ndarray,
        dev: torch.device,
        init_S: np.ndarray | None = None,
        init_C: np.ndarray | None = None,
        init_delta: np.ndarray | None = None,
        n_adam_override: int | None = None,
        n_lbfgs_override: int | None = None,
    ) -> WarpedMCRResult:
        torch.manual_seed(self.seed)
        T, Nu = Y_u.shape
        K = self.n_components
        u_span = float(u_grid[-1] - u_grid[0])

        # Global data normalization for numerical conditioning
        global_scale = max(float(np.mean(np.abs(Y_u))), 1e-9)
        Y_scaled = Y_u / global_scale
        sig_scaled = np.maximum(sig_u / global_scale, 1e-6)

        Y_t = torch.tensor(Y_scaled, dtype=torch.float64, device=dev)
        w_t = torch.tensor(1.0 / sig_scaled, dtype=torch.float64, device=dev)
        # Normalize weights so mean(w^2) == 1 (keeps regularization hyperparameters scale-invariant)
        w_norm = torch.sqrt(torch.mean(w_t ** 2))
        w_fit = w_t / torch.clamp(w_norm, min=1e-12)

        t_min, t_max = float(t_np.min()), float(t_np.max())
        t_span = max(t_max - t_min, 1e-9)
        t_norm_t = torch.tensor((t_np - t_min) / t_span, dtype=torch.float64, device=dev)

        if init_S is None or init_C is None:
            S0, C0 = self._init_from_data(Y_scaled, K)
        else:
            S0 = np.maximum(init_S / global_scale, 1e-6)
            C0 = np.maximum(init_C, 1e-4)

        def _inv_softplus(x: np.ndarray) -> np.ndarray:
            return np.log(np.expm1(np.maximum(x, 1e-6)) + 1e-8)

        S_raw = torch.tensor(np.ascontiguousarray(_inv_softplus(S0)), dtype=torch.float64, device=dev, requires_grad=True)
        if self.closure:
            C_raw = torch.tensor(np.ascontiguousarray(np.log(np.maximum(C0, 1e-5))), dtype=torch.float64, device=dev, requires_grad=True)
        else:
            C_raw = torch.tensor(np.ascontiguousarray(_inv_softplus(C0)), dtype=torch.float64, device=dev, requires_grad=True)

        delta_max = float(np.log(1.0 + self.max_strain))
        if init_delta is not None:
            ratio = np.clip(init_delta / max(delta_max, 1e-9), -0.95, 0.95)
            d_raw0 = np.arctanh(ratio)
        else:
            d_raw0 = np.zeros((T, K), dtype=np.float64)
        d_raw = torch.tensor(d_raw0, dtype=torch.float64, device=dev, requires_grad=True)

        params = [S_raw, C_raw, d_raw]

        # Per-phase scattering power alpha_k (essential when closure=True and phases have different total intensity)
        if self.closure:
            alpha_raw = torch.tensor(_inv_softplus(np.ones(K, dtype=np.float64)), dtype=torch.float64, device=dev, requires_grad=True)
            params.append(alpha_raw)
        else:
            alpha_raw = None

        # Optional differentiable kinetic model parameters
        use_kin = self.kinetic_model in ("first_order", "avrami")
        if use_kin:
            k_raw = torch.tensor(0.0, dtype=torch.float64, device=dev, requires_grad=True)  # softplus -> ~0.69 in normalized t
            c_inf_raw = torch.tensor(0.0, dtype=torch.float64, device=dev, requires_grad=True)  # sigmoid -> 0.5
            c0_raw = torch.tensor(-2.0, dtype=torch.float64, device=dev, requires_grad=True)
            params.extend([k_raw, c_inf_raw, c0_raw])
            if self.kinetic_model == "avrami":
                n_raw = torch.tensor(0.5, dtype=torch.float64, device=dev, requires_grad=True)  # 0.5 + softplus -> ~1.5
                params.append(n_raw)
            else:
                n_raw = None
        else:
            k_raw = c_inf_raw = c0_raw = n_raw = None

        loss_history: list[float] = []

        def _decode():
            S = F.softplus(S_raw) + 1e-9
            # Unit-mean gauge fixing on S; scattering power carried by phase_alpha when closure=True
            S_mean = torch.mean(S, dim=1, keepdim=True)
            S_norm = S / torch.clamp(S_mean, min=1e-12)
            if self.closure:
                C = F.softmax(C_raw, dim=1)
                phase_alpha = F.softplus(alpha_raw) + 1e-6
            else:
                C = F.softplus(C_raw)
                phase_alpha = torch.ones(K, dtype=torch.float64, device=dev)
            # Concentration-weighted mean-zero gauge so unpopulated frames (c_k ~ 0) never bias shift gauge
            delta_raw_bounded = delta_max * torch.tanh(d_raw)
            w_c = C.detach() ** 2
            delta_mean = torch.sum(w_c * delta_raw_bounded, dim=0, keepdim=True) / torch.clamp(
                torch.sum(w_c, dim=0, keepdim=True), min=1e-8
            )
            delta = delta_raw_bounded - delta_mean
            return S_norm, C, phase_alpha, delta

        def _kinetic_curve():
            if not use_kin:
                return None
            k_eff = F.softplus(k_raw) + 1e-4
            c_inf = torch.sigmoid(c_inf_raw)
            c0_val = torch.sigmoid(c0_raw)
            if self.kinetic_model == "first_order":
                return c_inf - (c_inf - c0_val) * torch.exp(-k_eff * t_norm_t)
            else:
                n_exp = 0.5 + F.softplus(n_raw)
                return c_inf - (c_inf - c0_val) * torch.exp(-((k_eff * t_norm_t + 1e-8) ** n_exp))

        def _loss():
            S_norm, C, phase_alpha, delta = _decode()
            W_S = _warp_spectra_1d(S_norm, delta, u_span)  # (T, K, Nu)
            pred = torch.sum((C * phase_alpha[None, :])[:, :, None] * W_S, dim=1)
            data_loss = torch.mean(((pred - Y_t) * w_fit) ** 2)

            # Smoothness regularizers (physical continuity of spectra, strain, concentrations)
            d2_S = S_norm[:, 2:] - 2.0 * S_norm[:, 1:-1] + S_norm[:, :-2]
            reg_S = self.spec_smooth_weight * torch.mean(d2_S ** 2)

            if T >= 3:
                d2_d = delta[2:, :] - 2.0 * delta[1:-1, :] + delta[:-2, :]
                reg_d = self.strain_smooth_weight * torch.mean((d2_d / max(delta_max, 1e-6)) ** 2)
                d2_C = C[2:, :] - 2.0 * C[1:-1, :] + C[:-2, :]
                reg_C = self.conc_smooth_weight * torch.mean(d2_C ** 2)
            elif T == 2:
                d1_d = delta[1:, :] - delta[:-1, :]
                reg_d = self.strain_smooth_weight * torch.mean((d1_d / max(delta_max, 1e-6)) ** 2)
                reg_C = 0.0
            else:
                reg_d = 0.0
                reg_C = 0.0
            reg_d = reg_d + self.strain_l2_weight * torch.mean((delta / max(delta_max, 1e-6)) ** 2)

            # Gentle pairwise spectral cosine-overlap penalty to break MCR rotational ambiguity
            reg_sep = 0.0
            if K >= 2 and self.spectral_sep_weight > 0.0:
                s_norms = torch.sqrt(torch.sum(S_norm ** 2, dim=1) + 1e-12)
                pair_sum = 0.0
                n_pairs = 0
                for i in range(K):
                    for j in range(i + 1, K):
                        cos_ij = torch.sum(S_norm[i] * S_norm[j]) / (s_norms[i] * s_norms[j] + 1e-12)
                        pair_sum = pair_sum + cos_ij ** 2
                        n_pairs += 1
                reg_sep = self.spectral_sep_weight * (pair_sum / max(n_pairs, 1))

            reg_kin = 0.0
            if use_kin:
                c_kin = _kinetic_curve()
                idx_p = min(self.kinetic_phase_idx, K - 1)
                reg_kin = self.kinetic_weight * torch.mean((C[:, idx_p] - c_kin) ** 2)

            return data_loss + reg_S + reg_d + reg_C + reg_sep + reg_kin

        # Stage 0: Rigid warmup (freeze d_raw=0 so pure spectra & phase fractions separate cleanly first)
        n_adam = self.n_adam if n_adam_override is None else int(n_adam_override)
        if init_S is None and n_adam > 0 and self.n_warmup_rigid > 0:
            rigid_params = [p for p in params if p is not d_raw]
            d_raw.requires_grad_(False)
            opt_warm = torch.optim.Adam(rigid_params, lr=self.lr)
            for _ in range(self.n_warmup_rigid):
                opt_warm.zero_grad()
                loss = _loss()
                loss.backward()
                opt_warm.step()
                loss_history.append(float(loss.detach().cpu().item()))
            d_raw.requires_grad_(True)

        # Stage 1: Joint Adam optimization
        if n_adam > 0:
            opt_adam = torch.optim.Adam(params, lr=self.lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_adam, T_max=n_adam, eta_min=self.lr * 0.05)
            for _ in range(n_adam):
                opt_adam.zero_grad()
                loss = _loss()
                loss.backward()
                opt_adam.step()
                sched.step()
                loss_history.append(float(loss.detach().cpu().item()))

        # Stage 2: L-BFGS polish
        n_lbfgs = self.n_lbfgs if n_lbfgs_override is None else int(n_lbfgs_override)
        if n_lbfgs > 0:
            opt_lb = torch.optim.LBFGS(params, lr=1.0, max_iter=n_lbfgs, line_search_fn="strong_wolfe")

            def _closure():
                opt_lb.zero_grad()
                loss = _loss()
                loss.backward()
                loss_history.append(float(loss.detach().cpu().item()))
                return loss

            opt_lb.step(_closure)

        with torch.no_grad():
            S_norm, C, phase_alpha, delta = _decode()
            W_S = _warp_spectra_1d(S_norm, delta, u_span)
            pred_t = torch.sum((C * phase_alpha[None, :])[:, :, None] * W_S, dim=1)

            S_u_np = (S_norm * phase_alpha[:, None]).cpu().numpy() * global_scale
            C_np = C.cpu().numpy()
            delta_np = delta.cpu().numpy()
            # Re-reference each phase's strain using well-populated frames (c_k >= 0.20),
            # linearly extrapolating to leading unpopulated frames, then anchor at t=0.
            for k in range(K):
                pop = np.where(C_np[:, k] >= 0.20)[0]
                if pop.size >= 3:
                    if pop[0] > 0:
                        fit_idx = pop[: min(pop.size, 6)]
                        slope, intercept = np.polyfit(t_np[fit_idx], delta_np[fit_idx, k], 1)
                        delta_np[: int(pop[0]), k] = slope * t_np[: int(pop[0])] + intercept
                    delta_np[:, k] = delta_np[:, k] - delta_np[0, k]
                else:
                    t_ref_idx = int(np.argmax(C_np[:, k]))
                    delta_np[:, k] = delta_np[:, k] - delta_np[t_ref_idx, k]
            eps_np = np.expm1(delta_np)
            recon_u_np = pred_t.cpu().numpy() * global_scale

            # Interpolate back onto original q grid
            q_u = np.exp(u_grid)
            S_q_np = np.vstack([np.interp(q_np, q_u, S_u_np[k]) for k in range(K)])
            recon_q_np = np.vstack([np.interp(q_np, q_u, recon_u_np[t]) for t in range(T)])

            # R^2 and reduced chi^2
            ss_res = float(np.sum((Y_u - recon_u_np) ** 2))
            ss_tot = float(np.sum((Y_u - np.mean(Y_u)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
            chi2 = float(np.sum(((Y_u - recon_u_np) / sig_u) ** 2))
            dof = max(T * Nu - (K * Nu + T * K), 1)
            chi2_red = chi2 / dof

            kin_out: dict[str, Any] | None = None
            if use_kin:
                k_phys = float((F.softplus(k_raw) + 1e-4).cpu().item()) / t_span
                c_inf_v = float(torch.sigmoid(c_inf_raw).cpu().item())
                c0_v = float(torch.sigmoid(c0_raw).cpu().item())
                c_kin_np = _kinetic_curve().cpu().numpy()
                kin_out = {
                    "model": self.kinetic_model,
                    "k": k_phys,
                    "t_half": float(np.log(2.0) / max(k_phys, 1e-15)),
                    "c0": c0_v,
                    "c_inf": c_inf_v,
                    "phase_index": min(self.kinetic_phase_idx, K - 1),
                    "fitted_curve": c_kin_np,
                }
                if self.kinetic_model == "avrami" and n_raw is not None:
                    kin_out["n_avrami"] = float((0.5 + F.softplus(n_raw)).cpu().item())

        return WarpedMCRResult(
            q=q_np,
            u_logq=u_grid,
            I_obs_logq=Y_u,
            I_recon_logq=recon_u_np,
            I_recon_q=recon_q_np,
            components_S_logq=S_u_np,
            components_S_q=S_q_np,
            concentrations_C=C_np,
            strain_eps=eps_np,
            delta_logq=delta_np,
            t_coords=t_np,
            r2=r2,
            chi2_red=chi2_red,
            kinetic_params=kin_out,
            sigma_C=None,
            sigma_strain=None,
            loss_history=loss_history,
            device=str(dev),
        )

    def fit(
        self,
        q: np.ndarray,
        I_series: np.ndarray,
        sigma_series: np.ndarray | None = None,
        t_coords: np.ndarray | None = None,
    ) -> WarpedMCRResult:
        """Fit the strain/swelling-decoupled differentiable MCR model on `(T, Nq)` series."""
        dev = _select_device(self.device_str)
        q_np = np.asarray(q, dtype=np.float64)
        Y_np = np.asarray(I_series, dtype=np.float64)
        sig_np = np.asarray(sigma_series, dtype=np.float64) if sigma_series is not None else None
        t_np = np.arange(Y_np.shape[0], dtype=np.float64) if t_coords is None else np.asarray(t_coords, dtype=np.float64)
        u_grid, Y_u, sig_u = self._to_logq(q_np, Y_np, sig_np)
        return self._fit_core(q_np, u_grid, Y_u, sig_u, t_np, dev)

    def bootstrap_uncertainty(
        self,
        base_result: WarpedMCRResult,
        sigma_series: np.ndarray | None = None,
        n_boot: int = 8,
        seed: int = 123,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast GPU warm-started residual bootstrap for (sigma_C, sigma_strain)."""
        dev = _select_device(self.device_str)
        rng = np.random.default_rng(seed)
        resid = base_result.I_obs_logq - base_result.I_recon_logq
        sig_u = np.full_like(base_result.I_obs_logq, max(float(np.std(resid)), 1e-6))
        if sigma_series is not None:
            _, _, sig_u = self._to_logq(base_result.q, base_result.I_obs_logq, sigma_series)

        C_draws = []
        eps_draws = []
        for b in range(n_boot):
            noise = rng.normal(0.0, 1.0, size=resid.shape) * np.maximum(np.abs(resid), sig_u * 0.5)
            Y_b = base_result.I_recon_logq + noise
            rb = self._fit_core(
                base_result.q,
                base_result.u_logq,
                Y_b,
                sig_u,
                base_result.t_coords,
                dev,
                init_S=base_result.components_S_logq,
                init_C=base_result.concentrations_C,
                init_delta=base_result.delta_logq,
                n_adam_override=0,
                n_lbfgs_override=30,
            )
            C_draws.append(rb.concentrations_C)
            eps_draws.append(rb.strain_eps)

        sig_C = np.std(np.stack(C_draws, axis=0), axis=0, ddof=1)
        sig_eps = np.std(np.stack(eps_draws, axis=0), axis=0, ddof=1)
        base_result.sigma_C = sig_C
        base_result.sigma_strain = sig_eps
        return sig_C, sig_eps


def compare_standard_nmf_mcr(
    I_series: np.ndarray,
    n_components: int = 2,
    closure: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Baseline rigid (unwarped) NMF / MCR-ALS comparison using scikit-learn NMF.
    Demonstrates the classic 'ghost phase' failure when peaks shift under strain/swelling.
    """
    Y = np.maximum(np.asarray(I_series, dtype=np.float64), 0.0)
    nmf = NMF(n_components=n_components, init="nndsvda", max_iter=1000, random_state=seed)
    C = nmf.fit_transform(Y)
    S = nmf.components_
    recon = C @ S
    ss_res = float(np.sum((Y - recon) ** 2))
    ss_tot = float(np.sum((Y - np.mean(Y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    if closure:
        s_scale = np.maximum(np.mean(S, axis=1, keepdims=True), 1e-12)
        S = S / s_scale
        C = C * s_scale.T
        C = C / np.maximum(np.sum(C, axis=1, keepdims=True), 1e-12)
    return {
        "components_S": S,
        "concentrations_C": C,
        "I_recon": recon,
        "r2": r2,
        "rmse": float(np.sqrt(np.mean((Y - recon) ** 2))),
    }
