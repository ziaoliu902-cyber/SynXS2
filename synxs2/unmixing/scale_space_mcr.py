# -*- coding: utf-8 -*-
"""
Scale-Space (Shift + Broadening) Differentiable Warped MCR & Mechanistic ODE Networks
(`synxs2.unmixing.scale_space_mcr`).

Extends `WarpedDifferentiableMCR` in two fundamental directions:
  1. **Continuous Fourier Scale-Space Broadening**: In uniform ``u = ln(q)`` coordinates,
     both isotropic lattice strain ``q -> q / (1 + eps_k(t))`` and proportional
     microstrain / Scherrer broadening are shift-invariant operations:
         I_hat(u, t) = sum_{k=1}^K alpha_k * C_{t,k} * W_{delta_{t,k}}[ B_{sigma_{t,k}}[ S_k(u) ] ]
     where ``B_{sigma}`` is a differentiable reflect-padded FFT Gaussian smoothing kernel
     with per-phase non-negative broadening ``sigma_{t,k} >= 0`` anchored at each phase's
     sharpest observed state. This cleanly resolves operando recrystallization / grain
     coarsening (such as DESY P07 laser-annealed ``dkf415``) without inflating rank.
  2. **Differentiable Mechanistic ODE Reaction Networks**: Solves exact linear reaction
     systems ``dC/dt = Q(k) C`` via ``torch.linalg.matrix_exp`` for:
       - ``"sequential_ABC"`` : A -k1-> B -k2-> C (K=3)
       - ``"reversible_ABC"`` : A <-k_m1/k1-> B -k2-> C (K=3)
       - ``"parallel_ABC"``   : A -k1-> B, A -k2-> C (K=3)
     Eliminates bilinear rotational ambiguity for K=3 intermediates and recovers
     physical rate constants in real time units.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import NMF

from .warped_mcr import _select_device, _warp_spectra_1d


@dataclass
class ScaleSpaceMCRResult:
    """Result from scale-space (shift + broadening) differentiable MCR-ODE inversion."""

    q: np.ndarray
    u_logq: np.ndarray
    I_obs_logq: np.ndarray
    I_recon_logq: np.ndarray
    I_recon_q: np.ndarray
    components_S_logq: np.ndarray     # (K, Nu) sharpest pure spectra
    components_S_q: np.ndarray        # (K, Nq)
    concentrations_C: np.ndarray      # (T, K)
    strain_eps: np.ndarray            # (T, K) fractional d-spacing strain
    delta_logq: np.ndarray            # (T, K) ln(1 + eps)
    broadening_sigma_u: np.ndarray    # (T, K) Gaussian sigma in ln(q) units (relative to sharpest state)
    broadening_fwhm_rel_pct: np.ndarray  # (T, K) 2.35482 * sigma_u * 100 (%)
    t_coords: np.ndarray
    r2: float
    chi2_red: float
    kinetic_network: str | None
    kinetic_params: dict[str, Any] | None
    loss_history: list[float]
    device: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "r2": round(self.r2, 5),
            "chi2_red": round(self.chi2_red, 4),
            "device": self.device,
            "kinetic_network": self.kinetic_network,
            "max_broadening_fwhm_rel_pct": round(float(np.max(self.broadening_fwhm_rel_pct)), 4),
            "max_abs_strain_pct": round(float(np.max(np.abs(self.strain_eps))) * 100.0, 4),
        }
        if self.kinetic_params is not None:
            out["kinetic_params"] = {
                k: v for k, v in self.kinetic_params.items() if k != "fitted_curve"
            }
        return out


def _blur_spectra_fft_1d(
    S: torch.Tensor,
    sigma_bins: torch.Tensor,
    pad_bins: int = 32,
) -> torch.Tensor:
    """
    Apply differentiable Gaussian scale-space broadening in ``u = ln(q)`` via reflect-padded FFT.

    Parameters
    ----------
    S : (K, Nu) tensor of pure sharp spectra
    sigma_bins : (T, K) tensor of non-negative Gaussian widths in bin units
    pad_bins : reflection padding width preventing circular wrap-around
    """
    K, Nu = S.shape
    T = sigma_bins.shape[0]
    p = min(int(pad_bins), max(Nu // 2, 1))
    # Reflect pad requires 3D+ input (K, 1, Nu)
    S_pad = F.pad(S[:, None, :], (p, p), mode="reflect")[:, 0, :]  # (K, Np)
    Np = S_pad.shape[1]
    freqs = torch.fft.rfftfreq(Np, device=S.device, dtype=S.dtype)  # (Nf,)
    omega2 = (2.0 * np.pi * freqs) ** 2  # (Nf,)
    S_fft = torch.fft.rfft(S_pad, dim=1)  # (K, Nf) complex

    # Multiplier: (T, K, Nf)
    mult = torch.exp(-0.5 * (sigma_bins[:, :, None] ** 2) * omega2[None, None, :])
    out_fft = S_fft[None, :, :] * mult
    out_pad = torch.fft.irfft(out_fft, n=Np, dim=2)  # (T, K, Np)
    return torch.clamp(out_pad[:, :, p: p + Nu], min=0.0)


def _warp_3d_spectra(W_TK: torch.Tensor, delta: torch.Tensor, u_span: float) -> torch.Tensor:
    """
    Shift each frame's broadened spectrum ``W_TK[t, k, :]`` by ``delta[t, k]`` in ``ln(q)``.
    """
    T, K, Nu = W_TK.shape
    base_x = torch.linspace(-1.0, 1.0, Nu, device=W_TK.device, dtype=W_TK.dtype)
    shift_x = 2.0 * delta / max(u_span, 1e-12)  # (T, K)
    grid_x = base_x[None, None, :] + shift_x[:, :, None]  # (T, K, Nu)
    grid_y = torch.zeros_like(grid_x)
    inp = W_TK.reshape(T * K, 1, 1, Nu)
    grid = torch.stack([grid_x.reshape(T * K, 1, Nu), grid_y.reshape(T * K, 1, Nu)], dim=-1)
    sampled = F.grid_sample(inp, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return sampled[:, 0, 0, :].reshape(T, K, Nu)


def solve_kinetic_ode_network(
    t_norm: torch.Tensor,
    network: str,
    rates: torch.Tensor,
    c0: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Exact differentiable linear ODE solution ``C(t) = exp(t * Q) @ C(0)`` via ``matrix_exp``.

    Supported networks (all K=3, probability-conserving ``sum_k C_{t,k} = 1``):
      - ``"sequential_ABC"`` : A -k1-> B -k2-> C, ``rates = [k1, k2]``
      - ``"reversible_ABC"`` : A <-km1/k1-> B -k2-> C, ``rates = [k1, km1, k2]``
      - ``"parallel_ABC"``   : A -k1-> B, A -k2-> C, ``rates = [k1, k2]``
    """
    dtype = t_norm.dtype
    dev = t_norm.device
    net = network.lower()
    if c0 is None:
        c0_vec = torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=dev)
    else:
        c0_vec = c0 / torch.clamp(torch.sum(c0), min=1e-12)

    Q = torch.zeros((3, 3), dtype=dtype, device=dev)
    if net == "sequential_abc":
        k1, k2 = rates[0], rates[1]
        Q[0, 0] = -k1
        Q[1, 0] = k1
        Q[1, 1] = -k2
        Q[2, 1] = k2
    elif net == "reversible_abc":
        k1, km1, k2 = rates[0], rates[1], rates[2]
        Q[0, 0] = -k1
        Q[0, 1] = km1
        Q[1, 0] = k1
        Q[1, 1] = -(km1 + k2)
        Q[2, 1] = k2
    elif net == "parallel_abc":
        k1, k2 = rates[0], rates[1]
        Q[0, 0] = -(k1 + k2)
        Q[1, 0] = k1
        Q[2, 0] = k2
    else:
        raise ValueError(
            f"Unsupported kinetic_network {network!r}; use 'sequential_ABC', 'reversible_ABC', or 'parallel_ABC'."
        )

    # Batched exact matrix exponential across all time points (T, 3, 3)
    exp_mats = torch.linalg.matrix_exp(t_norm[:, None, None] * Q[None, :, :])
    C = torch.matmul(exp_mats, c0_vec[None, :, None])[:, :, 0]
    C = torch.clamp(C, min=0.0)
    return C / torch.clamp(torch.sum(C, dim=1, keepdim=True), min=1e-12)


class ScaleSpaceWarpedMCR:
    """
    GPU/CPU Scale-Space Differentiable MCR-ODE engine resolving simultaneous
    phase transformation, lattice strain shift, peak broadening (grain growth /
    microstrain relaxation), and mechanistic multi-step kinetics.
    """

    def __init__(
        self,
        n_components: int = 2,
        n_logq: int | None = None,
        closure: bool = True,
        max_strain: float = 0.08,
        enable_broadening: bool = True,
        max_broadening_bins: float = 12.0,
        pad_bins: int = 32,
        strain_smooth_weight: float = 2e-3,
        broadening_smooth_weight: float = 2e-3,
        broadening_l2_weight: float = 1e-4,
        spec_smooth_weight: float = 6e-5,
        conc_smooth_weight: float = 1e-4,
        kinetic_network: str | None = None,
        hard_kinetics: bool = False,
        kinetic_weight: float = 0.5,
        n_warmup_rigid: int = 40,
        n_adam: int = 450,
        n_lbfgs: int = 100,
        lr: float = 0.03,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        self.n_components = int(n_components)
        self.n_logq = n_logq
        self.closure = bool(closure)
        self.max_strain = float(max_strain)
        self.enable_broadening = bool(enable_broadening)
        self.max_broadening_bins = float(max_broadening_bins)
        self.pad_bins = int(pad_bins)
        self.strain_smooth_weight = float(strain_smooth_weight)
        self.broadening_smooth_weight = float(broadening_smooth_weight)
        self.broadening_l2_weight = float(broadening_l2_weight)
        self.spec_smooth_weight = float(spec_smooth_weight)
        self.conc_smooth_weight = float(conc_smooth_weight)
        self.kinetic_network = kinetic_network
        self.hard_kinetics = bool(hard_kinetics)
        self.kinetic_weight = float(kinetic_weight)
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

    def _init_basis(self, Y_scaled: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
        T, _ = Y_scaled.shape
        Y_pos = np.maximum(Y_scaled, 1e-9)
        if K == 1 and self.enable_broadening:
            # Initialize from the sharpest frame so scale-space broadening only blurs outward
            sharpness = np.max(Y_pos, axis=1) / np.maximum(np.median(Y_pos, axis=1), 1e-6)
            i_sharp = int(np.argmax(sharpness))
            S0 = Y_pos[i_sharp: i_sharp + 1].copy()
            C0 = np.ones((T, 1), dtype=np.float64)
        elif K == 2 and self.enable_broadening:
            # Peak-sharpness extremal initialization: sharpest frame vs broadest/lowest-peak frame
            sharpness = np.max(Y_pos, axis=1) / np.maximum(np.median(Y_pos, axis=1), 1e-6)
            i_broad = int(np.argmin(sharpness))
            i_sharp = int(np.argmax(sharpness))
            if i_broad == i_sharp:
                i_broad, i_sharp = 0, T - 1
            S0 = np.vstack([Y_pos[i_broad], Y_pos[i_sharp]])
            # Smooth fraction initialized from normalized sharpness projection
            sh_norm = (sharpness - sharpness[i_broad]) / max(sharpness[i_sharp] - sharpness[i_broad], 1e-9)
            sh_norm = np.clip(sh_norm, 0.05, 0.95)
            C0 = np.column_stack([1.0 - sh_norm, sh_norm])
        else:
            nmf = NMF(n_components=K, init="nndsvda", max_iter=600, random_state=self.seed)
            C0 = nmf.fit_transform(Y_pos)
            S0 = nmf.components_
            # Sort components by peak time so A->B->C matches chronological order
            order = np.argsort([float(np.argmax(C0[:, k])) for k in range(K)])
            C0 = C0[:, order]
            S0 = S0[order, :]

        S0 = np.maximum(S0, 1e-6)
        C0 = np.maximum(C0, 1e-4)
        sc = np.maximum(np.mean(S0, axis=1, keepdims=True), 1e-9)
        S0 = S0 / sc
        C0 = C0 * sc.T
        if self.closure:
            C0 = C0 / np.maximum(np.sum(C0, axis=1, keepdims=True), 1e-9)
        return np.ascontiguousarray(S0), np.ascontiguousarray(C0)

    def fit(
        self,
        q: np.ndarray,
        I_series: np.ndarray,
        sigma_series: np.ndarray | None = None,
        t_coords: np.ndarray | None = None,
    ) -> ScaleSpaceMCRResult:
        """Fit scale-space (shift + broadening) differentiable MCR-ODE model."""
        dev = _select_device(self.device_str)
        torch.manual_seed(self.seed)

        q_np = np.asarray(q, dtype=np.float64)
        Y_np = np.asarray(I_series, dtype=np.float64)
        sig_np = np.asarray(sigma_series, dtype=np.float64) if sigma_series is not None else None
        t_np = np.arange(Y_np.shape[0], dtype=np.float64) if t_coords is None else np.asarray(t_coords, dtype=np.float64)

        u_grid, Y_u, sig_u = self._to_logq(q_np, Y_np, sig_np)
        T, Nu = Y_u.shape
        K = self.n_components
        u_span = float(u_grid[-1] - u_grid[0])
        du = u_span / max(Nu - 1, 1)

        use_ode = self.kinetic_network is not None
        if use_ode and K != 3:
            raise ValueError(f"kinetic_network={self.kinetic_network!r} requires n_components=3, got {K}.")

        global_scale = max(float(np.mean(np.abs(Y_u))), 1e-9)
        Y_scaled = Y_u / global_scale
        sig_scaled = np.maximum(sig_u / global_scale, 1e-6)

        Y_t = torch.tensor(Y_scaled, dtype=torch.float64, device=dev)
        w_t = torch.tensor(1.0 / sig_scaled, dtype=torch.float64, device=dev)
        w_fit = w_t / torch.clamp(torch.sqrt(torch.mean(w_t ** 2)), min=1e-12)

        t_min, t_max = float(t_np.min()), float(t_np.max())
        t_span = max(t_max - t_min, 1e-9)
        t_norm_t = torch.tensor((t_np - t_min) / t_span, dtype=torch.float64, device=dev)

        S0, C0 = self._init_basis(Y_scaled, K)

        def _inv_softplus(x: np.ndarray) -> np.ndarray:
            return np.log(np.expm1(np.maximum(x, 1e-6)) + 1e-8)

        S_raw = torch.tensor(np.ascontiguousarray(_inv_softplus(S0)), dtype=torch.float64, device=dev, requires_grad=True)
        C_raw = torch.tensor(
            np.ascontiguousarray(np.log(np.maximum(C0, 1e-5)) if self.closure else _inv_softplus(C0)),
            dtype=torch.float64,
            device=dev,
            requires_grad=not (use_ode and self.hard_kinetics),
        )
        d_raw = torch.zeros((T, K), dtype=torch.float64, device=dev, requires_grad=True)
        if self.enable_broadening:
            # Initialize broadening proportionally to inverse frame peak sharpness (avoid flat zero-gradient trap)
            sharp = np.max(np.maximum(Y_scaled, 1e-9), axis=1) / np.maximum(np.median(np.maximum(Y_scaled, 1e-9), axis=1), 1e-6)
            sh_inv = 1.0 - (sharp - sharp.min()) / max(sharp.max() - sharp.min(), 1e-9)
            b_init_frac = np.clip(0.05 + 0.35 * sh_inv[:, None], 0.02, 0.85)
            b_init_logit = np.log(b_init_frac / (1.0 - b_init_frac))
            b_raw0 = np.broadcast_to(b_init_logit, (T, K)).copy()
            b_raw = torch.tensor(b_raw0, dtype=torch.float64, device=dev, requires_grad=True)
        else:
            b_raw = torch.full((T, K), -4.0, dtype=torch.float64, device=dev, requires_grad=False)
        alpha_raw = torch.tensor(
            _inv_softplus(np.ones(K, dtype=np.float64)),
            dtype=torch.float64,
            device=dev,
            requires_grad=self.closure,
        )

        params: list[torch.Tensor] = [S_raw, d_raw]
        if not (use_ode and self.hard_kinetics):
            params.append(C_raw)
        if self.enable_broadening:
            params.append(b_raw)
        if self.closure:
            params.append(alpha_raw)

        rates_raw: torch.Tensor | None = None
        if use_ode:
            n_rates = 3 if self.kinetic_network.lower() == "reversible_abc" else 2
            # Initialize softplus ~ [3.0, 1.5] in normalized time
            init_r = np.array([3.0, 0.5, 1.5] if n_rates == 3 else [3.0, 1.5], dtype=np.float64)
            rates_raw = torch.tensor(_inv_softplus(init_r), dtype=torch.float64, device=dev, requires_grad=True)
            params.append(rates_raw)

        delta_max = float(np.log(1.0 + self.max_strain))
        b_max = float(self.max_broadening_bins)

        def _decode():
            S = F.softplus(S_raw) + 1e-9
            S_norm = S / torch.clamp(torch.mean(S, dim=1, keepdim=True), min=1e-12)

            C_ode = None
            if use_ode and rates_raw is not None:
                rates = F.softplus(rates_raw) + 1e-4
                C_ode = solve_kinetic_ode_network(t_norm_t, self.kinetic_network, rates)

            if use_ode and self.hard_kinetics and C_ode is not None:
                C = C_ode
            elif self.closure:
                C = F.softmax(C_raw, dim=1)
            else:
                C = F.softplus(C_raw)

            phase_alpha = F.softplus(alpha_raw) + 1e-6 if self.closure else torch.ones(K, dtype=torch.float64, device=dev)

            delta_b = delta_max * torch.tanh(d_raw)
            w_c = C.detach() ** 2
            delta = delta_b - torch.sum(w_c * delta_b, dim=0, keepdim=True) / torch.clamp(
                torch.sum(w_c, dim=0, keepdim=True), min=1e-8
            )

            if self.enable_broadening:
                # Smooth non-negative broadening kernel width in ln(q) bins (L2 prior anchors sharpest state near 0)
                sigma_bins = b_max * torch.sigmoid(b_raw)
            else:
                sigma_bins = torch.zeros((T, K), dtype=torch.float64, device=dev)

            return S_norm, C, C_ode, phase_alpha, delta, sigma_bins

        def _forward(S_norm, C, phase_alpha, delta, sigma_bins):
            if self.enable_broadening:
                B_S = _blur_spectra_fft_1d(S_norm, sigma_bins, pad_bins=self.pad_bins)
                W_S = _warp_3d_spectra(B_S, delta, u_span)
            else:
                W_S = _warp_spectra_1d(S_norm, delta, u_span)
            return torch.sum((C * phase_alpha[None, :])[:, :, None] * W_S, dim=1)

        loss_history: list[float] = []

        def _loss():
            S_norm, C, C_ode, phase_alpha, delta, sigma_bins = _decode()
            pred = _forward(S_norm, C, phase_alpha, delta, sigma_bins)
            data_loss = torch.mean(((pred - Y_t) * w_fit) ** 2)

            d2_S = S_norm[:, 2:] - 2.0 * S_norm[:, 1:-1] + S_norm[:, :-2]
            reg_S = self.spec_smooth_weight * torch.mean(d2_S ** 2)

            if T >= 3:
                d2_d = delta[2:, :] - 2.0 * delta[1:-1, :] + delta[:-2, :]
                reg_d = self.strain_smooth_weight * torch.mean((d2_d / max(delta_max, 1e-6)) ** 2)
                d2_C = C[2:, :] - 2.0 * C[1:-1, :] + C[:-2, :]
                reg_C = 0.0 if (use_ode and self.hard_kinetics) else self.conc_smooth_weight * torch.mean(d2_C ** 2)
            else:
                reg_d = 0.0
                reg_C = 0.0

            reg_b = 0.0
            if self.enable_broadening:
                if T >= 3:
                    d2_b = sigma_bins[2:, :] - 2.0 * sigma_bins[1:-1, :] + sigma_bins[:-2, :]
                    reg_b = self.broadening_smooth_weight * torch.mean((d2_b / max(b_max, 1e-6)) ** 2)
                reg_b = reg_b + self.broadening_l2_weight * torch.mean((sigma_bins / max(b_max, 1e-6)) ** 2)

            reg_ode = 0.0
            if use_ode and (not self.hard_kinetics) and C_ode is not None:
                reg_ode = self.kinetic_weight * torch.mean((C - C_ode) ** 2)

            return data_loss + reg_S + reg_d + reg_C + reg_b + reg_ode

        # Stage 0: Rigid warmup (freeze shift & broadening)
        if self.n_warmup_rigid > 0:
            d_raw.requires_grad_(False)
            if self.enable_broadening:
                b_raw.requires_grad_(False)
            warm_p = [p for p in params if p.requires_grad]
            opt_w = torch.optim.Adam(warm_p, lr=self.lr)
            for _ in range(self.n_warmup_rigid):
                opt_w.zero_grad()
                l = _loss()
                l.backward()
                opt_w.step()
                loss_history.append(float(l.detach().cpu().item()))
            d_raw.requires_grad_(True)
            if self.enable_broadening:
                b_raw.requires_grad_(True)

        # Stage 1: Joint Adam optimization
        if self.n_adam > 0:
            opt_a = torch.optim.Adam(params, lr=self.lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=self.n_adam, eta_min=self.lr * 0.05)
            for _ in range(self.n_adam):
                opt_a.zero_grad()
                l = _loss()
                l.backward()
                opt_a.step()
                sched.step()
                loss_history.append(float(l.detach().cpu().item()))

        # Stage 2: L-BFGS polish
        if self.n_lbfgs > 0:
            opt_lb = torch.optim.LBFGS(params, lr=1.0, max_iter=self.n_lbfgs, line_search_fn="strong_wolfe")

            def _closure():
                opt_lb.zero_grad()
                l = _loss()
                l.backward()
                loss_history.append(float(l.detach().cpu().item()))
                return l

            opt_lb.step(_closure)

        with torch.no_grad():
            S_norm, C, C_ode, phase_alpha, delta, sigma_bins = _decode()
            pred_t = _forward(S_norm, C, phase_alpha, delta, sigma_bins)

            S_u_np = (S_norm * phase_alpha[:, None]).cpu().numpy() * global_scale
            C_np = C.cpu().numpy()
            delta_np = delta.cpu().numpy()
            sig_u_np = sigma_bins.cpu().numpy() * du
            fwhm_rel_pct = 2.35482 * sig_u_np * 100.0

            # Reference strain at t=0 over populated frames
            for k in range(K):
                pop = np.where(C_np[:, k] >= 0.20)[0]
                if pop.size >= 3:
                    if pop[0] > 0:
                        fit_idx = pop[: min(pop.size, 6)]
                        sl, ic = np.polyfit(t_np[fit_idx], delta_np[fit_idx, k], 1)
                        delta_np[: int(pop[0]), k] = sl * t_np[: int(pop[0])] + ic
                    delta_np[:, k] = delta_np[:, k] - delta_np[0, k]
                else:
                    delta_np[:, k] = delta_np[:, k] - delta_np[int(np.argmax(C_np[:, k])), k]
            eps_np = np.expm1(delta_np)

            recon_u_np = pred_t.cpu().numpy() * global_scale
            q_u = np.exp(u_grid)
            S_q_np = np.vstack([np.interp(q_np, q_u, S_u_np[k]) for k in range(K)])
            recon_q_np = np.vstack([np.interp(q_np, q_u, recon_u_np[t]) for t in range(T)])

            ss_res = float(np.sum((Y_u - recon_u_np) ** 2))
            ss_tot = float(np.sum((Y_u - np.mean(Y_u)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
            chi2 = float(np.sum(((Y_u - recon_u_np) / sig_u) ** 2))
            n_dof_p = K * Nu + T * K * (2 + int(self.enable_broadening))
            chi2_red = chi2 / max(T * Nu - n_dof_p, 1)

            kin_out: dict[str, Any] | None = None
            if use_ode and rates_raw is not None:
                r_phys = ((F.softplus(rates_raw) + 1e-4).cpu().numpy() / t_span).tolist()
                if self.kinetic_network.lower() == "reversible_abc":
                    kin_out = {"k1": r_phys[0], "km1": r_phys[1], "k2": r_phys[2], "fitted_curve": C_ode.cpu().numpy()}
                else:
                    kin_out = {"k1": r_phys[0], "k2": r_phys[1], "fitted_curve": C_ode.cpu().numpy()}

        return ScaleSpaceMCRResult(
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
            broadening_sigma_u=sig_u_np,
            broadening_fwhm_rel_pct=fwhm_rel_pct,
            t_coords=t_np,
            r2=r2,
            chi2_red=chi2_red,
            kinetic_network=self.kinetic_network,
            kinetic_params=kin_out,
            loss_history=loss_history,
            device=str(dev),
            metadata={"enable_broadening": self.enable_broadening, "hard_kinetics": self.hard_kinetics},
        )
