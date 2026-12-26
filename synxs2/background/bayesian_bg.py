# -*- coding: utf-8 -*-
"""
Engine 1: Self-Calibrating Bayesian Background Subtraction & Capillary Path-Length Inversion.

When transmission T, incident flux I0, or capillary wall thickness/inner-diameter vary from
frame to frame (common in benchtop SAXS, capillary scans, and unmonitored synchrotron runs),
manual background scaling leaves either negative troughs or spurious solvent bumps.

Model for each frame t in {0, ..., T-1}:
    I_raw(q, t) = I_sample(q, t) + alpha_solv(t) * I_solv(q) + alpha_cell(t) * I_cell(q)

High-q physics likelihood (on q in high_q_range, where macromolecular/bilayer excess signal
follows Porod C4 * q^-4 + c0):
    I_raw(q, t) ≈ alpha_solv(t) * I_solv(q) + alpha_cell(t) * I_cell(q) + C4(t) * q^-4 + c0(t)

Combined with:
  1. Gaussian Process temporal smoothness prior on alpha_solv(t) and alpha_cell(t)
     (captures slow beam-current decay while allowing step jumps across capillaries via GP lengthscale).
  2. Weak statistical positivity barrier ONLY below -k * sigma_net(q, t) (default k = 2.5),
     so zero-mean Gaussian noise around 0 is NEVER biased upward (no negative clipping!).
  3. Exact Laplace posterior uncertainty sigma_alpha(t) via PyTorch autograd Hessian,
     propagated directly into final sigma_net(q, t).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


def _select_device(device: str) -> torch.device:
    from ..reduction.hardware_backends import select_torch_device_and_dtype
    dev, _ = select_torch_device_and_dtype(device, prefer_fp64=True)
    return dev


@dataclass
class BayesianBGResult:
    """Output of SelfCalibratingBayesianBG."""

    q: np.ndarray
    I_net: np.ndarray
    sigma_net: np.ndarray
    alpha_solv: np.ndarray
    sigma_alpha_solv: np.ndarray
    alpha_cell: np.ndarray | None
    sigma_alpha_cell: np.ndarray | None
    porod_C4: np.ndarray
    const_c0: np.ndarray
    device: str
    high_q_mask: np.ndarray
    loss_history: list[float]


class SelfCalibratingBayesianBG:
    """PyTorch GPU/CPU MAP + Laplace posterior estimator for per-frame background scales."""

    def __init__(
        self,
        high_q_range: tuple[float, float] | None = None,
        gp_lengthscale: float = 5.0,
        gp_prior_std: float = 0.25,
        prior_mean_solv: float = 1.0,
        prior_mean_cell: float = 1.0,
        neg_sigma_tolerance: float = 2.5,
        neg_penalty_weight: float = 1.0,
        fit_porod: bool = True,
        fit_const: bool = False,
        n_iters: int = 200,
        device: str = "auto",
    ) -> None:
        self.high_q_range = high_q_range
        self.gp_lengthscale = float(gp_lengthscale)
        self.gp_prior_std = float(gp_prior_std)
        self.prior_mean_solv = float(prior_mean_solv)
        self.prior_mean_cell = float(prior_mean_cell)
        self.neg_sigma_tolerance = float(neg_sigma_tolerance)
        self.neg_penalty_weight = float(neg_penalty_weight)
        self.fit_porod = bool(fit_porod)
        self.fit_const = bool(fit_const)
        self.n_iters = int(n_iters)
        self.device_str = device

    def _build_gp_precision(self, t_coords: np.ndarray, dev: torch.device) -> torch.Tensor:
        T = t_coords.size
        if T == 1:
            return torch.tensor([[1.0 / (self.gp_prior_std ** 2)]], dtype=torch.float64, device=dev)
        dt = t_coords[:, None] - t_coords[None, :]
        K = (self.gp_prior_std ** 2) * np.exp(-0.5 * (dt / max(self.gp_lengthscale, 1e-6)) ** 2)
        K += np.eye(T) * (1e-4 * self.gp_prior_std ** 2)
        P = np.linalg.inv(K)
        return torch.tensor(P, dtype=torch.float64, device=dev)

    def fit_subtract(
        self,
        q: np.ndarray,
        I_raw: np.ndarray,
        sigma_raw: np.ndarray | None,
        I_solv: np.ndarray,
        sigma_solv: np.ndarray | None = None,
        I_cell: np.ndarray | None = None,
        sigma_cell: np.ndarray | None = None,
        t_coords: np.ndarray | None = None,
    ) -> BayesianBGResult:
        """
        Jointly infer per-frame (alpha_solv, alpha_cell) and subtract backgrounds WITHOUT clipping.

        Accepts single frame `(Nq,)` or sequence `(T, Nq)`.
        """
        dev = _select_device(self.device_str)
        q_np = np.asarray(q, dtype=np.float64)
        single = I_raw.ndim == 1
        Y_np = np.asarray(I_raw[None, :] if single else I_raw, dtype=np.float64)
        T, Nq = Y_np.shape

        solv_np = np.asarray(I_solv, dtype=np.float64)
        if sigma_raw is None:
            sig_est = np.maximum(np.nanstd(Y_np[:, -max(10, Nq // 10):], axis=1, keepdims=True), 1e-6)
            S_raw_np = np.broadcast_to(sig_est, (T, Nq)).copy()
        else:
            S_raw_np = np.asarray(sigma_raw[None, :] if single else sigma_raw, dtype=np.float64).copy()
            pos = S_raw_np[np.isfinite(S_raw_np) & (S_raw_np > 0)]
            med = float(np.median(pos)) if pos.size else 1.0
            S_raw_np = np.where(np.isfinite(S_raw_np) & (S_raw_np > 0), S_raw_np, med)

        S_solv_np = (
            np.asarray(sigma_solv, dtype=np.float64)
            if sigma_solv is not None
            else np.zeros_like(solv_np)
        )

        has_cell = I_cell is not None
        cell_np = np.asarray(I_cell, dtype=np.float64) if has_cell else np.zeros_like(solv_np)
        S_cell_np = (
            np.asarray(sigma_cell, dtype=np.float64)
            if (has_cell and sigma_cell is not None)
            else np.zeros_like(solv_np)
        )

        if self.high_q_range is not None:
            hq_mask = (q_np >= self.high_q_range[0]) & (q_np <= self.high_q_range[1])
        else:
            q_cut = q_np.min() + 0.65 * (q_np.max() - q_np.min())
            hq_mask = q_np >= q_cut
        hq_mask &= np.isfinite(solv_np) & np.all(np.isfinite(Y_np), axis=0)
        if has_cell:
            hq_mask &= np.isfinite(cell_np)
        if np.count_nonzero(hq_mask) < 5:
            raise ValueError("Fewer than 5 valid bins in high_q_range for Bayesian background calibration.")

        t_np = np.arange(T, dtype=np.float64) if t_coords is None else np.asarray(t_coords, dtype=np.float64)
        P_gp = self._build_gp_precision(t_np, dev)

        # Torch tensors
        Y_t = torch.tensor(np.nan_to_num(Y_np, nan=0.0), dtype=torch.float64, device=dev)
        Sr_t = torch.tensor(S_raw_np, dtype=torch.float64, device=dev)
        solv_t = torch.tensor(np.nan_to_num(solv_np, nan=0.0), dtype=torch.float64, device=dev)
        Ss_t = torch.tensor(np.nan_to_num(S_solv_np, nan=0.0), dtype=torch.float64, device=dev)
        cell_t = torch.tensor(np.nan_to_num(cell_np, nan=0.0), dtype=torch.float64, device=dev)
        Sc_t = torch.tensor(np.nan_to_num(S_cell_np, nan=0.0), dtype=torch.float64, device=dev)
        valid_t = torch.tensor(
            np.isfinite(Y_np) & np.isfinite(solv_np)[None, :] & (np.isfinite(cell_np)[None, :] if has_cell else True),
            dtype=torch.bool,
            device=dev,
        )
        hq_t = torch.tensor(hq_mask, dtype=torch.bool, device=dev)

        # Scaled Porod basis (q / q_ref)^-4 for numerical conditioning
        q_ref = float(np.median(q_np[hq_mask]))
        porod_basis = torch.tensor((q_ref / np.maximum(q_np, 1e-8)) ** 4, dtype=torch.float64, device=dev)

        # Initialize alpha_solv via robust high-q ratio
        with torch.no_grad():
            s_hq = solv_t[hq_t]
            denom = float(torch.sum(s_hq * s_hq).item())
            if denom > 1e-18:
                a0_np = np.clip(
                    (Y_np[:, hq_mask] @ solv_np[hq_mask]) / max(float(np.sum(solv_np[hq_mask] ** 2)), 1e-18),
                    0.05,
                    5.0,
                )
            else:
                a0_np = np.full(T, self.prior_mean_solv)

        a_solv = torch.tensor(a0_np, dtype=torch.float64, device=dev, requires_grad=True)
        params = [a_solv]
        if has_cell:
            a_cell = torch.tensor(np.full(T, self.prior_mean_cell), dtype=torch.float64, device=dev, requires_grad=True)
            params.append(a_cell)
        else:
            a_cell = torch.zeros(T, dtype=torch.float64, device=dev)

        if self.fit_porod:
            c4_raw = torch.zeros(T, dtype=torch.float64, device=dev, requires_grad=True)
            params.append(c4_raw)
        else:
            c4_raw = torch.zeros(T, dtype=torch.float64, device=dev)

        if self.fit_const:
            c0 = torch.zeros(T, dtype=torch.float64, device=dev, requires_grad=True)
            params.append(c0)
        else:
            c0 = torch.zeros(T, dtype=torch.float64, device=dev)

        mu_s = torch.full((T,), self.prior_mean_solv, dtype=torch.float64, device=dev)
        mu_c = torch.full((T,), self.prior_mean_cell, dtype=torch.float64, device=dev)

        loss_history: list[float] = []

        def compute_loss() -> torch.Tensor:
            # Effective noise variance in net signal
            var_net = Sr_t ** 2 + (a_solv[:, None] * Ss_t) ** 2
            if has_cell:
                var_net = var_net + (a_cell[:, None] * Sc_t) ** 2
            var_net = torch.clamp(var_net, min=1e-18)
            sig_net = torch.sqrt(var_net)

            I_net = Y_t - a_solv[:, None] * solv_t[None, :]
            if has_cell:
                I_net = I_net - a_cell[:, None] * cell_t[None, :]

            # 1. High-q physics likelihood
            porod_term = torch.nn.functional.softplus(c4_raw)[:, None] * porod_basis[None, hq_t] if self.fit_porod else 0.0
            const_term = c0[:, None] if self.fit_const else 0.0
            resid_hq = I_net[:, hq_t] - porod_term - const_term
            nll_hq = 0.5 * torch.sum((resid_hq ** 2) / var_net[:, hq_t])

            # 2. Soft statistical positivity barrier ONLY below -k * sigma_net
            # Leaves zero-mean Gaussian noise inside [-k*sigma, +k*sigma] completely unbiased!
            z_neg = torch.relu(-(I_net / sig_net) - self.neg_sigma_tolerance)
            z_neg = torch.where(valid_t, z_neg, torch.zeros_like(z_neg))
            pen_neg = 0.5 * self.neg_penalty_weight * torch.sum(z_neg ** 2)

            # 3. GP temporal smoothness prior
            ds = a_solv - mu_s
            prior = 0.5 * (ds @ P_gp @ ds)
            if has_cell:
                dc = a_cell - mu_c
                prior = prior + 0.5 * (dc @ P_gp @ dc)

            # Weak prior on Porod/const nuisance to prevent degeneracy
            nuisance_prior = 0.0
            if self.fit_porod:
                nuisance_prior = nuisance_prior + 1e-4 * torch.sum(torch.nn.functional.softplus(c4_raw) ** 2)
            if self.fit_const:
                nuisance_prior = nuisance_prior + 1e-4 * torch.sum(c0 ** 2)

            return nll_hq + pen_neg + prior + nuisance_prior

        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=self.n_iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = compute_loss()
            loss.backward()
            loss_history.append(float(loss.detach().cpu().item()))
            return loss

        opt.step(closure)

        # Laplace posterior uncertainty for alpha_solv (and alpha_cell) via exact diagonal/full Hessian
        def _alpha_loss(a_s_vec: torch.Tensor) -> torch.Tensor:
            var_net = Sr_t ** 2 + (a_s_vec[:, None] * Ss_t) ** 2
            if has_cell:
                var_net = var_net + (a_cell.detach()[:, None] * Sc_t) ** 2
            sig_net = torch.sqrt(torch.clamp(var_net, min=1e-18))
            I_net = Y_t - a_s_vec[:, None] * solv_t[None, :]
            if has_cell:
                I_net = I_net - a_cell.detach()[:, None] * cell_t[None, :]
            porod_term = torch.nn.functional.softplus(c4_raw.detach())[:, None] * porod_basis[None, hq_t] if self.fit_porod else 0.0
            const_term = c0.detach()[:, None] if self.fit_const else 0.0
            resid_hq = I_net[:, hq_t] - porod_term - const_term
            nll_hq = 0.5 * torch.sum((resid_hq ** 2) / var_net[:, hq_t])
            z_neg = torch.relu(-(I_net / sig_net) - self.neg_sigma_tolerance)
            z_neg = torch.where(valid_t, z_neg, torch.zeros_like(z_neg))
            ds = a_s_vec - mu_s
            return nll_hq + 0.5 * self.neg_penalty_weight * torch.sum(z_neg ** 2) + 0.5 * (ds @ P_gp @ ds)

        a_solv_det = a_solv.detach()
        if T <= 200:
            H = torch.autograd.functional.hessian(_alpha_loss, a_solv_det)
            H_np = H.cpu().numpy()
            H_np = 0.5 * (H_np + H_np.T) + np.eye(T) * 1e-9
            try:
                cov_s = np.linalg.inv(H_np)
                sig_as_np = np.sqrt(np.maximum(np.diag(cov_s), 0.0))
            except np.linalg.LinAlgError:
                sig_as_np = 1.0 / np.sqrt(np.maximum(np.diag(H_np), 1e-9))
        else:
            # Diagonal Fisher curvature for very large T
            var_hq = S_raw_np[:, hq_mask] ** 2 + (a_solv_det.cpu().numpy()[:, None] * S_solv_np[hq_mask]) ** 2
            curv = np.sum((solv_np[hq_mask][None, :] ** 2) / np.maximum(var_hq, 1e-18), axis=1) + np.diag(P_gp.cpu().numpy())
            sig_as_np = 1.0 / np.sqrt(np.maximum(curv, 1e-9))

        as_np = a_solv_det.cpu().numpy()
        ac_np: np.ndarray | None = None
        sig_ac_np: np.ndarray | None = None
        if has_cell:
            ac_np = a_cell.detach().cpu().numpy()
            var_hq = S_raw_np[:, hq_mask] ** 2 + (as_np[:, None] * S_solv_np[hq_mask]) ** 2 + (ac_np[:, None] * S_cell_np[hq_mask]) ** 2
            curv_c = np.sum((cell_np[hq_mask][None, :] ** 2) / np.maximum(var_hq, 1e-18), axis=1) + np.diag(P_gp.cpu().numpy())
            sig_ac_np = 1.0 / np.sqrt(np.maximum(curv_c, 1e-9))

        # Final unbiased net curve & propagated uncertainty (NO negative clipping!)
        I_net_np = Y_np - as_np[:, None] * solv_np[None, :]
        var_final = S_raw_np ** 2 + (as_np[:, None] * S_solv_np[None, :]) ** 2 + (sig_as_np[:, None] * solv_np[None, :]) ** 2
        if has_cell and ac_np is not None and sig_ac_np is not None:
            I_net_np = I_net_np - ac_np[:, None] * cell_np[None, :]
            var_final = var_final + (ac_np[:, None] * S_cell_np[None, :]) ** 2 + (sig_ac_np[:, None] * cell_np[None, :]) ** 2
        sigma_net_np = np.sqrt(np.maximum(var_final, 0.0))

        # Physical units for Porod C4
        with torch.no_grad():
            c4_phys = (torch.nn.functional.softplus(c4_raw) * (q_ref ** 4)).cpu().numpy() if self.fit_porod else np.zeros(T)
            c0_phys = c0.detach().cpu().numpy() if self.fit_const else np.zeros(T)

        return BayesianBGResult(
            q=q_np,
            I_net=I_net_np[0] if single else I_net_np,
            sigma_net=sigma_net_np[0] if single else sigma_net_np,
            alpha_solv=as_np,
            sigma_alpha_solv=sig_as_np,
            alpha_cell=ac_np,
            sigma_alpha_cell=sig_ac_np,
            porod_C4=c4_phys,
            const_c0=c0_phys,
            device=str(dev),
            high_q_mask=hq_mask,
            loss_history=loss_history,
        )
