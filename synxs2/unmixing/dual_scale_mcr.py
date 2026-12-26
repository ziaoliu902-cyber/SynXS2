# -*- coding: utf-8 -*-
"""
Dual-Scale Williamson-Hall + Amorphous-Halo Physical Blind Unmixing
(`synxs2.unmixing.dual_scale_mcr`).

Separates operando scattering sequences undergoing simultaneous:
  1. **Per-frame flat incoherent / fluorescence baseline** ``b_t >= 0`` (absorbs
     sudden remelt/thickness jumps such as DESY P07 ``dkf415`` Frame 10).
  2. **Low-frequency diffuse amorphous halo** ``C_{t,halo} * S_halo(q)`` represented
     by bandwidth-limited control knots smoothed by a wide Gaussian kernel so it can
     cleanly capture metallic-glass / solvent halos without stealing sharp Bragg peaks.
  3. **Dual-domain physical broadening + isotropic strain** on crystalline pure phases:
       - Linear-``q`` Scherrer coherent-size Gaussian broadening ``sigma_q(t, k)``
       - Log-``q`` proportional microstrain Gaussian broadening ``sigma_u(t, k)``
       - Log-``q`` isotropic lattice-strain warp ``delta(t, k) = ln(1 + eps(t, k))``

Forward model:
    I_hat(t, q) = b_t + C_{t,halo} * S_halo(q)
                + sum_k alpha_k * C_{t,k} * T_{u->q}[ W_{delta_{t,k}}[ B^{(u)}_{sigma_u}[ T_{q->u}[ B^{(q)}_{sigma_q}[ S_k(q) ] ] ] ] ]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.optimize import curve_fit

from .scale_space_mcr import _blur_spectra_fft_1d, _warp_3d_spectra
from .warped_mcr import _select_device


@dataclass
class DualScaleMCRResult:
    """Result from dual-scale (size + microstrain) amorphous+crystalline blind unmixing."""

    q: np.ndarray
    I_obs_q: np.ndarray
    I_recon_q: np.ndarray
    crystalline_S_q: np.ndarray            # (K, Nq)
    amorphous_halo_q: np.ndarray | None    # (Nq,)
    baseline_b: np.ndarray                 # (T,)
    cryst_concentrations: np.ndarray       # (T, K)
    halo_concentration: np.ndarray | None  # (T,)
    amorphous_fraction: np.ndarray | None  # (T,) area ratio halo / (halo + cryst)
    strain_eps: np.ndarray                 # (T, K)
    size_fwhm_q: np.ndarray                # (T, K) linear-q broadening FWHM (A^-1)
    microstrain_fwhm_rel_pct: np.ndarray   # (T, K) proportional FWHM (%)
    blind_dominant_fwhm_q: np.ndarray      # (T,) full-spectrum dominant peak FWHM (A^-1)
    t_coords: np.ndarray
    r2: float
    chi2_red: float
    loss_history: list[float]
    device: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "r2": round(self.r2, 5),
            "chi2_red": round(self.chi2_red, 4),
            "device": self.device,
            "n_cryst_components": int(self.crystalline_S_q.shape[0]),
            "include_amorphous_halo": self.amorphous_halo_q is not None,
            "max_size_fwhm_q": round(float(np.max(self.size_fwhm_q)), 5),
            "max_microstrain_fwhm_rel_pct": round(float(np.max(self.microstrain_fwhm_rel_pct)), 4),
            "max_abs_strain_pct": round(float(np.max(np.abs(self.strain_eps))) * 100.0, 4),
            "baseline_range": [round(float(np.min(self.baseline_b)), 4), round(float(np.max(self.baseline_b)), 4)],
            "amorphous_fraction_range": (
                [round(float(np.min(self.amorphous_fraction)), 4), round(float(np.max(self.amorphous_fraction)), 4)]
                if self.amorphous_fraction is not None
                else None
            ),
        }


def _resample_1d_batched(Y: torch.Tensor, target_x_norm: torch.Tensor) -> torch.Tensor:
    """
    Differentiable 1D resampling along the last axis using precomputed normalized coordinates
    ``target_x_norm`` in ``[-1, 1]`` of shape ``(N_out,)``. Supports ``(B, N_in)`` or ``(T, K, N_in)``.
    """
    orig_shape = Y.shape
    N_in = orig_shape[-1]
    N_out = target_x_norm.shape[0]
    B = int(np.prod(orig_shape[:-1]))
    inp = Y.reshape(B, 1, 1, N_in)
    gx = target_x_norm[None, None, :].expand(B, 1, N_out)
    gy = torch.zeros_like(gx)
    grid = torch.stack([gx, gy], dim=-1)
    out = F.grid_sample(inp, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out[:, 0, 0, :].reshape(*orig_shape[:-1], N_out)


def _blur_3d_per_frame_fft(
    Y_TK: torch.Tensor,
    sigma_bins: torch.Tensor,
    pad_bins: int = 32,
) -> torch.Tensor:
    """Apply per-(frame, component) differentiable FFT Gaussian blur to ``Y_TK`` ``(T, K, N)``."""
    T, K, N = Y_TK.shape
    p = min(int(pad_bins), max(N // 2, 1))
    Y_pad = F.pad(Y_TK.reshape(T * K, 1, N), (p, p), mode="reflect")[:, 0, :].reshape(T, K, N + 2 * p)
    Np = N + 2 * p
    freqs = torch.fft.rfftfreq(Np, device=Y_TK.device, dtype=Y_TK.dtype)
    omega2 = (2.0 * np.pi * freqs) ** 2
    Y_fft = torch.fft.rfft(Y_pad, dim=2)
    mult = torch.exp(-0.5 * (sigma_bins[:, :, None] ** 2) * omega2[None, None, :])
    out_pad = torch.fft.irfft(Y_fft * mult, n=Np, dim=2)
    return torch.clamp(out_pad[:, :, p: p + N], min=0.0)


def _measure_dominant_peak_fwhm(q: np.ndarray, y: np.ndarray, q_peak: float, hw: float = 0.14) -> float:
    """Measure local Gaussian-plus-linear-baseline FWHM around ``q_peak``."""
    m = (q >= q_peak - hw) & (q <= q_peak + hw) & np.isfinite(y)
    qw, yw = q[m], y[m]
    if qw.size < 8:
        return float("nan")
    b0 = float(np.percentile(yw, 10))
    amp0 = max(float(np.max(yw) - b0), 1e-6)
    mu0 = float(qw[int(np.argmax(yw))])

    def _g(x, a, mu, sig, c0, c1):
        return a * np.exp(-0.5 * ((x - mu) / np.maximum(np.abs(sig), 1e-4)) ** 2) + c0 + c1 * x

    try:
        popt, _ = curve_fit(_g, qw, yw, p0=[amp0, mu0, 0.03, b0, 0.0], maxfev=2500)
        return float(abs(popt[2]) * 2.35482)
    except Exception:
        # Fallback: linear-interpolation half-maximum width
        half = b0 + 0.5 * amp0
        above = np.where(yw >= half)[0]
        if above.size >= 2:
            return float(qw[above[-1]] - qw[above[0]])
        return float("nan")


class DualScalePhysicalMCR:
    """
    Dual-scale (linear-``q`` Scherrer size + log-``q`` microstrain) differentiable MCR
    with bandwidth-limited amorphous-halo separation and per-frame flat baseline.
    """

    def __init__(
        self,
        n_cryst_components: int = 1,
        include_amorphous_halo: bool = True,
        include_baseline: bool = True,
        n_halo_knots: int = 12,
        halo_smooth_sigma_bins: float | None = None,
        max_strain: float = 0.04,
        max_size_bins: float = 16.0,
        max_microstrain_bins: float = 8.0,
        pad_bins: int = 32,
        strain_smooth_weight: float = 2e-3,
        size_smooth_weight: float = 1.5e-3,
        microstrain_smooth_weight: float = 1.5e-3,
        broadening_l2_weight: float = 8e-5,
        spec_smooth_weight: float = 5e-5,
        conc_smooth_weight: float = 1e-4,
        n_warmup_rigid: int = 40,
        n_adam: int = 500,
        n_lbfgs: int = 120,
        lr: float = 0.03,
        device: str = "auto",
        seed: int = 42,
        *,
        missing_prior_weight: float = 0.1,
    ) -> None:
        self.n_cryst_components = int(n_cryst_components)
        self.include_amorphous_halo = bool(include_amorphous_halo)
        self.include_baseline = bool(include_baseline)
        self.n_halo_knots = max(int(n_halo_knots), 4)
        self.halo_smooth_sigma_bins = halo_smooth_sigma_bins
        self.max_strain = float(max_strain)
        self.max_size_bins = float(max_size_bins)
        self.max_microstrain_bins = float(max_microstrain_bins)
        self.pad_bins = int(pad_bins)
        self.strain_smooth_weight = float(strain_smooth_weight)
        self.size_smooth_weight = float(size_smooth_weight)
        self.microstrain_smooth_weight = float(microstrain_smooth_weight)
        self.broadening_l2_weight = float(broadening_l2_weight)
        self.spec_smooth_weight = float(spec_smooth_weight)
        self.conc_smooth_weight = float(conc_smooth_weight)
        self.n_warmup_rigid = int(n_warmup_rigid)
        self.n_adam = int(n_adam)
        self.n_lbfgs = int(n_lbfgs)
        self.lr = float(lr)
        self.device_str = device
        self.seed = int(seed)
        self.missing_prior_weight = float(missing_prior_weight)
        if not np.isfinite(self.missing_prior_weight) or self.missing_prior_weight < 0:
            raise ValueError("missing_prior_weight must be finite and nonnegative")

    def fit(
        self,
        q: np.ndarray,
        I_series: np.ndarray,
        sigma_series: np.ndarray | None = None,
        t_coords: np.ndarray | None = None,
        observed_mask: np.ndarray | None = None,
    ) -> DualScaleMCRResult:
        """Fit dual-scale size+microstrain + amorphous-halo blind unmixing model."""
        dev = _select_device(self.device_str)
        torch.manual_seed(self.seed)

        q_np = np.asarray(q, dtype=np.float64)
        Y_np = np.asarray(I_series, dtype=np.float64)
        if q_np.ndim != 1 or Y_np.ndim != 2 or Y_np.shape[1] != q_np.size:
            raise ValueError("Expected 1D q and 2D I_series of shape (T, len(q)).")
        pos_q = q_np > 0
        q_p = q_np[pos_q]
        Y_p = Y_np[:, pos_q]
        T, Nq = Y_p.shape
        prior = None
        if observed_mask is not None:
            mask = np.asarray(observed_mask, dtype=bool)
            if mask.shape != Y_np.shape:
                raise ValueError("Mask must match intensity matrix")
            mask = mask[:, pos_q]
            if not np.isfinite(Y_p[mask]).all():
                raise ValueError("Invalid observed intensity")
            if np.any(mask.sum(axis=1) < 2) or np.any(np.diff(q_p) <= 0):
                raise ValueError("Require ordered q and two observations per frame")
            if not np.allclose(q_p, np.linspace(q_p[0], q_p[-1], Nq), atol=1e-7):
                raise ValueError("Masked fits require a uniform q grid")
            # Estimate missing bins from observed frames only, in acquisition order.
            time = np.arange(T) if t_coords is None else np.asarray(t_coords)
            if time.shape != (T,) or not np.all(np.diff(time) > 0):
                raise ValueError("Require increasing time coordinates")
            for j, seen in enumerate(mask.T):
                if not seen.any():
                    raise ValueError("No training observation at a q bin")
                Y_p[:, j] = np.interp(time, time[seen], Y_p[seen, j])

        K = self.n_cryst_components
        t_np = np.arange(T, dtype=np.float64) if t_coords is None else np.asarray(t_coords, dtype=np.float64)

        # Uniform linear-q grid (required for exact linear-q FFT Scherrer broadening)
        q_lin = np.linspace(float(q_p.min()), float(q_p.max()), Nq, dtype=np.float64)
        dq = float((q_lin[-1] - q_lin[0]) / max(Nq - 1, 1))
        Y_lin = np.vstack([np.interp(q_lin, q_p, Y_p[t]) for t in range(T)])

        if sigma_series is not None:
            sig_p = np.asarray(sigma_series, dtype=np.float64)[:, pos_q]
            if observed_mask is not None:
                sig_p[~mask] = np.median(sig_p[mask])
            sig_lin = np.vstack([np.interp(q_lin, q_p, sig_p[t]) for t in range(T)])
            pos_s = sig_lin[np.isfinite(sig_lin) & (sig_lin > 0)]
            med_s = float(np.median(pos_s)) if pos_s.size else max(float(np.std(Y_lin)) * 0.01, 1e-6)
            sig_lin = np.where(np.isfinite(sig_lin) & (sig_lin > 0), sig_lin, med_s)
        else:
            sig_lin = np.full_like(Y_lin, max(float(np.std(Y_lin)) * 0.01, 1e-6))

        # Precompute fixed bidirectional differentiable coordinate maps q <-> u=ln(q)
        u_grid = np.linspace(float(np.log(q_lin[0])), float(np.log(q_lin[-1])), Nq, dtype=np.float64)
        u_span = float(u_grid[-1] - u_grid[0])
        du = u_span / max(Nq - 1, 1)
        q_at_u = np.exp(u_grid)
        gx_q_to_u = 2.0 * (q_at_u - q_lin[0]) / max(q_lin[-1] - q_lin[0], 1e-12) - 1.0
        gx_u_to_q = 2.0 * (np.log(q_lin) - u_grid[0]) / max(u_span, 1e-12) - 1.0
        grid_q2u = torch.tensor(np.clip(gx_q_to_u, -1.0, 1.0), dtype=torch.float64, device=dev)
        grid_u2q = torch.tensor(np.clip(gx_u_to_q, -1.0, 1.0), dtype=torch.float64, device=dev)

        global_scale = max(float(np.mean(np.abs(Y_lin))), 1e-9)
        Y_sc = Y_lin / global_scale
        sig_sc = np.maximum(sig_lin / global_scale, 1e-6)
        Y_t = torch.tensor(Y_sc, dtype=torch.float64, device=dev)
        w_t = torch.tensor(1.0 / sig_sc, dtype=torch.float64, device=dev)
        w_fit = w_t / torch.clamp(torch.sqrt(torch.mean(w_t ** 2)), min=1e-12)

        if observed_mask is not None:
            seen_t = torch.as_tensor(mask, device=dev)
            w_fit = w_fit * seen_t
            prior = (~seen_t).to(torch.float64)

        def _inv_softplus(x: np.ndarray) -> np.ndarray:
            return np.log(np.expm1(np.maximum(x, 1e-6)) + 1e-8)

        # Smart physical initialization
        b0 = np.maximum(np.percentile(Y_sc, 5, axis=1), 1e-4)
        Y_sub = np.maximum(Y_sc - b0[:, None], 0.0)
        p75 = np.percentile(Y_sub, 75, axis=1)
        p20 = np.percentile(Y_sub, 20, axis=1)
        prom = (np.max(Y_sub, axis=1) - p20) / np.maximum(p75 - p20, 1e-4)
        i_sharp = int(np.argmax(prom))
        i_broad = int(np.argmin(prom))

        # Crystalline pure spectra initialization (baseline-free sharp Bragg peaks)
        win_env = max(Nq // 10, 15)
        if K == 1:
            env = gaussian_filter1d(minimum_filter1d(Y_sub[i_sharp], size=win_env), sigma=max(win_env // 4, 3))
            S0 = np.maximum(Y_sub[i_sharp] - env, 1e-4)[None, :]
            C0 = np.clip((prom - prom.min()) / max(prom.max() - prom.min(), 1e-6), 0.15, 1.0)[:, None]
        else:
            from sklearn.decomposition import NMF
            nmf = NMF(n_components=K, init="nndsvda", max_iter=600, random_state=self.seed)
            C0 = np.maximum(nmf.fit_transform(np.maximum(Y_sub, 1e-6)), 1e-3)
            S0 = np.maximum(nmf.components_, 1e-4)
        s_scale = np.maximum(np.mean(S0, axis=1, keepdims=True), 1e-9)
        S0 = S0 / s_scale
        C0 = C0 * s_scale.T

        S_raw = torch.tensor(np.ascontiguousarray(_inv_softplus(S0)), dtype=torch.float64, device=dev, requires_grad=True)
        C_raw = torch.tensor(np.ascontiguousarray(_inv_softplus(C0)), dtype=torch.float64, device=dev, requires_grad=True)
        d_raw = torch.zeros((T, K), dtype=torch.float64, device=dev, requires_grad=True)

        # Inverse-sharpness initialization for BOTH size (q) and microstrain (u) broadening
        sh_inv = 1.0 - (prom - prom.min()) / max(prom.max() - prom.min(), 1e-9)
        init_frac = np.clip(0.06 + 0.38 * sh_inv[:, None], 0.03, 0.85)
        init_logit = np.log(init_frac / (1.0 - init_frac))
        sq_raw = torch.tensor(np.broadcast_to(init_logit, (T, K)).copy(), dtype=torch.float64, device=dev, requires_grad=True)
        su_raw = torch.tensor(np.broadcast_to(init_logit - 0.5, (T, K)).copy(), dtype=torch.float64, device=dev, requires_grad=True)

        params: list[torch.Tensor] = [S_raw, C_raw, d_raw, sq_raw, su_raw]

        # Per-frame flat baseline
        if self.include_baseline:
            b_raw = torch.tensor(np.ascontiguousarray(_inv_softplus(b0)), dtype=torch.float64, device=dev, requires_grad=True)
            params.append(b_raw)
        else:
            b_raw = None

        # Low-frequency bandwidth-limited amorphous halo
        halo_sig_bins = float(self.halo_smooth_sigma_bins) if self.halo_smooth_sigma_bins is not None else max(Nq / 18.0, 6.0)
        if self.include_amorphous_halo:
            broad_sm = gaussian_filter1d(Y_sub[i_broad], sigma=halo_sig_bins)
            knot_x = np.linspace(0, Nq - 1, self.n_halo_knots)
            h_knots0 = np.maximum(np.interp(knot_x, np.arange(Nq), broad_sm), 1e-4)
            h_scale0 = max(float(np.mean(h_knots0)), 1e-6)
            h_knots0 = h_knots0 / h_scale0
            c_halo0 = np.maximum(np.percentile(Y_sub, 35, axis=1), 1e-3)
            h_raw = torch.tensor(_inv_softplus(h_knots0), dtype=torch.float64, device=dev, requires_grad=True)
            ch_raw = torch.tensor(_inv_softplus(c_halo0), dtype=torch.float64, device=dev, requires_grad=True)
            params.extend([h_raw, ch_raw])
        else:
            h_raw, ch_raw = None, None

        delta_max = float(np.log(1.0 + self.max_strain))
        sq_max = float(self.max_size_bins)
        su_max = float(self.max_microstrain_bins)

        # Fixed Gaussian smoothing kernel in FFT domain for amorphous halo bandwidth restriction
        p_h = min(self.pad_bins, max(Nq // 2, 1))
        Np_h = Nq + 2 * p_h
        freqs_h = torch.fft.rfftfreq(Np_h, device=dev, dtype=torch.float64)
        halo_fft_mult = torch.exp(-0.5 * (halo_sig_bins ** 2) * ((2.0 * np.pi * freqs_h) ** 2))

        def _decode_halo() -> tuple[torch.Tensor | None, torch.Tensor | None]:
            if not self.include_amorphous_halo or h_raw is None or ch_raw is None:
                return None, None
            knots = F.softplus(h_raw) + 1e-9
            up = F.interpolate(knots[None, None, :], size=Nq, mode="linear", align_corners=True)[0, 0, :]
            up_pad = F.pad(up[None, None, :], (p_h, p_h), mode="reflect")[0, 0, :]
            sm_pad = torch.fft.irfft(torch.fft.rfft(up_pad) * halo_fft_mult, n=Np_h)
            S_h = torch.clamp(sm_pad[p_h: p_h + Nq], min=1e-9)
            S_h = S_h / torch.clamp(torch.mean(S_h), min=1e-12)
            C_h = F.softplus(ch_raw)
            return S_h, C_h

        def _decode():
            S = F.softplus(S_raw) + 1e-9
            S_norm = S / torch.clamp(torch.mean(S, dim=1, keepdim=True), min=1e-12)
            C = F.softplus(C_raw)
            delta_b = delta_max * torch.tanh(d_raw)
            w_c = C.detach() ** 2
            delta = delta_b - torch.sum(w_c * delta_b, dim=0, keepdim=True) / torch.clamp(
                torch.sum(w_c, dim=0, keepdim=True), min=1e-8
            )
            sig_q = sq_max * torch.sigmoid(sq_raw)
            sig_u = su_max * torch.sigmoid(su_raw)
            b_vec = F.softplus(b_raw) if (self.include_baseline and b_raw is not None) else torch.zeros(T, dtype=torch.float64, device=dev)
            S_h, C_h = _decode_halo()
            return S_norm, C, delta, sig_q, sig_u, b_vec, S_h, C_h

        def _forward(S_norm, C, delta, sig_q, sig_u, b_vec, S_h, C_h):
            # 1) Linear-q Scherrer coherent-size Gaussian broadening
            B_q = _blur_spectra_fft_1d(S_norm, sig_q, pad_bins=self.pad_bins)       # (T, K, Nq)
            # 2) Differentiable map q -> u = ln(q)
            B_u_in = _resample_1d_batched(B_q, grid_q2u)                           # (T, K, Nu)
            # 3) Log-q proportional microstrain Gaussian broadening
            B_u = _blur_3d_per_frame_fft(B_u_in, sig_u, pad_bins=self.pad_bins)    # (T, K, Nu)
            # 4) Log-q isotropic lattice strain shift
            W_u = _warp_3d_spectra(B_u, delta, u_span)                             # (T, K, Nu)
            # 5) Differentiable map u -> q
            W_q = _resample_1d_batched(W_u, grid_u2q)                              # (T, K, Nq)
            pred = torch.sum(C[:, :, None] * W_q, dim=1) + b_vec[:, None]
            if S_h is not None and C_h is not None:
                pred = pred + C_h[:, None] * S_h[None, :]
            return pred

        loss_history: list[float] = []

        def _loss():
            S_norm, C, delta, sig_q, sig_u, b_vec, S_h, C_h = _decode()
            pred = _forward(S_norm, C, delta, sig_q, sig_u, b_vec, S_h, C_h)
            data_loss = torch.mean(((pred - Y_t) * w_fit) ** 2)

            if prior is not None:
                # Weak temporal constraint on missing predictions only.
                data_loss = data_loss + self.missing_prior_weight * torch.mean(prior * (pred - Y_t)**2)
            d2_S = S_norm[:, 2:] - 2.0 * S_norm[:, 1:-1] + S_norm[:, :-2]
            reg_S = self.spec_smooth_weight * torch.mean(d2_S ** 2)

            if T >= 3:
                d2_d = delta[2:, :] - 2.0 * delta[1:-1, :] + delta[:-2, :]
                d2_sq = sig_q[2:, :] - 2.0 * sig_q[1:-1, :] + sig_q[:-2, :]
                d2_su = sig_u[2:, :] - 2.0 * sig_u[1:-1, :] + sig_u[:-2, :]
                d2_C = C[2:, :] - 2.0 * C[1:-1, :] + C[:-2, :]
                reg_t = (
                    self.strain_smooth_weight * torch.mean((d2_d / max(delta_max, 1e-6)) ** 2)
                    + self.size_smooth_weight * torch.mean((d2_sq / max(sq_max, 1e-6)) ** 2)
                    + self.microstrain_smooth_weight * torch.mean((d2_su / max(su_max, 1e-6)) ** 2)
                    + self.conc_smooth_weight * torch.mean(d2_C ** 2)
                )
            else:
                reg_t = 0.0
            reg_l2 = self.broadening_l2_weight * (
                torch.mean((sig_q / max(sq_max, 1e-6)) ** 2) + torch.mean((sig_u / max(su_max, 1e-6)) ** 2)
            )
            return data_loss + reg_S + reg_t + reg_l2

        # Stage 0: Rigid warmup (freeze strain & dual-scale broadening)
        if self.n_warmup_rigid > 0:
            for t_p in (d_raw, sq_raw, su_raw):
                t_p.requires_grad_(False)
            opt_w = torch.optim.Adam([p for p in params if p.requires_grad], lr=self.lr)
            for _ in range(self.n_warmup_rigid):
                opt_w.zero_grad()
                l = _loss()
                l.backward()
                opt_w.step()
                loss_history.append(float(l.detach().cpu().item()))
            for t_p in (d_raw, sq_raw, su_raw):
                t_p.requires_grad_(True)

        # Stage 1: Joint Adam with cosine schedule
        if self.n_adam > 0:
            opt_a = torch.optim.Adam(params, lr=self.lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=self.n_adam, eta_min=self.lr * 0.04)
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
            S_norm, C, delta, sig_q, sig_u, b_vec, S_h, C_h = _decode()
            pred_t = _forward(S_norm, C, delta, sig_q, sig_u, b_vec, S_h, C_h)

            recon_lin = pred_t.cpu().numpy() * global_scale
            S_lin_np = S_norm.cpu().numpy() * global_scale
            C_np = C.cpu().numpy()
            b_np = b_vec.cpu().numpy() * global_scale
            delta_np = delta.cpu().numpy()
            eps_np = np.expm1(delta_np)
            size_fwhm_q = 2.35482 * sig_q.cpu().numpy() * dq
            micro_fwhm_pct = 2.35482 * sig_u.cpu().numpy() * du * 100.0

            if S_h is not None and C_h is not None:
                halo_lin = S_h.cpu().numpy() * global_scale
                c_halo_np = C_h.cpu().numpy()
                area_halo = c_halo_np * float(np.trapezoid(halo_lin, q_lin))
                area_cryst = np.sum(C_np * np.trapezoid(S_lin_np, q_lin, axis=1)[None, :], axis=1)
                am_frac = area_halo / np.maximum(area_halo + area_cryst, 1e-12)
                halo_q_out = np.interp(q_np, q_lin, halo_lin)
            else:
                halo_q_out, c_halo_np, am_frac = None, None, None

            # Map outputs back to caller's original q grid
            recon_q_out = np.vstack([np.interp(q_np, q_lin, recon_lin[t]) for t in range(T)])
            S_q_out = np.vstack([np.interp(q_np, q_lin, S_lin_np[k]) for k in range(K)])

            # Compute blind dominant peak FWHM on reconstructed spectra
            q_dom = float(q_lin[int(np.argmax(np.mean(S_lin_np, axis=0)))])
            blind_fw = np.array([_measure_dominant_peak_fwhm(q_lin, recon_lin[t], q_dom, hw=0.14) for t in range(T)])

            observed = mask if observed_mask is not None else np.ones_like(Y_lin, dtype=bool)
            ss_res = float(np.sum((Y_lin[observed] - recon_lin[observed]) ** 2))
            ss_tot = float(np.sum((Y_lin[observed] - np.mean(Y_lin[observed])) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
            chi2 = float(np.sum(((Y_lin - recon_lin) / sig_lin)[observed] ** 2))
            n_p = K * Nq + T * K * 4 + (T if self.include_baseline else 0) + (self.n_halo_knots + T if self.include_amorphous_halo else 0)
            chi2_red = chi2 / max(int(observed.sum()) - n_p, 1)

        return DualScaleMCRResult(
            q=q_np,
            I_obs_q=Y_np if observed_mask is None else np.where(observed_mask,Y_np,np.nan),
            I_recon_q=recon_q_out,
            crystalline_S_q=S_q_out,
            amorphous_halo_q=halo_q_out,
            baseline_b=b_np,
            cryst_concentrations=C_np,
            halo_concentration=c_halo_np,
            amorphous_fraction=am_frac,
            strain_eps=eps_np,
            size_fwhm_q=size_fwhm_q,
            microstrain_fwhm_rel_pct=micro_fwhm_pct,
            blind_dominant_fwhm_q=blind_fw,
            t_coords=t_np,
            r2=r2,
            chi2_red=chi2_red,
            loss_history=loss_history,
            device=str(dev),
            metadata={
                "dominant_peak_q": round(q_dom, 4),
                "halo_smooth_sigma_bins": round(halo_sig_bins, 2),
                "n_halo_knots": self.n_halo_knots,
                "include_baseline": self.include_baseline,
            },
        )
