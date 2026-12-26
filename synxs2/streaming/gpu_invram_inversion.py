# -*- coding: utf-8 -*-
"""
Zero-Copy In-VRAM 2D→Physics Streaming Inversion (`synxs2.streaming.gpu_invram_inversion`).

Executes full 2D detector → azimuthal integration → physical parameter extraction
**entirely inside GPU VRAM without bouncing intermediate 1D/2D curves back to CPU**:

  1. ``stream_saxs_batch``: 2D -> 1D sparse-CSR + optional background subtraction
     + batched weighted Guinier regression (Rg, Rg_err, I0, R^2), Porod invariant Q_inv,
     and Kratky centroid directly on CUDA tensors.
  2. ``stream_waxs_2d_stress_batch``: 2D -> 2D polar cake sparse-CSR + azimuthal
     sector grouping + sub-bin power-weighted Bragg peak tracking + multi-ring harmonic
     ``(m = 0, 1, 2)`` wobble-vs-XEC-anisotropic biaxial stress decoupling with 1-pass
     vectorized MAD outlier rejection + Herman's orientation parameter ``f_H`` — all in VRAM.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from ..reciprocal.harmonic_stress import cubic_xec_factor
from ..reduction.gpu_csr_integrator import TorchCake2DIntegrator, TorchCSRIntegrator


@dataclass
class InVRAMSAXSStreamResult:
    """Batch physical observables extracted directly in GPU VRAM for SAXS."""

    rg: np.ndarray                 # (B,)
    rg_err: np.ndarray             # (B,)
    i0: np.ndarray                 # (B,)
    guinier_r2: np.ndarray         # (B,)
    porod_invariant: np.ndarray    # (B,)
    kratky_centroid_q: np.ndarray  # (B,)
    total_intensity: np.ndarray    # (B,)
    n_zingers: np.ndarray          # (B,) int32
    n_frames: int
    elapsed_s: float
    fps: float
    device: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        ok = np.isfinite(self.rg)
        return {
            "n_frames": self.n_frames,
            "elapsed_s": round(self.elapsed_s, 4),
            "fps": round(self.fps, 1),
            "device": self.device,
            "median_rg": round(float(np.median(self.rg[ok])), 3) if np.any(ok) else None,
            "median_guinier_r2": round(float(np.median(self.guinier_r2[ok])), 4) if np.any(ok) else None,
            "median_porod_invariant": round(float(np.median(self.porod_invariant)), 6),
            "total_zingers": int(np.sum(self.n_zingers)),
        }


@dataclass
class InVRAMWAXSStressStreamResult:
    """Batch 2D polar cake -> multi-ring harmonic stress & Herman f_H extracted in VRAM."""

    ring_targets: list[float]
    eps_iso_pct: np.ndarray               # (B, R)
    wobble_offset_um: np.ndarray          # (B,)
    wobble_amp_q: np.ndarray              # (B,)
    delta_sigma_purified_mpa: np.ndarray  # (B,)
    delta_sigma_err_mpa: np.ndarray       # (B,)
    delta_sigma_naive_mpa: np.ndarray     # (B,)
    r2_harmonic_m12: np.ndarray           # (B,)
    r2_naive_m2: np.ndarray               # (B,)
    hermans_fH: np.ndarray                # (B,)
    n_zingers: np.ndarray                 # (B,) int32
    n_frames: int
    elapsed_s: float
    fps: float
    device: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_frames": self.n_frames,
            "elapsed_s": round(self.elapsed_s, 4),
            "fps": round(self.fps, 1),
            "device": self.device,
            "ring_targets": [round(float(x), 4) for x in self.ring_targets],
            "median_r2_naive_m2": round(float(np.nanmedian(self.r2_naive_m2)), 4),
            "median_r2_harmonic_m12": round(float(np.nanmedian(self.r2_harmonic_m12)), 4),
            "median_wobble_um": round(float(np.nanmedian(self.wobble_offset_um)), 2),
            "median_delta_sigma_purified_mpa": round(float(np.nanmedian(self.delta_sigma_purified_mpa)), 2),
            "median_hermans_fH": round(float(np.nanmedian(self.hermans_fH)), 4),
            "total_zingers": int(np.sum(self.n_zingers)),
        }


class GPUInVRAMPhysicsStreamer:
    """
    Unified zero-copy GPU streaming engine connecting 2D sparse-CSR integration
    directly to vectorized SAXS & WAXS physical parameter inversion inside VRAM.
    """

    def __init__(
        self,
        csr_1d: TorchCSRIntegrator | None = None,
        cake_2d: TorchCake2DIntegrator | None = None,
        bg_1d: np.ndarray | torch.Tensor | None = None,
        bg_alpha: float = 1.0,
    ) -> None:
        if csr_1d is None and cake_2d is None:
            raise ValueError("Provide at least one of csr_1d or cake_2d.")
        self.csr_1d = csr_1d
        self.cake_2d = cake_2d
        ref = csr_1d if csr_1d is not None else cake_2d
        assert ref is not None
        self.device = ref.device
        self.dtype = ref.dtype
        self.bg_alpha = float(bg_alpha)
        self._bg_gpu: torch.Tensor | None = None
        if bg_1d is not None and self.csr_1d is not None:
            bg_t = torch.as_tensor(bg_1d, dtype=self.dtype, device=self.device)
            if bg_t.numel() != self.csr_1d.npt:
                raise ValueError(f"bg_1d length {bg_t.numel()} does not match csr_1d.npt={self.csr_1d.npt}.")
            self._bg_gpu = bg_t.reshape(1, self.csr_1d.npt)

    @torch.no_grad()
    def stream_saxs_batch(
        self,
        images: np.ndarray | torch.Tensor,
        q_guinier: tuple[float, float] = (0.018, 0.065),
        q_invariant_range: tuple[float, float] | None = None,
        bg_alpha: float | None = None,
        enable_gpu_zinger: bool = True,
        zinger_sigma_thresh: float = 5.5,
        zinger_min_excess: float = 2.0,
    ) -> InVRAMSAXSStreamResult:
        """
        Integrate ``(B, H, W)`` SAXS frames to 1D and compute Guinier ``Rg``, ``I0``,
        Porod invariant ``Q_inv``, and Kratky centroid completely inside GPU VRAM.
        """
        if self.csr_1d is None:
            raise RuntimeError("GPUInVRAMPhysicsStreamer was initialized without csr_1d.")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        out = self.csr_1d.integrate_batch_tensors(
            images,
            clip_negative=False,
            enable_gpu_zinger=enable_gpu_zinger,
            zinger_sigma_thresh=zinger_sigma_thresh,
            zinger_min_excess=zinger_min_excess,
        )
        q = out["q"].to(torch.float64)                    # (Nq,)
        I_mat = out["intensity"].to(torch.float64)        # (B, Nq)
        sig_mat = out["sigma_i"].to(torch.float64)        # (B, Nq)
        n_zing = out["n_zingers"]
        B = int(I_mat.shape[0])

        if self._bg_gpu is not None:
            alpha = self.bg_alpha if bg_alpha is None else float(bg_alpha)
            I_net = I_mat - alpha * self._bg_gpu.to(torch.float64)
        else:
            I_net = I_mat

        # Total intensity & Kratky centroid (in VRAM)
        I_tot = torch.sum(I_net, dim=1)
        I_pos = torch.clamp(I_net, min=0.0)
        q2_I = (q[None, :] ** 2) * I_pos
        q_kratky = torch.sum(q[None, :] * q2_I, dim=1) / torch.clamp(torch.sum(q2_I, dim=1), min=1e-18)

        # Porod Invariant Q_inv = integral I(q) q^2 dq
        if q_invariant_range is not None:
            m_inv = (q >= float(q_invariant_range[0])) & (q <= float(q_invariant_range[1]))
        else:
            m_inv = torch.ones_like(q, dtype=torch.bool)
        if int(torch.sum(m_inv)) >= 2:
            qi = q[m_inv]
            Q_inv = torch.trapezoid(I_net[:, m_inv] * (qi[None, :] ** 2), qi, dim=1)
        else:
            Q_inv = torch.zeros(B, dtype=torch.float64, device=self.device)

        # Closed-form batched weighted Guinier regression in VRAM
        m_g = (q >= float(q_guinier[0])) & (q <= float(q_guinier[1]))
        n_g = int(torch.sum(m_g))
        if n_g >= 3:
            qg = q[m_g]
            xg = qg ** 2                                   # (Ng,)
            Ig = I_net[:, m_g]                             # (B, Ng)
            sg = torch.clamp(sig_mat[:, m_g], min=1e-12)
            valid_g = torch.isfinite(Ig) & (Ig > 0.0)
            yg = torch.log(torch.clamp(Ig, min=1e-12))
            w_raw = torch.clamp((Ig / sg) ** 2, min=1e-4, max=1e8)
            wg = torch.where(valid_g, w_raw, torch.zeros_like(w_raw))

            Sw = torch.sum(wg, dim=1)
            Swx = torch.sum(wg * xg[None, :], dim=1)
            Swy = torch.sum(wg * yg, dim=1)
            Swxx = torch.sum(wg * (xg[None, :] ** 2), dim=1)
            Swxy = torch.sum(wg * xg[None, :] * yg, dim=1)
            denom = Sw * Swxx - Swx * Swx
            good = (torch.sum(valid_g, dim=1) >= 3) & (Sw > 0) & (denom > 1e-24)
            safe_d = torch.where(good, denom, torch.ones_like(denom))
            safe_sw = torch.where(good, Sw, torch.ones_like(Sw))

            slope = (Sw * Swxy - Swx * Swy) / safe_d
            intercept = (Swy - slope * Swx) / safe_sw
            neg3s = -3.0 * slope
            rg_t = torch.where(good & (neg3s > 0.0), torch.sqrt(torch.clamp(neg3s, min=0.0)), torch.full_like(slope, float("nan")))
            slope_var = Sw / safe_d
            rg_err_t = torch.where(
                good & (neg3s > 0.0),
                1.5 * torch.sqrt(torch.clamp(slope_var, min=0.0)) / torch.clamp(rg_t, min=1e-6),
                torch.full_like(slope, float("nan")),
            )
            i0_t = torch.where(good, torch.exp(torch.clamp(intercept, min=-30.0, max=30.0)), torch.full_like(intercept, float("nan")))

            # Weighted Guinier R^2
            y_hat = intercept[:, None] + slope[:, None] * xg[None, :]
            y_mean = Swy / safe_sw
            ss_res = torch.sum(wg * (yg - y_hat) ** 2, dim=1)
            ss_tot = torch.sum(wg * (yg - y_mean[:, None]) ** 2, dim=1)
            r2_t = torch.where(good & (ss_tot > 1e-24), 1.0 - ss_res / torch.clamp(ss_tot, min=1e-24), torch.full_like(ss_res, float("nan")))
        else:
            nan_v = torch.full((B,), float("nan"), dtype=torch.float64, device=self.device)
            rg_t, rg_err_t, i0_t, r2_t = nan_v, nan_v, nan_v, nan_v

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-9)

        return InVRAMSAXSStreamResult(
            rg=rg_t.cpu().numpy(),
            rg_err=rg_err_t.cpu().numpy(),
            i0=i0_t.cpu().numpy(),
            guinier_r2=r2_t.cpu().numpy(),
            porod_invariant=Q_inv.cpu().numpy(),
            kratky_centroid_q=q_kratky.cpu().numpy(),
            total_intensity=I_tot.cpu().numpy(),
            n_zingers=n_zing.cpu().numpy().astype(np.int32),
            n_frames=B,
            elapsed_s=dt,
            fps=B / dt,
            device=str(self.device),
            metadata={"q_guinier": tuple(q_guinier), "bg_subtracted": self._bg_gpu is not None},
        )

    @torch.no_grad()
    def stream_waxs_2d_stress_batch(
        self,
        images: np.ndarray | torch.Tensor,
        ring_targets: Sequence[float],
        hkl_list: Sequence[tuple[int, int, int]] | None = None,
        q0_refs: Sequence[float] | None = None,
        half_window: float = 0.12,
        sector_group: int = 3,
        min_snr: float = 3.0,
        centroid_power: float = 2.0,
        outlier_sigma: float = 3.5,
        youngs_modulus_gpa: float = 121.0,
        poisson_ratio: float = 0.39,
        zener_anisotropy: float = 2.8,
        enable_gpu_zinger: bool = True,
    ) -> InVRAMWAXSStressStreamResult:
        """
        Zero-copy 2D detector -> 2D polar cake -> multi-ring harmonic ``(m = 0, 1, 2)``
        wobble-vs-XEC stress decoupling + Herman's orientation ``f_H`` entirely in VRAM.
        """
        if self.cake_2d is None:
            raise RuntimeError("GPUInVRAMPhysicsStreamer was initialized without cake_2d.")
        targets = [float(x) for x in ring_targets]
        n_rings = len(targets)
        if n_rings == 0:
            raise ValueError("ring_targets must contain at least one Bragg ring q value.")
        if hkl_list is not None:
            if len(hkl_list) != n_rings:
                raise ValueError("hkl_list length must match ring_targets length.")
            xecs = [cubic_xec_factor(hkl, zener_anisotropy=zener_anisotropy) for hkl in hkl_list]
        else:
            xecs = [1.0] * n_rings

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        out = self.cake_2d.integrate_batch_tensors(
            images, clip_negative=False, enable_gpu_zinger=enable_gpu_zinger
        )
        q = out["q"].to(torch.float64)                      # (Nrad,)
        chi_deg = out["chi_deg"].to(torch.float64)          # (Nazim,)
        I2d = out["intensity_2d"].to(torch.float64)         # (B, Nazim, Nrad)
        valid2d = out["valid_mask"]                         # (B, Nazim, Nrad) bool
        n_zing = out["n_zingers"]
        B, n_azim, n_rad = I2d.shape

        sg = max(int(sector_group), 1)
        n_sec = n_azim // sg
        n_use = n_sec * sg
        I_g = I2d[:, :n_use, :].reshape(B, n_sec, sg, n_rad)
        v_g = valid2d[:, :n_use, :].reshape(B, n_sec, sg, n_rad)
        v_gf = v_g.to(torch.float64)
        cnt_s = v_gf.sum(dim=2)
        I_sec = (I_g * v_gf).sum(dim=2) / torch.clamp(cnt_s, min=1.0)     # (B, n_sec, Nrad)
        v_sec = cnt_s > 0.0                                                # (B, n_sec, Nrad)
        chi_sec_rad = torch.deg2rad(chi_deg[:n_use].reshape(n_sec, sg).mean(dim=1))  # (n_sec,)

        wl_A = float(self.cake_2d.ai.wavelength) * 1e10 if getattr(self.cake_2d.ai, "wavelength", None) else 0.0
        dist_m = float(self.cake_2d.ai.dist) if getattr(self.cake_2d.ai, "dist", None) else None

        # Precompute static ring design matrix A: (n_rings * n_sec, n_rings + 4)
        n_cols = n_rings + 4
        n_obs = n_rings * n_sec
        A_rows = []
        y_list = []
        sig_list = []
        valid_list = []
        ring_id_list = []
        hermans_fH_t = torch.full((B,), float("nan"), dtype=torch.float64, device=self.device)

        offsets = torch.arange(-6, 7, dtype=torch.long, device=self.device)  # ±6 bins around peak
        cos_c = torch.cos(chi_sec_rad)
        sin_c = torch.sin(chi_sec_rad)
        cos2c = torch.cos(2.0 * chi_sec_rad)
        sin2c = torch.sin(2.0 * chi_sec_rad)

        for r_idx, qt in enumerate(targets):
            m_w = (q >= qt - half_window) & (q <= qt + half_window)
            qw = q[m_w]
            Nw = int(qw.numel())
            if Nw < 7:
                raise RuntimeError(f"Only {Nw} radial bins in window around q={qt:.3f} A^-1 (need >= 7).")
            Yw = I_sec[:, :, m_w]                                          # (B, n_sec, Nw)
            Vw = v_sec[:, :, m_w]                                          # (B, n_sec, Nw)
            dq_bin = float((qw[-1] - qw[0]) / max(Nw - 1, 1))

            # Mask invalid bins for baseline/peak detection
            Yw_clean = torch.where(Vw, Yw, torch.zeros_like(Yw))
            base = torch.quantile(Yw_clean, 0.10, dim=-1, keepdim=True)
            Yp = torch.clamp(Yw_clean - base, min=0.0) * Vw.to(torch.float64)

            # SNR from peak height vs edge RMS
            peak_amp, j_max = torch.max(Yp, dim=-1)                        # (B, n_sec)
            edge_cat = torch.cat([Yp[:, :, :2], Yp[:, :, -2:]], dim=-1)
            edge_rms = torch.sqrt(torch.mean(edge_cat ** 2, dim=-1) + 1e-12)
            # Estimate residual floor robustly from bottom quantile when edges are near-zero
            snr = peak_amp / torch.clamp(edge_rms, min=1e-3 * torch.clamp(peak_amp.median(), min=1.0))

            # Vectorized exact weighted log-Gaussian quadratic peak fit in ±5 bin neighborhood
            # ln(y) = c0 + c1*(dq) + c2*(dq)^2  ==>  q_peak = q_jmax - c1 / (2*c2)
            idx_loc = torch.clamp(j_max.unsqueeze(-1) + offsets[None, None, :], 0, Nw - 1)
            y_loc = torch.gather(Yp, dim=2, index=idx_loc)                 # (B, n_sec, L)
            q_loc = qw[idx_loc]                                            # (B, n_sec, L)
            q_ctr = torch.gather(qw[None, None, :].expand(B, n_sec, Nw), dim=2, index=j_max.unsqueeze(-1))
            dq_loc = q_loc - q_ctr                                         # (B, n_sec, L)
            # Keep bins above 15% of sector peak for clean Gaussian core
            in_core = y_loc > (0.15 * peak_amp.unsqueeze(-1))
            w_log = torch.where(in_core, y_loc ** 2, torch.zeros_like(y_loc))
            y_log = torch.log(torch.clamp(y_loc, min=1e-9))

            # Build batched (B, n_sec, 3, 3) normal equations for [1, dq, dq^2]
            X_p = torch.stack([torch.ones_like(dq_loc), dq_loc, dq_loc ** 2], dim=-1)  # (B, n_sec, L, 3)
            Xw = X_p * w_log.unsqueeze(-1)
            XtWX = torch.matmul(Xw.transpose(-1, -2), X_p)                 # (B, n_sec, 3, 3)
            XtWX = XtWX + 1e-18 * torch.eye(3, dtype=torch.float64, device=self.device)[None, None, :, :]
            XtWy = torch.matmul(Xw.transpose(-1, -2), y_log.unsqueeze(-1)) # (B, n_sec, 3, 1)
            c_fit = torch.matmul(torch.linalg.pinv(XtWX), XtWy).squeeze(-1)  # (B, n_sec, 3)
            c1, c2 = c_fit[..., 1], c_fit[..., 2]
            fit_ok = (in_core.sum(dim=-1) >= 4) & (c2 < -1e-6)
            dq_shift = torch.clamp(-c1 / torch.clamp(2.0 * c2, max=-1e-9), min=-3.0 * dq_bin, max=3.0 * dq_bin)

            # Fallback to power-weighted centroid when core has < 4 bins or non-concave curvature
            w_sum = torch.sum(torch.clamp(y_loc, min=0.0) ** float(centroid_power), dim=-1)
            q_cent = torch.sum((torch.clamp(y_loc, min=0.0) ** float(centroid_power)) * q_loc, dim=-1) / torch.clamp(w_sum, min=1e-18)
            q_pk = torch.where(fit_ok, q_ctr.squeeze(-1) + dq_shift, q_cent)

            # Sector-valid mask & approximate peak-position uncertainty sigma_q ~ FWHM/(2*SNR)
            ok_r = (Vw.sum(dim=-1) >= max(Nw // 2, 5)) & (w_sum > 0.0) & (snr >= float(min_snr))
            # Guard against peak pinned on window edge
            ok_r = ok_r & (j_max >= 1) & (j_max <= Nw - 2)
            sig_pk = torch.clamp(dq_bin / torch.clamp(snr * 0.5, min=0.5), min=1e-4, max=0.05)

            y_list.append(q_pk)
            sig_list.append(sig_pk)
            valid_list.append(ok_r)
            ring_id_list.append(torch.full((n_sec,), r_idx, dtype=torch.long, device=self.device))

            if wl_A > 0:
                sin_th = float(np.clip(qt * wl_A / (4.0 * np.pi), 0.0, 0.99))
                c3 = float(np.cos(2.0 * np.arcsin(sin_th)) ** 3)
            else:
                c3 = 1.0
            qr_sc = qt * xecs[r_idx]
            blk = torch.zeros((n_sec, n_cols), dtype=torch.float64, device=self.device)
            blk[:, r_idx] = 1.0
            blk[:, n_rings] = c3 * cos_c
            blk[:, n_rings + 1] = c3 * sin_c
            blk[:, n_rings + 2] = -qr_sc * cos2c
            blk[:, n_rings + 3] = -qr_sc * sin2c
            A_rows.append(blk)

            # GPU-vectorized Herman's orientation f_H on Ring 0
            if r_idx == 0:
                prof_0 = torch.sum(Yp, dim=-1)                             # (B, n_sec)
                has_p0 = Vw.sum(dim=-1) >= max(Nw // 2, 5)
                p0_f = torch.where(has_p0, prof_0, torch.zeros_like(prof_0))
                # Fold around auto-detected 2-fold principal orientation axis
                c2_h = torch.sum(p0_f * cos2c[None, :], dim=1)
                s2_h = torch.sum(p0_f * sin2c[None, :], dim=1)
                chi0_h = 0.5 * torch.atan2(s2_h, c2_h)                     # (B,)
                dchi = torch.remainder(chi_sec_rad[None, :] - chi0_h[:, None] + np.pi, np.pi)
                phi = torch.minimum(dchi, np.pi - dchi)                    # [0, pi/2]
                sin_p = torch.sin(phi)
                num_h = torch.sum(p0_f * (torch.cos(phi) ** 2) * sin_p, dim=1)
                den_h = torch.sum(p0_f * sin_p, dim=1)
                mc2 = num_h / torch.clamp(den_h, min=1e-18)
                hermans_fH_t = torch.where(den_h > 1e-12, 0.5 * (3.0 * mc2 - 1.0), hermans_fH_t)

        A = torch.cat(A_rows, dim=0)                                       # (n_obs, n_cols)
        y_all = torch.cat(y_list, dim=1)                                   # (B, n_obs)
        sig_all = torch.cat(sig_list, dim=1)                               # (B, n_obs)
        v_all = torch.cat(valid_list, dim=1)                               # (B, n_obs)
        r_ids = torch.cat(ring_id_list, dim=0)                             # (n_obs,)

        def _batched_wls(A_mat: torch.Tensor, y_b: torch.Tensor, w_b: torch.Tensor):
            # A_mat: (n_obs, P), y_b: (B, n_obs), w_b: (B, n_obs)
            Aw = A_mat[None, :, :] * w_b[:, :, None]
            XtWX = torch.matmul(A_mat.T[None, :, :], Aw)                   # (B, P, P)
            cov_b = torch.linalg.pinv(XtWX)
            XtWy = torch.matmul(Aw.transpose(1, 2), y_b[:, :, None])       # (B, P, 1)
            beta_b = torch.matmul(cov_b, XtWy)[:, :, 0]                    # (B, P)
            return beta_b, cov_b

        w0 = torch.where(v_all, 1.0 / torch.clamp(sig_all ** 2, min=1e-12), torch.zeros_like(sig_all))
        beta0, _ = _batched_wls(A, y_all, w0)
        resid0 = y_all - torch.matmul(beta0, A.T)                          # (B, n_obs)

        # 1-pass vectorized MAD outlier rejection per frame
        abs_r = torch.where(v_all, torch.abs(resid0), torch.full_like(resid0, float("nan")))
        mad = 1.4826 * torch.nanmedian(abs_r, dim=1, keepdim=True).values
        mad = torch.where(torch.isfinite(mad), mad, torch.zeros_like(mad))
        sig_med = torch.nanmedian(torch.where(v_all, sig_all, torch.full_like(sig_all, float("nan"))), dim=1, keepdim=True).values
        sig_med = torch.where(torch.isfinite(sig_med), sig_med, torch.full_like(sig_med, 1e-3))
        keep_thr = torch.maximum(float(outlier_sigma) * mad, 3.0 * sig_med)
        v_k = v_all & (torch.abs(resid0) <= keep_thr)
        # Fallback if aggressive clipping left too few points
        too_few = v_k.sum(dim=1, keepdim=True) < (n_cols + 6)
        v_k = torch.where(too_few, v_all, v_k)

        wk = torch.where(v_k, 1.0 / torch.clamp(sig_all ** 2, min=1e-12), torch.zeros_like(sig_all))
        beta, cov = _batched_wls(A, y_all, wk)
        y_fit = torch.matmul(beta, A.T)
        res_k = torch.where(v_k, y_all - y_fit, torch.zeros_like(y_all))
        dof = torch.clamp(v_k.sum(dim=1).to(torch.float64) - n_cols, min=1.0)
        chi2_red = torch.sum(wk * (res_k ** 2), dim=1) / dof
        cov_eff = cov * torch.clamp(chi2_red, min=1.0)[:, None, None]

        # Naive m=0+2 only fit on the SAME kept observations
        naive_cols = list(range(n_rings)) + [n_rings + 2, n_rings + 3]
        A_n = A[:, naive_cols]
        beta_n, _ = _batched_wls(A_n, y_all, wk)
        y_fit_n = torch.matmul(beta_n, A_n.T)
        res_n = torch.where(v_k, y_all - y_fit_n, torch.zeros_like(y_all))

        # Per-ring demeaned total sum of squares so R^2 reflects azimuthal modulation
        ss_tot = torch.zeros(B, dtype=torch.float64, device=self.device)
        for r_idx in range(n_rings):
            rm = (r_ids == r_idx)[None, :] & v_k
            rmf = rm.to(torch.float64)
            rcnt = torch.clamp(rmf.sum(dim=1, keepdim=True), min=1.0)
            rmean = (y_all * rmf).sum(dim=1, keepdim=True) / rcnt
            ss_tot = ss_tot + ((y_all - rmean) ** 2 * rmf).sum(dim=1)
        ss_tot = torch.clamp(ss_tot, min=1e-18)
        r2_m12 = 1.0 - (res_k ** 2).sum(dim=1) / ss_tot
        r2_m2 = 1.0 - (res_n ** 2).sum(dim=1) / ss_tot

        # Extract physical parameters
        q_iso = beta[:, :n_rings]
        if q0_refs is not None:
            qref_t = torch.tensor(list(q0_refs), dtype=torch.float64, device=self.device)[None, :]
        else:
            qref_t = torch.tensor(targets, dtype=torch.float64, device=self.device)[None, :]
        eps_iso_pct = (qref_t - q_iso) / torch.clamp(qref_t, min=1e-9) * 100.0

        b1c, b1s = beta[:, n_rings], beta[:, n_rings + 1]
        wob_amp = torch.sqrt(b1c ** 2 + b1s ** 2)
        if dist_m is not None and wl_A > 0:
            wob_um = (wl_A * dist_m / (2.0 * np.pi)) * wob_amp * 1e6
        else:
            wob_um = torch.full((B,), float("nan"), dtype=torch.float64, device=self.device)

        e2c, e2s = beta[:, n_rings + 2], beta[:, n_rings + 3]
        eps_dev = torch.sqrt(e2c ** 2 + e2s ** 2)
        pref = 2.0 * float(youngs_modulus_gpa) * 1000.0 / (1.0 + float(poisson_ratio))
        dsigma_pur = pref * eps_dev
        sub_c = cov_eff[:, n_rings + 2: n_rings + 4, n_rings + 2: n_rings + 4]
        g_vec = torch.stack([e2c / torch.clamp(eps_dev, min=1e-12), e2s / torch.clamp(eps_dev, min=1e-12)], dim=1)
        g_var = torch.matmul(torch.matmul(g_vec[:, None, :], sub_c), g_vec[:, :, None])[:, 0, 0]
        dsigma_err = pref * torch.sqrt(torch.clamp(g_var, min=0.0))

        e2c_n, e2s_n = beta_n[:, -2], beta_n[:, -1]
        dsigma_naive = pref * torch.sqrt(e2c_n ** 2 + e2s_n ** 2)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-9)

        return InVRAMWAXSStressStreamResult(
            ring_targets=targets,
            eps_iso_pct=eps_iso_pct.cpu().numpy(),
            wobble_offset_um=wob_um.cpu().numpy(),
            wobble_amp_q=wob_amp.cpu().numpy(),
            delta_sigma_purified_mpa=dsigma_pur.cpu().numpy(),
            delta_sigma_err_mpa=dsigma_err.cpu().numpy(),
            delta_sigma_naive_mpa=dsigma_naive.cpu().numpy(),
            r2_harmonic_m12=r2_m12.cpu().numpy(),
            r2_naive_m2=r2_m2.cpu().numpy(),
            hermans_fH=hermans_fH_t.cpu().numpy(),
            n_zingers=n_zing.cpu().numpy().astype(np.int32),
            n_frames=B,
            elapsed_s=dt,
            fps=B / dt,
            device=str(self.device),
            metadata={"sector_group": sg, "n_sectors": n_sec, "centroid_power": centroid_power},
        )
