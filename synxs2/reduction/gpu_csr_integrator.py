# -*- coding: utf-8 -*-
"""
RTX / CUDA Sparse-CSR kHz 1D & 2D Cake Azimuthal Integrators
(`synxs2.reduction.gpu_csr_integrator`).

Extracts pyFAI's exact precomputed bounding-box CSR integration matrix
``(data, indices, indptr)`` once and executes batched Pauw (2017) azimuthal
integration, exact squared-weight Poisson variance propagation, GPU-parallel
radial zinger detection, and **O(N_zinger) sparse-delta denominator updates**
on CUDA via ``torch.sparse_csr_tensor`` SpMM:

    I_k = (W @ X)_k / (D_static,k - sum_{p in bad} W_{k,p} * (SA * Pol)_p)
    sigma_k = sqrt((W^2 @ max(X, 1))_k) / D_k

Both ``TorchCSRIntegrator`` (1D) and ``TorchCake2DIntegrator`` (2D polar cake
``(B, npt_azim, npt_rad)``) expose zero-copy GPU-resident ``integrate_batch_tensors``
APIs so downstream streaming inversion runs entirely in VRAM without host round-trips.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from scipy.sparse import csr_matrix

from .anisotropy import Cake2DResult
from .hardware_backends import numba_radial_zinger_sparse_delta, select_torch_device_and_dtype
from .pauw_pipeline import ReductionResult


@dataclass
class GPUCSRBatchResult:
    """Result from batched GPU sparse-CSR 1D azimuthal integration."""

    q: np.ndarray                 # (npt,)
    intensity: np.ndarray         # (B, npt)
    sigma_i: np.ndarray           # (B, npt)
    n_zingers: np.ndarray         # (B,) int32
    device: str
    dtype: str
    n_frames: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GPUCake2DBatchResult:
    """Result from batched GPU sparse-CSR 2D polar cake integration."""

    q: np.ndarray                 # (npt_rad,)
    chi_deg: np.ndarray           # (npt_azim,)
    intensity_2d: np.ndarray      # (B, npt_azim, npt_rad)
    sigma_2d: np.ndarray          # (B, npt_azim, npt_rad)
    valid_mask: np.ndarray        # (B, npt_azim, npt_rad) bool
    n_zingers: np.ndarray         # (B,) int32
    device: str
    dtype: str
    n_frames: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _select_device(device: str) -> torch.device:
    dev, _ = select_torch_device_and_dtype(device, prefer_fp64=False)
    return dev


def _build_sparse_delta_tables(
    data64: np.ndarray,
    idx64: np.ndarray,
    ptr64: np.ndarray,
    norm_flat_np: np.ndarray,
    n_bins: int,
    n_pixels: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Build dense per-pixel CSR bin lookup tables ``(pix_bins, pix_wnorm)`` of shape
    ``(n_pixels, k_max)`` for exact ``O(N_zinger)`` dynamic denominator updates.
    """
    W_T = csr_matrix((data64, idx64, ptr64), shape=(n_bins, n_pixels)).T.tocsr()
    deg = np.diff(W_T.indptr)
    k_max = max(int(deg.max()) if deg.size else 1, 1)
    pix_bins = np.zeros((n_pixels, k_max), dtype=np.int64)
    pix_wnorm = np.zeros((n_pixels, k_max), dtype=np.float64)

    # Vectorized scatter fill using per-row local slot offset
    nz_pixels = np.repeat(np.arange(n_pixels, dtype=np.int64), deg)
    if nz_pixels.size > 0:
        row_starts = np.repeat(W_T.indptr[:-1], deg)
        slot_idx = np.arange(nz_pixels.size, dtype=np.int64) - row_starts
        pix_bins[nz_pixels, slot_idx] = W_T.indices
        pix_wnorm[nz_pixels, slot_idx] = W_T.data * norm_flat_np[nz_pixels]
    return pix_bins, pix_wnorm, k_max


class _BaseTorchCSREngine:
    """Shared sparse-CSR GPU execution core for 1D and 2D integrators."""

    def __init__(
        self,
        ai: Any,
        image_shape: tuple[int, int],
        n_bins: int,
        data64: np.ndarray,
        idx64: np.ndarray,
        ptr64: np.ndarray,
        use_mask: np.ndarray | None,
        mask_status: str,
        polarization_factor: float | None,
        correct_solid_angle: bool,
        n_radial_bins: int,
        device: str,
        dtype: torch.dtype,
    ) -> None:
        self.ai = ai
        self.image_shape = (int(image_shape[0]), int(image_shape[1]))
        self.n_pixels = self.image_shape[0] * self.image_shape[1]
        self.n_bins = int(n_bins)
        self.mask_status = mask_status
        self.polarization_factor = polarization_factor
        self.correct_solid_angle = bool(correct_solid_angle)
        self.n_radial_bins = max(int(n_radial_bins), 16)
        self.device = _select_device(device)
        self.dtype = torch.float32 if self.device.type == "mps" else dtype

        # Build Pauw (2017) per-pixel normalization vector SA * Pol (zeroed on static mask)
        norm_px = np.ones(self.image_shape, dtype=np.float64)
        if self.correct_solid_angle:
            norm_px *= np.asarray(self.ai.solidAngleArray(self.image_shape), dtype=np.float64)
        if self.polarization_factor is not None:
            norm_px *= np.asarray(
                self.ai.polarization(self.image_shape, factor=float(self.polarization_factor)),
                dtype=np.float64,
            )
        valid_static = np.ones(self.image_shape, dtype=bool)
        if use_mask is not None:
            valid_static = ~use_mask
            norm_px = np.where(valid_static, norm_px, 0.0)

        norm_flat_np = norm_px.ravel()
        self._norm_vec = torch.tensor(norm_flat_np, dtype=self.dtype, device=self.device)
        self._valid_static = torch.tensor(valid_static.ravel(), dtype=torch.bool, device=self.device)
        self._valid_static_f = self._valid_static.to(self.dtype)

        # Exact O(N_zinger) per-pixel sparse-delta denominator lookup table
        pix_bins_np, pix_wnorm_np, k_max = _build_sparse_delta_tables(
            data64, idx64, ptr64, norm_flat_np, self.n_bins, self.n_pixels
        )
        self._k_max = k_max
        self._pix_bins = torch.tensor(pix_bins_np, dtype=torch.int64, device=self.device)
        self._pix_wnorm = torch.tensor(pix_wnorm_np, dtype=self.dtype, device=self.device)
        # Keep compact host arrays for fast Numba multi-core SIMD CPU zinger + sparse-delta path
        self._valid_u8_np = valid_static.ravel().astype(np.uint8)
        self._pix_bins_np = np.ascontiguousarray(pix_bins_np, dtype=np.int32)
        self._pix_wnorm_np = np.ascontiguousarray(pix_wnorm_np, dtype=np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self._ptr = torch.tensor(ptr64, dtype=torch.int64, device=self.device)
            self._idx = torch.tensor(idx64, dtype=torch.int64, device=self.device)
            self._W = torch.sparse_csr_tensor(
                self._ptr,
                self._idx,
                torch.tensor(data64, dtype=self.dtype, device=self.device),
                size=(self.n_bins, self.n_pixels),
                device=self.device,
            )
            self._W2 = torch.sparse_csr_tensor(
                self._ptr,
                self._idx,
                torch.tensor(data64 * data64, dtype=self.dtype, device=self.device),
                size=(self.n_bins, self.n_pixels),
                device=self.device,
            )
            self._den_static = torch.mv(self._W, self._norm_vec)

        # Precompute radial bin map on device for fast GPU batch radial zinger masking
        r_arr = np.asarray(self.ai.rArray(self.image_shape), dtype=np.float64)
        edges = np.linspace(float(np.nanmin(r_arr)), float(np.nanmax(r_arr)) + 1e-12, self.n_radial_bins + 1)
        r_bin_np = np.clip(np.digitize(r_arr, edges) - 1, 0, self.n_radial_bins - 1).ravel()
        self._r_bin_np = np.ascontiguousarray(r_bin_np, dtype=np.int32)
        self._r_cnt_np = np.bincount(self._r_bin_np[valid_static.ravel()], minlength=self.n_radial_bins).astype(np.int32)
        self._den_static_np = np.ascontiguousarray(self._den_static.detach().cpu().numpy(), dtype=np.float64)
        self._r_bin = torch.tensor(r_bin_np, dtype=torch.int64, device=self.device)
        self._r_cnt_static = torch.zeros(self.n_radial_bins, dtype=self.dtype, device=self.device).scatter_add_(
            0, self._r_bin, self._valid_static_f
        )
        self._r_enough = (self._r_cnt_static >= 8)[self._r_bin]

    def _detect_gpu_zingers_batch(
        self,
        X: torch.Tensor,
        sigma_thresh: float = 5.5,
        min_excess: float = 2.0,
        finite: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Vectorized GPU radial zinger detector across a batch ``X`` of shape ``(B, Npix)``.
        Returns boolean outlier tensor of shape ``(B, Npix)``.
        """
        B, Npix = X.shape
        Xv = X * self._valid_static_f[None, :]
        idx_b = self._r_bin.unsqueeze(0).expand(B, Npix)

        sums = torch.zeros((B, self.n_radial_bins), dtype=self.dtype, device=self.device).scatter_add_(1, idx_b, Xv)
        sq = torch.zeros((B, self.n_radial_bins), dtype=self.dtype, device=self.device).scatter_add_(1, idx_b, Xv * Xv)
        counts = self._r_cnt_static[None, :]
        enough = self._r_enough[None, :]
        if finite is not None:
            valid = finite & self._valid_static[None, :]
            counts = torch.zeros_like(sums).scatter_add_(1, idx_b, valid.to(self.dtype))
            enough = valid & (counts[:, self._r_bin] >= 8)
        cnt = torch.clamp(counts, min=1.0)
        mu = sums / cnt
        var = torch.clamp((sq - sums * mu) / torch.clamp(counts - 1.0, min=1.0), min=0.0)
        sig = torch.sqrt(var)

        # Second-pass outlier subtraction so extreme hot pixels don't inflate radial std
        cand_thresh = mu[:, self._r_bin] + torch.clamp(3.0 * sig[:, self._r_bin], min=min_excess)
        is_cand = self._valid_static[None, :] & (X > cand_thresh)
        if bool(torch.any(is_cand)):
            cf = is_cand.to(self.dtype)
            Xc = X * cf
            c_sub = torch.zeros((B, self.n_radial_bins), dtype=self.dtype, device=self.device).scatter_add_(1, idx_b, cf)
            s_sub = torch.zeros((B, self.n_radial_bins), dtype=self.dtype, device=self.device).scatter_add_(1, idx_b, Xc)
            sq_sub = torch.zeros((B, self.n_radial_bins), dtype=self.dtype, device=self.device).scatter_add_(1, idx_b, Xc * Xc)
            c2 = torch.clamp(counts - c_sub, min=1.0)
            s2 = sums - s_sub
            sq2 = sq - sq_sub
            mu2 = s2 / c2
            var2 = torch.clamp((sq2 - s2 * mu2) / torch.clamp(c2 - 1.0, min=1.0), min=0.0)
            sig2 = torch.sqrt(var2)
        else:
            mu2, sig2 = mu, sig

        eff_sig = torch.maximum(sig2, torch.sqrt(torch.clamp(mu2, min=1.0)))
        thresh = mu2[:, self._r_bin] + torch.clamp(sigma_thresh * eff_sig[:, self._r_bin], min=min_excess)
        return self._valid_static[None, :] & enough & (X > thresh)

    def _run_spmm_core(
        self,
        images: np.ndarray | torch.Tensor,
        norm_factor: float = 1.0,
        dark_current: float = 0.0,
        clip_negative: bool = False,
        enable_gpu_zinger: bool = False,
        zinger_sigma_thresh: float = 5.5,
        zinger_min_excess: float = 2.0,
        non_blocking: bool = False,
        force_dense_den: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Execute H2D (raw dtype, cast on GPU), static/finite masking, sparse-delta zinger
        denominator update, and single-transpose SpMM.

        Returns ``(I_flat_T, sig_flat_T, den_T, n_zing_gpu, B)`` all on ``self.device``.
        """
        if isinstance(images, torch.Tensor):
            t_in = images
            if t_in.ndim == 2:
                t_in = t_in.unsqueeze(0)
            if tuple(t_in.shape[1:]) != self.image_shape:
                raise ValueError(f"Expected image shape {self.image_shape}, got {tuple(t_in.shape[1:])}.")
            B = int(t_in.shape[0])
            is_float = t_in.is_floating_point()
            if t_in.device != self.device:
                t_in = t_in.to(self.device, non_blocking=non_blocking)
            X = t_in.reshape(B, self.n_pixels).to(self.dtype)
        else:
            arr = np.asarray(images)
            if arr.ndim == 2:
                arr = arr[None, :, :]
            if arr.shape[1:] != self.image_shape:
                raise ValueError(f"Expected image shape {self.image_shape}, got {arr.shape[1:]}.")
            B = int(arr.shape[0])
            is_float = np.issubdtype(arr.dtype, np.floating)
            raw_t = torch.from_numpy(np.ascontiguousarray(arr.reshape(B, self.n_pixels)))
            X = raw_t.to(self.device, non_blocking=non_blocking).to(self.dtype)

        if dark_current != 0.0:
            X = X - float(dark_current)

        # Fast multi-core Numba SIMD path on CPU: run BEFORE replacing NaN/Inf with 0.0
        # so non-finite pixels are cleanly excluded from BOTH radial stats and denominator!
        if self.device.type == "cpu" and (enable_gpu_zinger or is_float) and (not force_dense_den):
            X_np = X.numpy()
            if enable_gpu_zinger or (not bool(np.all(np.isfinite(X_np)))):
                bad_u8, n_zing_np, den_out_np = numba_radial_zinger_sparse_delta(
                    X_np,
                    self._r_bin_np,
                    self._valid_u8_np,
                    self._r_cnt_np,
                    self.n_radial_bins,
                    self._pix_bins_np,
                    self._pix_wnorm_np,
                    self._den_static_np,
                    sigma_thresh=zinger_sigma_thresh,
                    min_excess=zinger_min_excess,
                    do_zinger=bool(enable_gpu_zinger),
                )
                X_clean = np.where((self._valid_u8_np[None, :] != 0) & (bad_u8 == 0), X_np, 0.0)
                X_T = torch.from_numpy(np.ascontiguousarray(X_clean)).T.contiguous()
                den_T = torch.from_numpy(np.ascontiguousarray(den_out_np.T, dtype=np.float64 if self.dtype == torch.float64 else np.float32))
                n_zing_gpu = torch.from_numpy(n_zing_np)
                num_T = torch.mm(self._W, X_T)
                valid = torch.from_numpy((self._valid_u8_np[None, :] != 0) & (bad_u8 == 0))
                var_T = torch.mm(self._W2, torch.clamp(X_T, min=1.0).masked_fill(~valid.T, 0))
                zero_den = den_T <= 1e-12
                safe_den = torch.where(zero_den, torch.ones_like(den_T), den_T)
                nf = float(norm_factor)
                I_T = torch.where(zero_den, torch.zeros_like(num_T), (num_T / safe_den) * nf)
                sig_T = torch.where(
                    zero_den,
                    torch.zeros_like(var_T),
                    (torch.sqrt(torch.clamp(var_T, min=0.0)) / safe_den) * abs(nf),
                )
                if clip_negative:
                    I_T = torch.clamp(I_T, min=0.0)
                return I_T, sig_T, den_T, n_zing_gpu, B

        # Only floating-point inputs can carry NaN/Inf; skip full-array scan for integer detector counts
        if is_float:
            finite_m = torch.isfinite(X)
            has_bad = not bool(torch.all(finite_m))
            if has_bad:
                X = torch.where(finite_m, X, torch.zeros_like(X))
        else:
            finite_m = None
            has_bad = False

        # Apply static mask to signal
        X = torch.where(self._valid_static[None, :], X, torch.zeros_like(X))

        if enable_gpu_zinger:
            z_mask = self._detect_gpu_zingers_batch(
                X, sigma_thresh=zinger_sigma_thresh, min_excess=zinger_min_excess, finite=finite_m if has_bad else None
            )
            n_zing_gpu = z_mask.sum(dim=1, dtype=torch.int32)
            bad_mask = (z_mask | (~finite_m)) if has_bad else z_mask
            bad_mask = self._valid_static[None, :] & bad_mask
            has_dyn = True
        elif has_bad and finite_m is not None:
            n_zing_gpu = torch.zeros(B, dtype=torch.int32, device=self.device)
            bad_mask = self._valid_static[None, :] & (~finite_m)
            has_dyn = True
        else:
            n_zing_gpu = torch.zeros(B, dtype=torch.int32, device=self.device)
            bad_mask = None
            has_dyn = False

        if has_dyn and bad_mask is not None:
            f_idx, p_idx = torch.nonzero(bad_mask, as_tuple=True)
            n_hit = int(f_idx.numel())
            if n_hit == 0:
                den_T = self._den_static[:, None].expand(self.n_bins, B)
            elif (not force_dense_den) and n_hit <= int(0.05 * B * self.n_pixels):
                # Zero bad pixels in signal & apply exact O(N_zinger) sparse-delta update to denominator
                X.masked_fill_(bad_mask, 0.0)
                den_T = self._den_static[:, None].expand(self.n_bins, B).clone(memory_format=torch.contiguous_format)
                b_hit = self._pix_bins[p_idx]          # (M, k_max)
                w_hit = self._pix_wnorm[p_idx]         # (M, k_max)
                f_hit = f_idx[:, None].expand_as(b_hit)
                flat_idx = b_hit.reshape(-1) * B + f_hit.reshape(-1)
                den_T.view(-1).scatter_add_(0, flat_idx, -w_hit.reshape(-1))
            else:
                eff_valid = self._valid_static[None, :] & (~bad_mask)
                X = torch.where(eff_valid, X, torch.zeros_like(X))
                den_T = torch.mm(self._W, (eff_valid.to(self.dtype) * self._norm_vec[None, :]).T.contiguous())
        else:
            den_T = self._den_static[:, None].expand(self.n_bins, B)

        # Single contiguous transpose on GPU: (Npix, B)
        X_T = X.T.contiguous()
        num_T = torch.mm(self._W, X_T)
        variance = torch.clamp(X_T, min=1.0)
        variance.masked_fill_(~self._valid_static[:, None], 0)
        if has_dyn:
            variance.masked_fill_(bad_mask.T, 0)
        var_T = torch.mm(self._W2, variance)

        zero_den = den_T <= 1e-12
        safe_den = torch.where(zero_den, torch.ones_like(den_T), den_T)
        nf = float(norm_factor)
        I_T = torch.where(zero_den, torch.zeros_like(num_T), (num_T / safe_den) * nf)
        sig_T = torch.where(
            zero_den,
            torch.zeros_like(var_T),
            (torch.sqrt(torch.clamp(var_T, min=0.0)) / safe_den) * abs(nf),
        )
        if clip_negative:
            I_T = torch.clamp(I_T, min=0.0)
        return I_T, sig_T, den_T, n_zing_gpu, B

    @torch.no_grad()
    def benchmark_kernel_fps(self, images_batch: np.ndarray | torch.Tensor, n_iters: int = 20) -> float:
        """Measure pure GPU-resident SpMM kernel FPS (excluding disk I/O & host copy)."""
        if isinstance(images_batch, torch.Tensor):
            t_in = images_batch.unsqueeze(0) if images_batch.ndim == 2 else images_batch
            B = int(t_in.shape[0])
            X_T = t_in.reshape(B, self.n_pixels).to(self.device, dtype=self.dtype).T.contiguous()
        else:
            arr = np.asarray(images_batch)
            if arr.ndim == 2:
                arr = arr[None, :, :]
            B = int(arr.shape[0])
            X_T = torch.from_numpy(np.ascontiguousarray(arr.reshape(B, self.n_pixels))).to(
                self.device, dtype=self.dtype
            ).T.contiguous()
        X_var_T = torch.clamp(X_T, min=1.0)
        for _ in range(3):
            _ = torch.mm(self._W, X_T)
            _ = torch.mm(self._W2, X_var_T)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(int(n_iters)):
            num = torch.mm(self._W, X_T)
            var = torch.mm(self._W2, X_var_T)
            _ = num / torch.clamp(self._den_static[:, None], min=1e-12)
            _ = torch.sqrt(torch.clamp(var, min=0.0))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-9)
        return float((int(n_iters) * B) / dt)


class TorchCSRIntegrator(_BaseTorchCSREngine):
    """
    GPU-accelerated batched 1D azimuthal integrator mirroring pyFAI's exact CSR matrix
    with ``O(N_zinger)`` sparse-delta denominator updates and zero-copy VRAM tensor output.
    """

    def __init__(
        self,
        ai: Any,
        image_shape: tuple[int, int],
        npt: int = 260,
        unit: str = "q_A^-1",
        radial_range: tuple[float, float] | None = None,
        static_mask: np.ndarray | None = None,
        polarization_factor: float | None = 0.95,
        correct_solid_angle: bool = True,
        n_radial_bins: int = 160,
        device: str = "auto",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.npt = int(npt)
        self.unit = str(unit)
        self.radial_range = radial_range
        shape_t = (int(image_shape[0]), int(image_shape[1]))

        dummy = np.ones(shape_t, dtype=np.float32)
        use_mask = None
        if static_mask is not None and np.asarray(static_mask).shape == shape_t:
            use_mask = np.asarray(static_mask, dtype=bool)
            mask_status = "applied"
        elif static_mask is not None:
            mask_status = "shape_mismatch_not_applied"
        else:
            mask_status = "none"

        kw: dict[str, Any] = {
            "npt": self.npt,
            "unit": self.unit,
            "method": ("bbox", "csr", "cython"),
            "correctSolidAngle": bool(correct_solid_angle),
            "mask": use_mask,
            "error_model": "poisson",
        }
        if polarization_factor is not None:
            kw["polarization_factor"] = float(polarization_factor)
        if radial_range is not None:
            kw["radial_range"] = tuple(radial_range)

        res = ai.integrate1d(dummy, **kw)
        self.q = np.asarray(res.radial, dtype=np.float64)

        # Safely select the matching 1D CSR engine (AI may simultaneously cache 2D engines)
        matches = [
            v.engine
            for k, v in ai.engines.items()
            if getattr(k, "dim", 1) == 1 and hasattr(v.engine, "lut") and len(v.engine.lut[2]) == self.npt + 1
        ]
        if not matches:
            raise RuntimeError("Could not locate pyFAI 1D CSR LUT engine after integrate1d.")
        data, indices, indptr = matches[0].lut
        data64 = np.asarray(data, dtype=np.float64)
        idx64 = np.asarray(indices, dtype=np.int64)
        ptr64 = np.asarray(indptr, dtype=np.int64)

        super().__init__(
            ai=ai,
            image_shape=shape_t,
            n_bins=self.npt,
            data64=data64,
            idx64=idx64,
            ptr64=ptr64,
            use_mask=use_mask,
            mask_status=mask_status,
            polarization_factor=polarization_factor,
            correct_solid_angle=correct_solid_angle,
            n_radial_bins=n_radial_bins,
            device=device,
            dtype=dtype,
        )
        self._q_gpu = torch.tensor(self.q, dtype=torch.float64, device=self.device)

    @torch.no_grad()
    def integrate_batch_tensors(
        self,
        images: np.ndarray | torch.Tensor,
        norm_factor: float = 1.0,
        dark_current: float = 0.0,
        clip_negative: bool = False,
        enable_gpu_zinger: bool = False,
        zinger_sigma_thresh: float = 5.5,
        zinger_min_excess: float = 2.0,
        non_blocking: bool = False,
        force_dense_den: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Integrate ``(B, H, W)`` returning GPU-resident tensors ``{q, intensity, sigma_i, n_zingers}``."""
        I_T, sig_T, _, n_zing_gpu, _ = self._run_spmm_core(
            images,
            norm_factor=norm_factor,
            dark_current=dark_current,
            clip_negative=clip_negative,
            enable_gpu_zinger=enable_gpu_zinger,
            zinger_sigma_thresh=zinger_sigma_thresh,
            zinger_min_excess=zinger_min_excess,
            non_blocking=non_blocking,
            force_dense_den=force_dense_den,
        )
        return {
            "q": self._q_gpu,
            "intensity": I_T.T.contiguous(),
            "sigma_i": sig_T.T.contiguous(),
            "n_zingers": n_zing_gpu,
        }

    @torch.no_grad()
    def integrate_batch(
        self,
        images: np.ndarray | torch.Tensor,
        norm_factor: float = 1.0,
        dark_current: float = 0.0,
        clip_negative: bool = False,
        enable_gpu_zinger: bool = False,
        zinger_sigma_thresh: float = 5.5,
        zinger_min_excess: float = 2.0,
        force_dense_den: bool = False,
    ) -> GPUCSRBatchResult:
        """Integrate a batch of 2D detector frames ``(B, H, W)`` returning CPU NumPy arrays."""
        out = self.integrate_batch_tensors(
            images,
            norm_factor=norm_factor,
            dark_current=dark_current,
            clip_negative=clip_negative,
            enable_gpu_zinger=enable_gpu_zinger,
            zinger_sigma_thresh=zinger_sigma_thresh,
            zinger_min_excess=zinger_min_excess,
            force_dense_den=force_dense_den,
        )
        intensity_np = out["intensity"].cpu().numpy().astype(np.float64)
        sigma_np = out["sigma_i"].cpu().numpy().astype(np.float64)
        n_zing_np = out["n_zingers"].cpu().numpy().astype(np.int32)
        return GPUCSRBatchResult(
            q=self.q.copy(),
            intensity=intensity_np,
            sigma_i=sigma_np,
            n_zingers=n_zing_np,
            device=str(self.device),
            dtype=str(self.dtype),
            n_frames=int(intensity_np.shape[0]),
            metadata={
                "mask_status": self.mask_status,
                "clip_negative": bool(clip_negative),
                "gpu_zinger": bool(enable_gpu_zinger),
                "sparse_delta_kmax": self._k_max,
            },
        )

    def integrate_single(
        self,
        img: np.ndarray,
        norm_factor: float = 1.0,
        dark_current: float = 0.0,
        clip_negative: bool = False,
        enable_gpu_zinger: bool = False,
        source_name: str = "",
    ) -> ReductionResult:
        """Convenience wrapper returning a standard ``ReductionResult``."""
        br = self.integrate_batch(
            img,
            norm_factor=norm_factor,
            dark_current=dark_current,
            clip_negative=clip_negative,
            enable_gpu_zinger=enable_gpu_zinger,
        )
        return ReductionResult(
            q=br.q,
            intensity=br.intensity[0],
            sigma_i=br.sigma_i[0],
            metadata={
                "source_name": source_name,
                "backend": f"TorchCSRIntegrator({br.device})",
                "mask_status": self.mask_status,
                "clip_negative": bool(clip_negative),
                "n_zingers": int(br.n_zingers[0]),
            },
        )


class TorchCake2DIntegrator(_BaseTorchCSREngine):
    """
    GPU-accelerated batched 2D polar cake integrator mirroring ``pyFAI.integrate2d``
    CSR LUT exactly, returning ``(B, npt_azim, npt_rad)`` tensors in VRAM.
    """

    def __init__(
        self,
        ai: Any,
        image_shape: tuple[int, int],
        npt_rad: int = 360,
        npt_azim: int = 180,
        unit: str = "q_A^-1",
        radial_range: tuple[float, float] | None = None,
        azimuth_range: tuple[float, float] | None = None,
        static_mask: np.ndarray | None = None,
        polarization_factor: float | None = 0.95,
        correct_solid_angle: bool = True,
        n_radial_bins: int = 160,
        device: str = "auto",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.npt_rad = int(npt_rad)
        self.npt_azim = int(npt_azim)
        self.unit = str(unit)
        self.radial_range = radial_range
        self.azimuth_range = tuple(azimuth_range) if azimuth_range is not None else None
        shape_t = (int(image_shape[0]), int(image_shape[1]))

        dummy = np.ones(shape_t, dtype=np.float32)
        use_mask = None
        if static_mask is not None and np.asarray(static_mask).shape == shape_t:
            use_mask = np.asarray(static_mask, dtype=bool)
            mask_status = "applied"
        elif static_mask is not None:
            mask_status = "shape_mismatch_not_applied"
        else:
            mask_status = "none"

        kw: dict[str, Any] = {
            "npt_rad": self.npt_rad,
            "npt_azim": self.npt_azim,
            "unit": self.unit,
            "method": ("bbox", "csr", "cython"),
            "correctSolidAngle": bool(correct_solid_angle),
            "mask": use_mask,
        }
        if self.azimuth_range is not None:
            kw["azimuth_range"] = self.azimuth_range
        if polarization_factor is not None:
            kw["polarization_factor"] = float(polarization_factor)
        if radial_range is not None:
            kw["radial_range"] = tuple(radial_range)

        res = ai.integrate2d(dummy, **kw)
        self.q = np.asarray(res.radial, dtype=np.float64)
        self.chi_deg = np.asarray(res.azimuthal, dtype=np.float64)

        n_bins = self.npt_rad * self.npt_azim
        matches = [
            v.engine
            for k, v in ai.engines.items()
            if getattr(k, "dim", 2) == 2 and hasattr(v.engine, "lut") and len(v.engine.lut[2]) == n_bins + 1
        ]
        if not matches:
            raise RuntimeError("Could not locate pyFAI 2D CSR LUT engine after integrate2d.")
        data, indices, indptr = matches[0].lut
        data64 = np.asarray(data, dtype=np.float64)
        idx64 = np.asarray(indices, dtype=np.int64)
        ptr64 = np.asarray(indptr, dtype=np.int64)

        super().__init__(
            ai=ai,
            image_shape=shape_t,
            n_bins=n_bins,
            data64=data64,
            idx64=idx64,
            ptr64=ptr64,
            use_mask=use_mask,
            mask_status=mask_status,
            polarization_factor=polarization_factor,
            correct_solid_angle=correct_solid_angle,
            n_radial_bins=n_radial_bins,
            device=device,
            dtype=dtype,
        )
        self._q_gpu = torch.tensor(self.q, dtype=torch.float64, device=self.device)
        self._chi_gpu = torch.tensor(self.chi_deg, dtype=torch.float64, device=self.device)

    @torch.no_grad()
    def integrate_batch_tensors(
        self,
        images: np.ndarray | torch.Tensor,
        norm_factor: float = 1.0,
        dark_current: float = 0.0,
        clip_negative: bool = False,
        enable_gpu_zinger: bool = False,
        zinger_sigma_thresh: float = 5.5,
        zinger_min_excess: float = 2.0,
        non_blocking: bool = False,
        force_dense_den: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Integrate ``(B, H, W)`` into GPU-resident 2D polar cakes ``(B, npt_azim, npt_rad)``.
        pyFAI's flat CSR row order is ``(rad_idx * npt_azim + azim_idx)``, so we reshape
        ``(B, npt_rad, npt_azim)`` then transpose ``(1, 2)``.
        """
        I_flat_T, sig_flat_T, den_T, n_zing_gpu, B = self._run_spmm_core(
            images,
            norm_factor=norm_factor,
            dark_current=dark_current,
            clip_negative=clip_negative,
            enable_gpu_zinger=enable_gpu_zinger,
            zinger_sigma_thresh=zinger_sigma_thresh,
            zinger_min_excess=zinger_min_excess,
            non_blocking=non_blocking,
            force_dense_den=force_dense_den,
        )
        I_cake = I_flat_T.T.reshape(B, self.npt_rad, self.npt_azim).transpose(1, 2).contiguous()
        sig_cake = sig_flat_T.T.reshape(B, self.npt_rad, self.npt_azim).transpose(1, 2).contiguous()
        valid_cake = (den_T > 1e-12).T.reshape(B, self.npt_rad, self.npt_azim).transpose(1, 2).contiguous()
        return {
            "q": self._q_gpu,
            "chi_deg": self._chi_gpu,
            "intensity_2d": I_cake,
            "sigma_2d": sig_cake,
            "valid_mask": valid_cake,
            "n_zingers": n_zing_gpu,
        }

    @torch.no_grad()
    def integrate_batch(
        self,
        images: np.ndarray | torch.Tensor,
        norm_factor: float = 1.0,
        dark_current: float = 0.0,
        clip_negative: bool = False,
        enable_gpu_zinger: bool = False,
        zinger_sigma_thresh: float = 5.5,
        zinger_min_excess: float = 2.0,
    ) -> GPUCake2DBatchResult:
        """Integrate ``(B, H, W)`` returning CPU NumPy 2D polar cakes."""
        out = self.integrate_batch_tensors(
            images,
            norm_factor=norm_factor,
            dark_current=dark_current,
            clip_negative=clip_negative,
            enable_gpu_zinger=enable_gpu_zinger,
            zinger_sigma_thresh=zinger_sigma_thresh,
            zinger_min_excess=zinger_min_excess,
        )
        I_np = out["intensity_2d"].cpu().numpy().astype(np.float64)
        s_np = out["sigma_2d"].cpu().numpy().astype(np.float64)
        v_np = out["valid_mask"].cpu().numpy().astype(bool)
        z_np = out["n_zingers"].cpu().numpy().astype(np.int32)
        return GPUCake2DBatchResult(
            q=self.q.copy(),
            chi_deg=self.chi_deg.copy(),
            intensity_2d=I_np,
            sigma_2d=s_np,
            valid_mask=v_np,
            n_zingers=z_np,
            device=str(self.device),
            dtype=str(self.dtype),
            n_frames=int(I_np.shape[0]),
            metadata={
                "mask_status": self.mask_status,
                "clip_negative": bool(clip_negative),
                "gpu_zinger": bool(enable_gpu_zinger),
                "sparse_delta_kmax": self._k_max,
            },
        )

    def integrate_single_cake(
        self,
        img: np.ndarray,
        clip_negative: bool = False,
        enable_gpu_zinger: bool = False,
    ) -> Cake2DResult:
        """Convenience wrapper returning a standard ``Cake2DResult``."""
        br = self.integrate_batch(img, clip_negative=clip_negative, enable_gpu_zinger=enable_gpu_zinger)
        return Cake2DResult(
            q=br.q,
            chi_deg=br.chi_deg,
            intensity_2d=br.intensity_2d[0],
            unit=self.unit,
            mask_status=self.mask_status,
        )
