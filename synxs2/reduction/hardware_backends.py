# -*- coding: utf-8 -*-
"""
Three-Tier All-Hardware Adaptive Acceleration (`synxs2.reduction.hardware_backends`).

Enables high-throughput SAXS/WAXS reduction & inversion across every researcher's machine:
  - **Tier 1 (Discrete GPU)**: NVIDIA CUDA via PyTorch ``TorchCSRIntegrator`` / ``TorchCake2DIntegrator``.
  - **Tier 2 (Integrated GPU / Apple Silicon)**:
      * Unified-memory Zero-Copy OpenCL 1D & 2D CSR kernels (``ZeroCopyOpenCLIntegrator``)
        for Intel Graphics / AMD Radeon iGPUs — eliminates host->device PCIe copies via
        ``CL_MEM_USE_HOST_PTR``!
      * Apple Silicon Metal (``mps``) and Intel ``xpu`` PyTorch auto-dispatch with safe
        ``float32`` downgrade on ``mps`` (since MPS does not support ``float64``).
  - **Tier 3 (Multi-Core SIMD CPU)**: Numba-JIT parallel 2-pass radial zinger detection
    and exact ``O(N_zinger)`` sparse-delta denominator updates (``fastmath=False`` so
    ``NaN``/``Inf`` are caught reliably on floating-point frames).
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import torch
from scipy.sparse import csr_matrix

from .anisotropy import Cake2DResult
from .pauw_pipeline import ReductionResult

try:
    import numba as _nb
    _HAS_NUMBA = True
except Exception:
    _nb = None
    _HAS_NUMBA = False

try:
    import pyopencl as _cl
    _HAS_OPENCL = True
except Exception:
    _cl = None
    _HAS_OPENCL = False


def select_torch_device_and_dtype(
    device: str = "auto",
    prefer_fp64: bool = True,
) -> tuple[torch.device, torch.dtype]:
    """
    Select the best available PyTorch device across ``cuda -> xpu -> mps -> cpu``,
    automatically downgrading ``torch.float64`` to ``torch.float32`` on Apple ``mps``.
    """
    d_str = str(device).strip().lower()
    if d_str == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            dev = torch.device("xpu")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    elif d_str == "igpu":
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            dev = torch.device("xpu")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(d_str)

    if dev.type == "mps":
        dt = torch.float32
    else:
        dt = torch.float64 if prefer_fp64 else torch.float32
    return dev, dt


def _find_opencl_igpu_device(device_preference: str = "igpu", allow_dgpu_fallback: bool = False) -> tuple[Any, Any, bool]:
    """Locate an OpenCL GPU device, preferring unified-memory integrated GPUs."""
    if not _HAS_OPENCL:
        raise RuntimeError("pyopencl is not installed; OpenCL integrated-GPU backend unavailable.")

    igpu_candidates: list[tuple[Any, Any]] = []
    other_gpu_candidates: list[tuple[Any, Any]] = []
    for plat in _cl.get_platforms():
        pname = (plat.name or "").lower()
        for dev in plat.get_devices():
            if not (dev.type & _cl.device_type.GPU):
                continue
            dname = (dev.name or "").lower()
            vendor = (dev.vendor or "").lower()
            is_nvidia = ("nvidia" in pname) or ("nvidia" in vendor) or ("nvidia" in dname)
            is_unified = bool(getattr(dev, "host_unified_memory", 0))
            is_igpu_vendor = any(tok in (vendor + " " + dname + " " + pname) for tok in ("intel", "amd", "radeon", "apple"))
            if (is_unified or is_igpu_vendor) and not is_nvidia:
                igpu_candidates.append((plat, dev))
            else:
                other_gpu_candidates.append((plat, dev))

    pref = str(device_preference).lower()
    if pref == "igpu":
        if igpu_candidates:
            p, d = igpu_candidates[0]
            return p, d, bool(getattr(d, "host_unified_memory", 0))
        if allow_dgpu_fallback and other_gpu_candidates:
            p, d = other_gpu_candidates[0]
            return p, d, bool(getattr(d, "host_unified_memory", 0))
        raise RuntimeError("No integrated OpenCL GPU (Intel/AMD unified-memory) found on this host.")
    if other_gpu_candidates:
        p, d = other_gpu_candidates[0]
        return p, d, bool(getattr(d, "host_unified_memory", 0))
    if igpu_candidates:
        p, d = igpu_candidates[0]
        return p, d, bool(getattr(d, "host_unified_memory", 0))
    raise RuntimeError("No OpenCL GPU device found on this host.")


def probe_hardware_tiers() -> dict[str, Any]:
    """Probe all available compute tiers (CUDA dGPU, Intel XPU, Apple MPS, OpenCL iGPU, Numba SIMD)."""
    cuda_ok = bool(torch.cuda.is_available())
    cuda_name = torch.cuda.get_device_name(0) if cuda_ok else None
    cuda_vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)) if cuda_ok else None

    xpu_ok = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    mps_ok = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())

    igpu_info: dict[str, Any] = {
        "available": False,
        "name": None,
        "platform": None,
        "compute_units": None,
        "global_mem_mb": None,
        "unified_memory": False,
        "fp64": False,
    }
    if _HAS_OPENCL:
        try:
            plat, dev, is_um = _find_opencl_igpu_device(device_preference="igpu", allow_dgpu_fallback=False)
            igpu_info = {
                "available": True,
                "name": str(dev.name).strip(),
                "platform": str(plat.name).strip(),
                "compute_units": int(dev.max_compute_units),
                "global_mem_mb": int(dev.global_mem_size // (1024 * 1024)),
                "unified_memory": bool(is_um),
                "fp64": bool(dev.double_fp_config != 0),
            }
        except Exception:
            pass

    numba_info = {
        "available": _HAS_NUMBA,
        "num_threads": int(_nb.get_num_threads()) if _HAS_NUMBA else None,
    }

    if cuda_ok:
        rec = "cuda"
    elif igpu_info["available"]:
        rec = "igpu"
    elif xpu_ok:
        rec = "xpu"
    elif mps_ok:
        rec = "mps"
    else:
        rec = "cpu"

    return {
        "cuda_dgpu": {"available": cuda_ok, "name": cuda_name, "vram_mb": cuda_vram_mb},
        "intel_xpu": {"available": xpu_ok},
        "apple_mps": {"available": mps_ok},
        "opencl_igpu": igpu_info,
        "numba_simd": numba_info,
        "recommended_backend": rec,
    }


# ---------- Numba Multi-Core SIMD 2-Pass Radial Zinger + Sparse-Delta Kernel ----------

if _HAS_NUMBA:
    @_nb.njit(parallel=True, fastmath=False)
    def _numba_zinger_sparse_delta_jit(
        X_flat: np.ndarray,
        r_bin: np.ndarray,
        valid_u8: np.ndarray,
        r_cnt_static: np.ndarray,
        n_rbins: int,
        pix_bins: np.ndarray,
        pix_wnorm: np.ndarray,
        den_static: np.ndarray,
        sigma_thresh: float,
        min_excess: float,
        do_zinger: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        B_n, Np = X_flat.shape
        n_b = den_static.shape[0]
        k_max = pix_bins.shape[1]
        bad_out = np.zeros((B_n, Np), dtype=np.uint8)
        n_zing = np.zeros(B_n, dtype=np.int32)
        den_out = np.empty((B_n, n_b), dtype=np.float64)

        for b in _nb.prange(B_n):
            for k in range(n_b):
                den_out[b, k] = den_static[k]

            if not do_zinger:
                # Finite-only scan for floating-point inputs
                for p in range(Np):
                    if valid_u8[p] != 0:
                        v = float(X_flat[b, p])
                        if not np.isfinite(v):
                            bad_out[b, p] = 1
                            for sl in range(k_max):
                                w_sl = pix_wnorm[p, sl]
                                if w_sl != 0.0:
                                    den_out[b, pix_bins[p, sl]] -= w_sl
                continue

            sums = np.zeros(n_rbins, dtype=np.float64)
            sq = np.zeros(n_rbins, dtype=np.float64)
            c1 = np.zeros(n_rbins, dtype=np.int32)
            for p in range(Np):
                if valid_u8[p] != 0:
                    v = float(X_flat[b, p])
                    if not np.isfinite(v):
                        bad_out[b, p] = 1
                        for sl in range(k_max):
                            w_sl = pix_wnorm[p, sl]
                            if w_sl != 0.0:
                                den_out[b, pix_bins[p, sl]] -= w_sl
                    else:
                        rb = r_bin[p]
                        sums[rb] += v
                        sq[rb] += v * v
                        c1[rb] += 1

            mu = np.zeros(n_rbins, dtype=np.float64)
            sig = np.zeros(n_rbins, dtype=np.float64)
            for r in range(n_rbins):
                c = c1[r]
                if c > 0:
                    m = sums[r] / c
                    mu[r] = m
                    if c > 1:
                        vr = (sq[r] - sums[r] * m) / (c - 1)
                        sig[r] = np.sqrt(vr) if vr > 0.0 else 0.0

            c2 = c1.copy()
            s2 = sums.copy()
            sq2 = sq.copy()
            for p in range(Np):
                if valid_u8[p] != 0 and bad_out[b, p] == 0:
                    rb = r_bin[p]
                    v = float(X_flat[b, p])
                    ex = 3.0 * sig[rb]
                    if ex < min_excess:
                        ex = min_excess
                    if v > mu[rb] + ex:
                        c2[rb] -= 1
                        s2[rb] -= v
                        sq2[rb] -= v * v

            mu2 = np.zeros(n_rbins, dtype=np.float64)
            eff_sig = np.zeros(n_rbins, dtype=np.float64)
            for r in range(n_rbins):
                c = c2[r]
                if c > 0:
                    m = s2[r] / c
                    mu2[r] = m
                    vr = (sq2[r] - s2[r] * m) / (c - 1) if c > 1 else 0.0
                    s = np.sqrt(vr) if vr > 0.0 else 0.0
                    ps = np.sqrt(m if m > 1.0 else 1.0)
                    eff_sig[r] = s if s > ps else ps
                else:
                    eff_sig[r] = 1.0

            zc = 0
            for p in range(Np):
                if valid_u8[p] != 0 and bad_out[b, p] == 0:
                    rb = r_bin[p]
                    if r_cnt_static[rb] >= 8:
                        v = float(X_flat[b, p])
                        ex = sigma_thresh * eff_sig[rb]
                        if ex < min_excess:
                            ex = min_excess
                        if v > mu2[rb] + ex:
                            bad_out[b, p] = 1
                            zc += 1
                            for sl in range(k_max):
                                w_sl = pix_wnorm[p, sl]
                                if w_sl != 0.0:
                                    den_out[b, pix_bins[p, sl]] -= w_sl
            n_zing[b] = zc

        return bad_out, n_zing, den_out


def numba_radial_zinger_sparse_delta(
    X_flat: np.ndarray,
    r_bin: np.ndarray,
    valid_u8: np.ndarray,
    r_cnt_static: np.ndarray,
    n_rbins: int,
    pix_bins: np.ndarray,
    pix_wnorm: np.ndarray,
    den_static: np.ndarray,
    sigma_thresh: float = 5.5,
    min_excess: float = 2.0,
    do_zinger: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Multi-core Numba SIMD 2-pass radial zinger detection + non-finite mask +
    exact ``O(N_zinger)`` sparse-delta denominator update in host RAM.
    """
    X_c = np.ascontiguousarray(X_flat)
    if _HAS_NUMBA:
        return _numba_zinger_sparse_delta_jit(
            X_c, r_bin, valid_u8, r_cnt_static, int(n_rbins),
            pix_bins, pix_wnorm, den_static, float(sigma_thresh), float(min_excess), bool(do_zinger),
        )

    # Pure-NumPy fallback when numba is unavailable
    B_n, Np = X_c.shape
    bad_out = np.zeros((B_n, Np), dtype=np.uint8)
    n_zing = np.zeros(B_n, dtype=np.int32)
    den_out = np.broadcast_to(den_static[None, :], (B_n, den_static.shape[0])).copy()
    valid_b = valid_u8 != 0
    for b in range(B_n):
        row = X_c[b].astype(np.float64, copy=False)
        bad_f = valid_b & (~np.isfinite(row))
        if do_zinger:
            ok = valid_b & np.isfinite(row)
            ok_idx = np.where(ok)[0]
            rb_ok = r_bin[ok_idx]
            vals = row[ok_idx]
            cnt = np.bincount(rb_ok, minlength=n_rbins).astype(np.float64)
            s1 = np.bincount(rb_ok, weights=vals, minlength=n_rbins)
            sq1 = np.bincount(rb_ok, weights=vals * vals, minlength=n_rbins)
            mu = np.divide(s1, np.maximum(cnt, 1.0))
            var = np.maximum((sq1 - s1 * mu) / np.maximum(cnt - 1.0, 1.0), 0.0)
            sig = np.sqrt(var)
            cand = vals > (mu[rb_ok] + np.maximum(3.0 * sig[rb_ok], min_excess))
            if np.any(cand):
                rc = rb_ok[cand]
                vc = vals[cand]
                cnt2 = np.maximum(cnt - np.bincount(rc, minlength=n_rbins), 1.0)
                s2 = s1 - np.bincount(rc, weights=vc, minlength=n_rbins)
                sq2 = sq1 - np.bincount(rc, weights=vc * vc, minlength=n_rbins)
                mu2 = s2 / cnt2
                sig2 = np.sqrt(np.maximum((sq2 - s2 * mu2) / np.maximum(cnt2 - 1.0, 1.0), 0.0))
            else:
                mu2, sig2 = mu, sig
            eff_sig = np.maximum(sig2, np.sqrt(np.maximum(mu2, 1.0)))
            thr = mu2[rb_ok] + np.maximum(sigma_thresh * eff_sig[rb_ok], min_excess)
            is_z = (r_cnt_static[rb_ok] >= 8) & (vals > thr)
            bad_z = np.zeros(Np, dtype=bool)
            bad_z[ok_idx[is_z]] = True
            n_zing[b] = int(np.sum(bad_z))
            bad_all = bad_f | bad_z
        else:
            bad_all = bad_f
        bad_out[b] = bad_all.astype(np.uint8)
        hit_p = np.where(bad_all)[0]
        for p in hit_p:
            for sl in range(pix_bins.shape[1]):
                w_sl = pix_wnorm[p, sl]
                if w_sl != 0.0:
                    den_out[b, pix_bins[p, sl]] -= w_sl
    return bad_out, n_zing, den_out


# ---------- Zero-Copy Unified-Memory OpenCL 1D & 2D CSR Engine ----------

_OPENCL_CSR_KERNELS = r"""
#define BUILD_WG64_TILE8(NAME, IN_TYPE) \
__kernel void NAME( \
    __global const int* ptr, \
    __global const int* idx, \
    __global const float* val, \
    __global const uchar* valid_static, \
    __global const uchar* bad_dyn, \
    __global const IN_TYPE* X, \
    __global float* out_num, \
    __global float* out_var, \
    const int B, \
    const int Npix, \
    const int n_bins, \
    const int has_dyn, \
    const float dark_c \
) { \
    const int lid = get_local_id(0); \
    const int k = get_group_id(0); \
    const int b0 = get_group_id(1) * 8; \
    if (k >= n_bins) return; \
    float s[8]; \
    float v[8]; \
    for (int m = 0; m < 8; ++m) { s[m] = 0.0f; v[m] = 0.0f; } \
    const int start = ptr[k]; \
    const int end = ptr[k + 1]; \
    for (int j = start + lid; j < end; j += 64) { \
        const int p = idx[j]; \
        if (valid_static[p] == 0) continue; \
        const float w = val[j]; \
        const float w2 = w * w; \
        for (int m = 0; m < 8; ++m) { \
            const int b = b0 + m; \
            if (b < B) { \
                const long off = (long)b * (long)Npix + (long)p; \
                if (has_dyn == 0 || bad_dyn[off] == 0) { \
                    const float x = (float)X[off] - dark_c; \
                    s[m] += w * x; \
                    v[m] += w2 * fmax(x,1.0f); \
                } \
            } \
        } \
    } \
    __local float l_num[8][64]; \
    __local float l_var[8][64]; \
    for (int m = 0; m < 8; ++m) { l_num[m][lid] = s[m]; l_var[m][lid] = v[m]; } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (int stride = 32; stride > 0; stride >>= 1) { \
        if (lid < stride) { \
            for (int m = 0; m < 8; ++m) { \
                l_num[m][lid] += l_num[m][lid + stride]; \
                l_var[m][lid] += l_var[m][lid + stride]; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (lid < 8 && (b0 + lid) < B) { \
        const long oi = (long)(b0 + lid) * (long)n_bins + (long)k; \
        out_num[oi] = l_num[lid][0]; \
        out_var[oi] = l_var[lid][0]; \
    } \
}

#define BUILD_1T_TILE4(NAME, IN_TYPE) \
__kernel void NAME( \
    __global const int* ptr, \
    __global const int* idx, \
    __global const float* val, \
    __global const uchar* valid_static, \
    __global const uchar* bad_dyn, \
    __global const IN_TYPE* X, \
    __global float* out_num, \
    __global float* out_var, \
    const int B, \
    const int Npix, \
    const int n_bins, \
    const int has_dyn, \
    const float dark_c \
) { \
    const int k = get_global_id(0); \
    const int b0 = get_global_id(1) * 4; \
    if (k >= n_bins) return; \
    float s0=0.0f, s1=0.0f, s2=0.0f, s3=0.0f; \
    float v0=0.0f, v1=0.0f, v2=0.0f, v3=0.0f; \
    const int start = ptr[k]; \
    const int end = ptr[k + 1]; \
    for (int j = start; j < end; ++j) { \
        const int p = idx[j]; \
        if (valid_static[p] == 0) continue; \
        const float w = val[j]; \
        const float w2 = w * w; \
        if (b0 < B) { \
            const long o0 = (long)b0 * (long)Npix + (long)p; \
            if (has_dyn == 0 || bad_dyn[o0] == 0) { float x = (float)X[o0] - dark_c; s0 += w*x; v0 += w2*fmax(x,1.0f); } \
        } \
        if (b0 + 1 < B) { \
            const long o1 = (long)(b0+1) * (long)Npix + (long)p; \
            if (has_dyn == 0 || bad_dyn[o1] == 0) { float x = (float)X[o1] - dark_c; s1 += w*x; v1 += w2*fmax(x,1.0f); } \
        } \
        if (b0 + 2 < B) { \
            const long o2 = (long)(b0+2) * (long)Npix + (long)p; \
            if (has_dyn == 0 || bad_dyn[o2] == 0) { float x = (float)X[o2] - dark_c; s2 += w*x; v2 += w2*fmax(x,1.0f); } \
        } \
        if (b0 + 3 < B) { \
            const long o3 = (long)(b0+3) * (long)Npix + (long)p; \
            if (has_dyn == 0 || bad_dyn[o3] == 0) { float x = (float)X[o3] - dark_c; s3 += w*x; v3 += w2*fmax(x,1.0f); } \
        } \
    } \
    if (b0 < B)     { const long oi = (long)b0 * (long)n_bins + (long)k;     out_num[oi] = s0; out_var[oi] = v0; } \
    if (b0 + 1 < B) { const long oi = (long)(b0+1) * (long)n_bins + (long)k; out_num[oi] = s1; out_var[oi] = v1; } \
    if (b0 + 2 < B) { const long oi = (long)(b0+2) * (long)n_bins + (long)k; out_num[oi] = s2; out_var[oi] = v2; } \
    if (b0 + 3 < B) { const long oi = (long)(b0+3) * (long)n_bins + (long)k; out_num[oi] = s3; out_var[oi] = v3; } \
}

BUILD_WG64_TILE8(csr_spmm_wg64_tile8_i32, int)
BUILD_WG64_TILE8(csr_spmm_wg64_tile8_f32, float)
BUILD_1T_TILE4(csr_spmm_1t_tile4_i32, int)
BUILD_1T_TILE4(csr_spmm_1t_tile4_f32, float)
"""


class ZeroCopyOpenCLIntegrator:
    """
    Unified-memory Zero-Copy OpenCL 1D & 2D CSR integrator for integrated GPUs
    (Intel Graphics, AMD Radeon iGPUs) paired with multi-core Numba SIMD zinger filtering.
    """

    def __init__(
        self,
        ai: Any,
        image_shape: tuple[int, int],
        mode: str = "1d",
        npt: int = 260,
        npt_rad: int = 360,
        npt_azim: int = 180,
        unit: str = "q_A^-1",
        radial_range: tuple[float, float] | None = None,
        azimuth_range: tuple[float, float] | None = None,
        static_mask: np.ndarray | None = None,
        polarization_factor: float | None = 0.95,
        correct_solid_angle: bool = True,
        n_radial_bins: int = 160,
        device_preference: str = "igpu",
        allow_dgpu_fallback: bool = False,
    ) -> None:
        self.ai = ai
        self.image_shape = (int(image_shape[0]), int(image_shape[1]))
        self.n_pixels = self.image_shape[0] * self.image_shape[1]
        self.mode = str(mode).lower()
        if self.mode not in ("1d", "2d"):
            raise ValueError(f"mode must be '1d' or '2d', got {mode!r}.")
        self.npt = int(npt)
        self.npt_rad = int(npt_rad)
        self.npt_azim = int(npt_azim)
        self.unit = str(unit)
        self.radial_range = radial_range
        self.azimuth_range = tuple(azimuth_range) if azimuth_range is not None else None
        self.polarization_factor = polarization_factor
        self.correct_solid_angle = bool(correct_solid_angle)
        self.n_radial_bins = max(int(n_radial_bins), 16)

        use_mask = None
        if static_mask is not None and np.asarray(static_mask).shape == self.image_shape:
            use_mask = np.asarray(static_mask, dtype=bool)
            self.mask_status = "applied"
        elif static_mask is not None:
            self.mask_status = "shape_mismatch_not_applied"
        else:
            self.mask_status = "none"

        dummy = np.ones(self.image_shape, dtype=np.float32)
        if self.mode == "1d":
            kw: dict[str, Any] = {
                "npt": self.npt,
                "unit": self.unit,
                "method": ("bbox", "csr", "cython"),
                "correctSolidAngle": self.correct_solid_angle,
                "mask": use_mask,
                "error_model": "poisson",
            }
            if polarization_factor is not None:
                kw["polarization_factor"] = float(polarization_factor)
            if radial_range is not None:
                kw["radial_range"] = tuple(radial_range)
            res = ai.integrate1d(dummy, **kw)
            self.q = np.asarray(res.radial, dtype=np.float64)
            self.chi_deg: np.ndarray | None = None
            self.n_bins = self.npt
            matches = [
                v.engine
                for k, v in ai.engines.items()
                if getattr(k, "dim", 1) == 1 and hasattr(v.engine, "lut") and len(v.engine.lut[2]) == self.n_bins + 1
            ]
        else:
            kw2: dict[str, Any] = {
                "npt_rad": self.npt_rad,
                "npt_azim": self.npt_azim,
                "unit": self.unit,
                "method": ("bbox", "csr", "cython"),
                "correctSolidAngle": self.correct_solid_angle,
                "mask": use_mask,
            }
            if polarization_factor is not None:
                kw2["polarization_factor"] = float(polarization_factor)
            if radial_range is not None:
                kw2["radial_range"] = tuple(radial_range)
            if self.azimuth_range is not None:
                kw2["azimuth_range"] = self.azimuth_range
            res = ai.integrate2d(dummy, **kw2)
            self.q = np.asarray(res.radial, dtype=np.float64)
            self.chi_deg = np.asarray(res.azimuthal, dtype=np.float64)
            self.n_bins = self.npt_rad * self.npt_azim
            matches = [
                v.engine
                for k, v in ai.engines.items()
                if getattr(k, "dim", 2) == 2 and hasattr(v.engine, "lut") and len(v.engine.lut[2]) == self.n_bins + 1
            ]

        if not matches:
            raise RuntimeError(f"Could not locate pyFAI {self.mode} CSR LUT engine.")
        data, indices, indptr = matches[0].lut
        data64 = np.asarray(data, dtype=np.float64)
        idx64 = np.asarray(indices, dtype=np.int64)
        ptr64 = np.asarray(indptr, dtype=np.int64)
        self.avg_nnz_per_bin = float(data64.size) / max(self.n_bins, 1)

        # Normalization & static validity
        norm_px = np.ones(self.image_shape, dtype=np.float64)
        if self.correct_solid_angle:
            norm_px *= np.asarray(ai.solidAngleArray(self.image_shape), dtype=np.float64)
        if self.polarization_factor is not None:
            norm_px *= np.asarray(ai.polarization(self.image_shape, factor=float(self.polarization_factor)), dtype=np.float64)
        valid_static = np.ones(self.image_shape, dtype=bool)
        if use_mask is not None:
            valid_static = ~use_mask
            norm_px = np.where(valid_static, norm_px, 0.0)
        norm_flat = norm_px.ravel()
        self._valid_u8 = valid_static.ravel().astype(np.uint8)

        # Build sparse-delta tables for exact O(N_zinger) denominator updates
        from .gpu_csr_integrator import _build_sparse_delta_tables
        pb, pw, km = _build_sparse_delta_tables(data64, idx64, ptr64, norm_flat, self.n_bins, self.n_pixels)
        self._pix_bins = np.ascontiguousarray(pb, dtype=np.int32)
        self._pix_wnorm = np.ascontiguousarray(pw, dtype=np.float64)
        self._k_max = km
        W_csr = csr_matrix((data64, idx64, ptr64), shape=(self.n_bins, self.n_pixels))
        self._den_static = np.ascontiguousarray(W_csr @ norm_flat, dtype=np.float64)

        # Precompute radial bins for Numba zinger filter
        r_arr = np.asarray(ai.rArray(self.image_shape), dtype=np.float64)
        edges = np.linspace(float(np.nanmin(r_arr)), float(np.nanmax(r_arr)) + 1e-12, self.n_radial_bins + 1)
        self._r_bin = np.ascontiguousarray(np.clip(np.digitize(r_arr, edges) - 1, 0, self.n_radial_bins - 1).ravel(), dtype=np.int32)
        self._r_cnt_static = np.bincount(self._r_bin[valid_static.ravel()], minlength=self.n_radial_bins).astype(np.int32)

        # Initialize OpenCL context, queue, static buffers & cached cl.Kernel handles
        plat, dev, is_um = _find_opencl_igpu_device(device_preference=device_preference, allow_dgpu_fallback=allow_dgpu_fallback)
        self.platform_name = str(plat.name).strip()
        self.device_name = str(dev.name).strip()
        self.unified_memory = bool(is_um)
        self.backend_name = "igpu"
        self.device_description = f"opencl:{self.device_name} (unified={self.unified_memory})"
        self._ctx = _cl.Context([dev])
        self._queue = _cl.CommandQueue(self._ctx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._prg = _cl.Program(self._ctx, _OPENCL_CSR_KERNELS).build()
        self._kernels = {
            "wg64_i32": _cl.Kernel(self._prg, "csr_spmm_wg64_tile8_i32"),
            "wg64_f32": _cl.Kernel(self._prg, "csr_spmm_wg64_tile8_f32"),
            "t1_i32": _cl.Kernel(self._prg, "csr_spmm_1t_tile4_i32"),
            "t1_f32": _cl.Kernel(self._prg, "csr_spmm_1t_tile4_f32"),
        }
        self._use_wg64 = self.avg_nnz_per_bin >= 128.0

        mf = _cl.mem_flags
        self._b_ptr = _cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(ptr64, dtype=np.int32))
        self._b_idx = _cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(idx64, dtype=np.int32))
        self._b_val = _cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(data64, dtype=np.float32))
        self._b_vst = _cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=self._valid_u8)
        self._b_bad0 = _cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.zeros(1, dtype=np.uint8))
        self._cached_out_bytes = 0
        self._b_num: Any = None
        self._b_var: Any = None

    def _ensure_out_buffers(self, nbytes: int) -> None:
        if nbytes > self._cached_out_bytes or self._b_num is None:
            mf = _cl.mem_flags
            self._b_num = _cl.Buffer(self._ctx, mf.WRITE_ONLY, nbytes)
            self._b_var = _cl.Buffer(self._ctx, mf.WRITE_ONLY, nbytes)
            self._cached_out_bytes = nbytes

    def _launch_kernel(self, arr_flat: np.ndarray, bad_u8: np.ndarray | None, dark_current: float) -> tuple[np.ndarray, np.ndarray]:
        B = int(arr_flat.shape[0])
        is_i32 = arr_flat.dtype == np.int32
        mf = _cl.mem_flags
        x_flag = mf.READ_ONLY | (mf.USE_HOST_PTR if self.unified_memory else mf.COPY_HOST_PTR)
        b_x = _cl.Buffer(self._ctx, x_flag, hostbuf=arr_flat)
        has_dyn = 1 if bad_u8 is not None else 0
        b_bad = _cl.Buffer(self._ctx, x_flag, hostbuf=bad_u8) if bad_u8 is not None else self._b_bad0

        nbytes = B * self.n_bins * 4
        self._ensure_out_buffers(nbytes)
        out_num = np.empty((B, self.n_bins), dtype=np.float32)
        out_var = np.empty((B, self.n_bins), dtype=np.float32)

        if self._use_wg64:
            knl = self._kernels["wg64_i32" if is_i32 else "wg64_f32"]
            ng_b = (B + 7) // 8
            knl(
                self._queue, (self.n_bins * 64, ng_b), (64, 1),
                self._b_ptr, self._b_idx, self._b_val, self._b_vst, b_bad, b_x,
                self._b_num, self._b_var,
                np.int32(B), np.int32(self.n_pixels), np.int32(self.n_bins), np.int32(has_dyn), np.float32(dark_current),
            )
        else:
            knl = self._kernels["t1_i32" if is_i32 else "t1_f32"]
            ng_b = (B + 3) // 4
            knl(
                self._queue, (self.n_bins, ng_b), None,
                self._b_ptr, self._b_idx, self._b_val, self._b_vst, b_bad, b_x,
                self._b_num, self._b_var,
                np.int32(B), np.int32(self.n_pixels), np.int32(self.n_bins), np.int32(has_dyn), np.float32(dark_current),
            )

        _cl.enqueue_copy(self._queue, out_num, self._b_num)
        _cl.enqueue_copy(self._queue, out_var, self._b_var)
        self._queue.finish()
        return out_num, out_var

    def integrate_batch(
        self,
        images: np.ndarray,
        norm_factor: float = 1.0,
        dark_current: float = 0.0,
        clip_negative: bool = False,
        enable_gpu_zinger: bool = False,
        zinger_sigma_thresh: float = 5.5,
        zinger_min_excess: float = 2.0,
    ) -> Any:
        """Integrate ``(B, H, W)`` using zero-copy unified memory on integrated GPU."""
        from .gpu_csr_integrator import GPUCake2DBatchResult, GPUCSRBatchResult

        arr = np.asarray(images)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.shape[1:] != self.image_shape:
            raise ValueError(f"Expected image shape {self.image_shape}, got {arr.shape[1:]}.")
        B = int(arr.shape[0])

        # Preserve exact int32 zero-copy path; otherwise convert cleanly to contiguous float32
        if arr.dtype == np.int32:
            arr_flat = np.ascontiguousarray(arr.reshape(B, self.n_pixels))
            is_float = False
        else:
            arr_flat = np.ascontiguousarray(arr.reshape(B, self.n_pixels), dtype=np.float32)
            is_float = True

        bad_u8: np.ndarray | None = None
        if enable_gpu_zinger or is_float:
            need_run = enable_gpu_zinger or (is_float and (not bool(np.all(np.isfinite(arr_flat)))))
            if need_run:
                bad_u8, n_zing, den_mat = numba_radial_zinger_sparse_delta(
                    arr_flat, self._r_bin, self._valid_u8, self._r_cnt_static,
                    self.n_radial_bins, self._pix_bins, self._pix_wnorm, self._den_static,
                    sigma_thresh=zinger_sigma_thresh, min_excess=zinger_min_excess,
                    do_zinger=bool(enable_gpu_zinger),
                )
            else:
                n_zing = np.zeros(B, dtype=np.int32)
                den_mat = self._den_static[None, :]
        else:
            n_zing = np.zeros(B, dtype=np.int32)
            den_mat = self._den_static[None, :]

        out_num, out_var = self._launch_kernel(arr_flat, bad_u8, dark_current=dark_current)
        zero_den = den_mat <= 1e-12
        safe_den = np.where(zero_den, 1.0, den_mat)
        nf = float(norm_factor)
        I_flat = np.where(zero_den, 0.0, (out_num.astype(np.float64) / safe_den) * nf)
        sig_flat = np.where(zero_den, 0.0, (np.sqrt(np.maximum(out_var.astype(np.float64), 0.0)) / safe_den) * abs(nf))
        if clip_negative:
            I_flat = np.maximum(I_flat, 0.0)

        meta = {
            "mask_status": self.mask_status,
            "clip_negative": bool(clip_negative),
            "gpu_zinger": bool(enable_gpu_zinger),
            "unified_memory_zero_copy": self.unified_memory,
            "kernel_topology": "wg64_tile8" if self._use_wg64 else "1t_tile4",
            "sparse_delta_kmax": self._k_max,
        }
        if self.mode == "1d":
            return GPUCSRBatchResult(
                q=self.q.copy(),
                intensity=I_flat,
                sigma_i=sig_flat,
                n_zingers=n_zing,
                device=self.device_description,
                dtype="int32_zero_copy" if not is_float else "float32_zero_copy",
                n_frames=B,
                metadata=meta,
            )
        I_cake = np.ascontiguousarray(I_flat.reshape(B, self.npt_rad, self.npt_azim).transpose(0, 2, 1))
        s_cake = np.ascontiguousarray(sig_flat.reshape(B, self.npt_rad, self.npt_azim).transpose(0, 2, 1))
        v_mat = np.broadcast_to(~zero_den, (B, self.n_bins))
        v_cake = np.ascontiguousarray(v_mat.reshape(B, self.npt_rad, self.npt_azim).transpose(0, 2, 1))
        return GPUCake2DBatchResult(
            q=self.q.copy(),
            chi_deg=self.chi_deg.copy(),
            intensity_2d=I_cake,
            sigma_2d=s_cake,
            valid_mask=v_cake,
            n_zingers=n_zing,
            device=self.device_description,
            dtype="int32_zero_copy" if not is_float else "float32_zero_copy",
            n_frames=B,
            metadata=meta,
        )

    def benchmark_kernel_fps(self, images_batch: np.ndarray, n_iters: int = 15) -> float:
        """Measure pure OpenCL iGPU kernel FPS (host buffer already mapped)."""
        arr = np.asarray(images_batch)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        B = int(arr.shape[0])
        arr_flat = np.ascontiguousarray(arr.reshape(B, self.n_pixels), dtype=np.int32 if arr.dtype == np.int32 else np.float32)
        is_i32 = arr_flat.dtype == np.int32
        mf = _cl.mem_flags
        x_flag = mf.READ_ONLY | (mf.USE_HOST_PTR if self.unified_memory else mf.COPY_HOST_PTR)
        b_x = _cl.Buffer(self._ctx, x_flag, hostbuf=arr_flat)
        self._ensure_out_buffers(B * self.n_bins * 4)

        if self._use_wg64:
            knl = self._kernels["wg64_i32" if is_i32 else "wg64_f32"]
            gs, ls = (self.n_bins * 64, (B + 7) // 8), (64, 1)
        else:
            knl = self._kernels["t1_i32" if is_i32 else "t1_f32"]
            gs, ls = (self.n_bins, (B + 3) // 4), None

        for _ in range(3):
            knl(
                self._queue, gs, ls,
                self._b_ptr, self._b_idx, self._b_val, self._b_vst, self._b_bad0, b_x,
                self._b_num, self._b_var,
                np.int32(B), np.int32(self.n_pixels), np.int32(self.n_bins), np.int32(0), np.float32(0.0),
            )
        self._queue.finish()

        t0 = time.perf_counter()
        for _ in range(int(n_iters)):
            knl(
                self._queue, gs, ls,
                self._b_ptr, self._b_idx, self._b_val, self._b_vst, self._b_bad0, b_x,
                self._b_num, self._b_var,
                np.int32(B), np.int32(self.n_pixels), np.int32(self.n_bins), np.int32(0), np.float32(0.0),
            )
        self._queue.finish()
        dt = max(time.perf_counter() - t0, 1e-9)
        return float((int(n_iters) * B) / dt)

    def integrate_single(
        self,
        img: np.ndarray,
        norm_factor: float = 1.0,
        dark_current: float = 0.0,
        clip_negative: bool = False,
        enable_gpu_zinger: bool = False,
        source_name: str = "",
    ) -> ReductionResult:
        br = self.integrate_batch(
            img, norm_factor=norm_factor, dark_current=dark_current,
            clip_negative=clip_negative, enable_gpu_zinger=enable_gpu_zinger,
        )
        return ReductionResult(
            q=br.q,
            intensity=br.intensity[0],
            sigma_i=br.sigma_i[0],
            metadata={
                "source_name": source_name,
                "backend": f"ZeroCopyOpenCLIntegrator({self.device_name})",
                "mask_status": self.mask_status,
                "clip_negative": bool(clip_negative),
                "n_zingers": int(br.n_zingers[0]),
            },
        )

    def integrate_single_cake(
        self,
        img: np.ndarray,
        clip_negative: bool = False,
        enable_gpu_zinger: bool = False,
    ) -> Cake2DResult:
        br = self.integrate_batch(img, clip_negative=clip_negative, enable_gpu_zinger=enable_gpu_zinger)
        return Cake2DResult(
            q=br.q,
            chi_deg=br.chi_deg,
            intensity_2d=br.intensity_2d[0],
            unit=self.unit,
            mask_status=self.mask_status,
        )


# ---------- Three-Tier Adaptive Façade ----------

class AdaptiveCSRIntegrator:
    """
    Automatic three-tier CSR azimuthal integrator selecting:
      ``cuda`` (NVIDIA dGPU) -> ``igpu`` (OpenCL zero-copy unified memory) ->
      ``xpu`` / ``mps`` (Intel / Apple Silicon) -> ``cpu`` (Numba SIMD multi-core).
    """

    def __init__(
        self,
        ai: Any,
        image_shape: tuple[int, int],
        backend: str = "auto",
        mode: str = "1d",
        npt: int = 260,
        npt_rad: int = 360,
        npt_azim: int = 180,
        unit: str = "q_A^-1",
        radial_range: tuple[float, float] | None = None,
        azimuth_range: tuple[float, float] | None = None,
        static_mask: np.ndarray | None = None,
        polarization_factor: float | None = 0.95,
        correct_solid_angle: bool = True,
        n_radial_bins: int = 160,
    ) -> None:
        from .gpu_csr_integrator import TorchCake2DIntegrator, TorchCSRIntegrator

        self.mode = str(mode).lower()
        req = str(backend).strip().lower()
        if req == "auto":
            req = probe_hardware_tiers()["recommended_backend"]

        if req == "igpu":
            # Prefer OpenCL zero-copy unified memory on Intel/AMD; fall back to MPS/XPU on Mac/Intel
            try:
                self._impl: Any = ZeroCopyOpenCLIntegrator(
                    ai, image_shape, mode=self.mode, npt=npt, npt_rad=npt_rad, npt_azim=npt_azim,
                    unit=unit, radial_range=radial_range, azimuth_range=azimuth_range,
                    static_mask=static_mask, polarization_factor=polarization_factor,
                    correct_solid_angle=correct_solid_angle, n_radial_bins=n_radial_bins,
                    device_preference="igpu",
                )
                self.backend_name = "igpu"
                self.device_description = self._impl.device_description
                return
            except Exception:
                req = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"

        dev_str = req if req in ("cuda", "xpu", "mps", "cpu") else "cpu"
        if self.mode == "1d":
            self._impl = TorchCSRIntegrator(
                ai, image_shape, npt=npt, unit=unit, radial_range=radial_range,
                static_mask=static_mask, polarization_factor=polarization_factor,
                correct_solid_angle=correct_solid_angle, n_radial_bins=n_radial_bins,
                device=dev_str, dtype=torch.float32,
            )
        else:
            self._impl = TorchCake2DIntegrator(
                ai, image_shape, npt_rad=npt_rad, npt_azim=npt_azim, unit=unit,
                radial_range=radial_range, azimuth_range=azimuth_range,
                static_mask=static_mask, polarization_factor=polarization_factor,
                correct_solid_angle=correct_solid_angle, n_radial_bins=n_radial_bins,
                device=dev_str, dtype=torch.float32,
            )
        self.backend_name = dev_str
        self.device_description = str(self._impl.device)

    @property
    def q(self) -> np.ndarray:
        return self._impl.q

    @property
    def chi_deg(self) -> np.ndarray | None:
        return getattr(self._impl, "chi_deg", None)

    def integrate_batch(self, images: np.ndarray, **kwargs: Any) -> Any:
        return self._impl.integrate_batch(images, **kwargs)

    def integrate_single(self, img: np.ndarray, **kwargs: Any) -> ReductionResult:
        return self._impl.integrate_single(img, **kwargs)

    def integrate_single_cake(self, img: np.ndarray, **kwargs: Any) -> Cake2DResult:
        return self._impl.integrate_single_cake(img, **kwargs)

    def benchmark_kernel_fps(self, images_batch: np.ndarray, n_iters: int = 15) -> float:
        return float(self._impl.benchmark_kernel_fps(images_batch, n_iters=n_iters))
