# -*- coding: utf-8 -*-
"""
Streaming Replay & Full-Dataset Throughput Benchmark Utilities (`synxs2.streaming.replay_bench`).

Replays entire real detector folders (e.g., 2,520 POPC / 2,520 water / 2,520 empty = 7,560 frames)
through ``OnlineStreamingPipeline`` while collecting stage latencies, peak RAM (`tracemalloc`),
per-frame zinger statistics, and time-binned block averages for radiation-drift tracking.
"""

from __future__ import annotations

import glob
import os
import threading
import tracemalloc
from dataclasses import dataclass
from typing import Any

import numpy as np

from .live_pipeline import LiveStreamConfig, OnlineStreamingPipeline, StreamEvent, StreamMetrics


@dataclass
class StreamingBenchmarkReport:
    """Summary of a full-folder streaming replay benchmark."""

    label: str
    n_files: int
    metrics: StreamMetrics
    peak_memory_mb: float
    q: np.ndarray
    block_means: np.ndarray            # (n_blocks, n_q)
    block_stds: np.ndarray             # (n_blocks, n_q)
    block_frame_counts: np.ndarray     # (n_blocks,)
    frame_totals: np.ndarray           # (n_frames,)
    frame_zingers: np.ndarray          # (n_frames,)
    frame_latencies_ms: np.ndarray     # (n_frames,)
    high_q_means: np.ndarray           # (n_frames,)
    global_mean: np.ndarray            # (n_q,)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "n_files": self.n_files,
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "metrics": self.metrics.to_dict(),
            "n_blocks": int(self.block_means.shape[0]),
            "mean_zingers_per_frame": round(float(np.mean(self.frame_zingers)), 3) if self.frame_zingers.size else 0.0,
            "max_zingers_per_frame": int(np.max(self.frame_zingers)) if self.frame_zingers.size else 0,
            "drift_rel_pct": round(
                float((np.mean(self.frame_totals[-max(1, self.frame_totals.size // 10):]) - np.mean(self.frame_totals[:max(1, self.frame_totals.size // 10)]))
                      / max(abs(np.mean(self.frame_totals[:max(1, self.frame_totals.size // 10)])), 1e-12) * 100.0),
                3,
            ) if self.frame_totals.size >= 10 else 0.0,
        }


def run_folder_stream_replay(
    folder: str,
    ai: Any,
    static_mask: np.ndarray | None = None,
    config: LiveStreamConfig | None = None,
    label: str = "stream",
    patterns: tuple[str, ...] = ("*.tif", "*.tiff", "*.cbf", "*.edf"),
    max_frames: int | None = None,
    n_blocks: int = 12,
    high_q_range: tuple[float, float] = (0.30, 0.54),
    track_memory: bool = True,
) -> StreamingBenchmarkReport:
    """
    Replay all matching 2D detector frames in ``folder`` through ``OnlineStreamingPipeline``.

    Computes exact online time-binned averages without storing all raw 2D images in memory.
    """
    files: list[str] = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(folder, pat)))
    files = sorted(set(files))
    if max_frames is not None:
        files = files[: int(max_frames)]
    if not files:
        raise FileNotFoundError(f"No detector files matching {patterns} found in {folder}")

    n_files = len(files)
    n_blk = max(1, min(int(n_blocks), n_files))
    cfg = config or LiveStreamConfig()
    # Keep ring buffer compact so 2,520+ frames stay lean in RAM
    if cfg.ring_buffer_size > 200:
        cfg = LiveStreamConfig(**{**cfg.__dict__, "ring_buffer_size": 128})

    lock = threading.Lock()
    frame_totals = np.full(n_files, np.nan, dtype=np.float64)
    frame_zingers = np.zeros(n_files, dtype=np.int32)
    frame_lats = np.full(n_files, np.nan, dtype=np.float64)
    high_q_means = np.full(n_files, np.nan, dtype=np.float64)
    block_sum = np.zeros((n_blk, cfg.npt), dtype=np.float64)
    block_sq = np.zeros((n_blk, cfg.npt), dtype=np.float64)
    block_cnt = np.zeros(n_blk, dtype=np.int64)
    global_sum = np.zeros(cfg.npt, dtype=np.float64)
    global_cnt = 0
    q_ref: list[np.ndarray] = []

    def _on_event(ev: StreamEvent) -> None:
        nonlocal global_cnt, global_sum
        idx = ev.seq_id
        if idx < 0 or idx >= n_files:
            return
        bi = min(n_blk - 1, int(idx * n_blk // n_files))
        I = np.asarray(ev.intensity, dtype=np.float64)
        fin = np.isfinite(I)
        I_z = np.where(fin, I, 0.0)
        with lock:
            if not q_ref:
                q_ref.append(np.asarray(ev.q, dtype=np.float64).copy())
            q_arr = q_ref[0]
            frame_totals[idx] = ev.total_intensity
            frame_zingers[idx] = ev.n_zingers
            frame_lats[idx] = ev.latency_ms
            mh = (q_arr >= high_q_range[0]) & (q_arr <= high_q_range[1]) & fin
            if np.any(mh):
                high_q_means[idx] = float(np.mean(I[mh]))
            if I.size == block_sum.shape[1]:
                block_sum[bi] += I_z
                block_sq[bi] += I_z * I_z
                block_cnt[bi] += 1
                global_sum[:] += I_z
                global_cnt += 1

    use_tm = bool(track_memory and n_files <= 200)
    if use_tm:
        tracemalloc.start()
    pipe = OnlineStreamingPipeline(ai=ai, config=cfg, static_mask=static_mask, on_event=_on_event)
    pipe.start()
    for fp in files:
        pipe.enqueue_file(fp)
    pipe.stop(drain=True)
    metrics = pipe.metrics()
    peak_mb = 0.0
    if use_tm:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = float(peak_bytes) / (1024.0 * 1024.0)
    elif track_memory:
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            hproc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                peak_mb = float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            peak_mb = 0.0

    q_out = q_ref[0] if q_ref else np.empty(0, dtype=np.float64)
    denom = np.maximum(block_cnt[:, None], 1)
    block_means = block_sum / denom
    block_var = np.maximum(block_sq / denom - block_means ** 2, 0.0)
    block_stds = np.sqrt(block_var)
    global_mean = global_sum / max(global_cnt, 1)

    return StreamingBenchmarkReport(
        label=label,
        n_files=n_files,
        metrics=metrics,
        peak_memory_mb=peak_mb,
        q=q_out,
        block_means=block_means,
        block_stds=block_stds,
        block_frame_counts=block_cnt,
        frame_totals=frame_totals,
        frame_zingers=frame_zingers,
        frame_latencies_ms=frame_lats,
        high_q_means=high_q_means,
        global_mean=global_mean,
    )


def _probe_raw_tiff_strip(fp: str) -> tuple[int, int, int, tuple[int, int], np.dtype] | None:
    """
    Safely verify whether a single-page uncompressed TIFF has a contiguous raw strip
    whose bytes match ``read_2d_image(fp)[0]`` bit-for-bit.
    Returns ``(file_size, offset, bytecount, shape, dtype)`` or ``None``.
    """
    if not fp.lower().endswith((".tif", ".tiff")):
        return None
    try:
        import tifffile
        from ..io.readers import read_2d_image

        with tifffile.TiffFile(fp) as tf:
            if len(tf.pages) != 1:
                return None
            p = tf.pages[0]
            if int(p.compression) != 1 or len(p.dataoffsets) != 1 or len(p.databytecounts) != 1:
                return None
            dt = np.dtype(p.dtype)
            if dt.byteorder not in ("=", "<", "|"):
                return None
            off = int(p.dataoffsets[0])
            bc = int(p.databytecounts[0])
            shp = (int(p.shape[0]), int(p.shape[1]))
            if bc != shp[0] * shp[1] * dt.itemsize:
                return None
        fsize = os.path.getsize(fp)
        with open(fp, "rb") as fh:
            fh.seek(off)
            raw_arr = np.frombuffer(fh.read(bc), dtype=dt).reshape(shp)
        ref_arr, _ = read_2d_image(fp)
        if not np.array_equal(raw_arr, ref_arr):
            return None
        return (fsize, off, bc, shp, dt)
    except Exception:
        return None


def run_gpu_batch_stream_replay(
    folder: str,
    ai: Any,
    static_mask: np.ndarray | None = None,
    npt: int = 260,
    unit: str = "q_A^-1",
    polarization_factor: float | None = 0.95,
    correct_solid_angle: bool = True,
    clip_negative: bool = False,
    enable_gpu_zinger: bool = True,
    batch_size: int = 256,
    io_workers: int = 8,
    label: str = "gpu_stream",
    patterns: tuple[str, ...] = ("*.tif", "*.tiff", "*.cbf", "*.edf"),
    max_frames: int | None = None,
    device: str = "auto",
    n_kernel_iters: int = 25,
    use_pinned_double_buffer: bool = True,
    backend: str = "cuda",
    measure_extras: bool = True,
) -> dict[str, Any]:
    """
    Replay an entire detector folder through ``TorchCSRIntegrator`` (CUDA dGPU /
    MPS / XPU / Numba SIMD CPU) or ``ZeroCopyOpenCLIntegrator`` (unified-memory
    Intel/AMD integrated GPU) using:
      1. Verified raw uncompressed-TIFF ``readinto`` fast-path,
      2. Alternating double-buffers overlapping disk I/O with compute,
      3. On-device reduction of ``total_zingers`` and ``global_mean``.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from ..io.readers import read_2d_image
    from ..reduction.gpu_csr_integrator import TorchCSRIntegrator
    from ..reduction.hardware_backends import ZeroCopyOpenCLIntegrator, probe_hardware_tiers

    files: list[str] = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(folder, pat)))
    files = sorted(set(files))
    if max_frames is not None:
        files = files[: int(max_frames)]
    if not files:
        raise FileNotFoundError(f"No detector files matching {patterns} found in {folder}")

    img0, _ = read_2d_image(files[0])
    req_backend = str(backend).strip().lower()
    if req_backend == "auto":
        req_backend = probe_hardware_tiers()["recommended_backend"]

    n_files = len(files)
    bs = max(1, int(batch_size))
    H, W = int(img0.shape[0]), int(img0.shape[1])
    raw_meta = _probe_raw_tiff_strip(files[0])
    raw_dtype = raw_meta[4] if raw_meta is not None else np.dtype(img0.dtype)
    chunks = [files[s: s + bs] for s in range(0, n_files, bs)]

    # Fast path for OpenCL zero-copy iGPU & Numba SIMD CPU backends
    if req_backend in ("igpu", "cpu"):
        if req_backend == "igpu":
            integ_alt: Any = ZeroCopyOpenCLIntegrator(
                ai=ai, image_shape=img0.shape, mode="1d", npt=npt, unit=unit,
                static_mask=static_mask, polarization_factor=polarization_factor,
                correct_solid_angle=correct_solid_angle, device_preference="igpu",
            )
            dev_desc = integ_alt.device_description
        else:
            integ_alt = TorchCSRIntegrator(
                ai=ai, image_shape=img0.shape, npt=npt, unit=unit,
                static_mask=static_mask, polarization_factor=polarization_factor,
                correct_solid_angle=correct_solid_angle, device="cpu",
            )
            dev_desc = "cpu (numba_simd)"

        bufs = [np.empty((bs, H, W), dtype=raw_dtype) for _ in range(2)]

        def _load_one_np(args_tuple: tuple[int, str, np.ndarray]) -> None:
            idx, fp, dst = args_tuple
            if raw_meta is not None:
                exp_sz, off, _, _, _ = raw_meta
                try:
                    if os.path.getsize(fp) == exp_sz:
                        with open(fp, "rb") as fh:
                            fh.seek(off)
                            fh.readinto(dst[idx].data)
                        return
                except Exception:
                    pass
            dst[idx] = np.asarray(read_2d_image(fp)[0], dtype=raw_dtype)

        global_sum = np.zeros(npt, dtype=np.float64)
        total_zing = 0
        io_s = 0.0
        comp_s = 0.0
        first_batch: np.ndarray | None = None

        # Warm up JIT/OpenCL kernel outside timed loop
        _ = integ_alt.integrate_batch(np.zeros((min(bs, 8), H, W), dtype=raw_dtype), enable_gpu_zinger=enable_gpu_zinger)

        t_all0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, int(io_workers))) as pool, ThreadPoolExecutor(max_workers=1) as coordinator:
            def _load_chunk_np(cfiles: list[str], slot: int) -> None:
                dst = bufs[slot]
                list(pool.map(_load_one_np, [(i, fp, dst) for i, fp in enumerate(cfiles)]))

            ti0 = time.perf_counter()
            _load_chunk_np(chunks[0], 0)
            io_s += time.perf_counter() - ti0
            if chunks:
                first_batch = bufs[0][: min(len(chunks[0]), 256)].copy()

            for ci, cfiles in enumerate(chunks):
                slot = ci % 2
                n_cur = len(cfiles)
                next_fut = coordinator.submit(_load_chunk_np, chunks[ci + 1], (ci + 1) % 2) if (ci + 1 < len(chunks)) else None
                tc0 = time.perf_counter()
                br = integ_alt.integrate_batch(
                    bufs[slot][:n_cur], clip_negative=clip_negative, enable_gpu_zinger=enable_gpu_zinger,
                )
                comp_s += time.perf_counter() - tc0
                global_sum += np.sum(br.intensity, axis=0)
                total_zing += int(np.sum(br.n_zingers))
                if next_fut is not None:
                    tw0 = time.perf_counter()
                    next_fut.result()
                    io_s += time.perf_counter() - tw0

        total_elapsed = max(time.perf_counter() - t_all0, 1e-9)
        if measure_extras and first_batch is not None:
            _ = integ_alt.integrate_batch(first_batch[: min(16, first_batch.shape[0])], enable_gpu_zinger=enable_gpu_zinger)
            n_bi = 4 if req_backend == "cpu" else 8
            tb0 = time.perf_counter()
            for _ in range(n_bi):
                _ = integ_alt.integrate_batch(first_batch, enable_gpu_zinger=enable_gpu_zinger)
            batch_fps = float((n_bi * first_batch.shape[0]) / max(time.perf_counter() - tb0, 1e-9))
            kernel_fps = float(integ_alt.benchmark_kernel_fps(first_batch, n_iters=min(n_kernel_iters, 15)))
        else:
            batch_fps = None
            kernel_fps = None

        return {
            "label": label,
            "backend": req_backend,
            "device": dev_desc,
            "n_files": n_files,
            "raw_tiff_fastpath": raw_meta is not None,
            "pinned_double_buffer": False,
            "batch_size": bs,
            "total_elapsed_s": round(total_elapsed, 4),
            "end_to_end_fps": round(n_files / total_elapsed, 2),
            "io_total_s": round(io_s, 4),
            "gpu_batch_total_s": round(n_files / max(batch_fps, 1e-9), 4) if batch_fps is not None else None,
            "gpu_batch_fps": round(batch_fps, 1) if batch_fps is not None else None,
            "gpu_kernel_fps": round(kernel_fps, 1) if kernel_fps is not None else None,
            "total_zingers_masked": int(total_zing),
            "q": integ_alt.q,
            "global_mean": global_sum / max(n_files, 1),
        }

    integ = TorchCSRIntegrator(
        ai=ai,
        image_shape=img0.shape,
        npt=npt,
        unit=unit,
        static_mask=static_mask,
        polarization_factor=polarization_factor,
        correct_solid_angle=correct_solid_angle,
        device=device if req_backend not in ("mps", "xpu") else req_backend,
    )
    torch_raw_dtype = torch.from_numpy(np.empty((), dtype=raw_dtype)).dtype
    is_cuda = integ.device.type == "cuda" and torch.cuda.is_available()
    # On Windows, large non-pageable CUDA pin_memory staging buffers can evict the OS
    # standby file cache during multi-GB folder replays; keep normal host buffers there.
    use_pin = bool(use_pinned_double_buffer and is_cuda and os.name != "nt")

    # Pre-allocate 2 normal unpinned host buffers for contention-free parallel disk reads
    # (Windows WDDM MDL locks on CUDA pin_memory slow down multi-threaded ReadFile calls).
    buf_arrays: list[np.ndarray] = [np.empty((bs, H, W), dtype=raw_dtype) for _ in range(2)]
    # When CUDA pinned DMA is enabled, stage each completed batch via a single fast memcpy.
    stage_tensors: list[torch.Tensor] = (
        [torch.empty((bs, H, W), dtype=torch_raw_dtype, pin_memory=True) for _ in range(2)]
        if use_pin
        else [torch.from_numpy(a) for a in buf_arrays]
    )
    stage_arrays: list[np.ndarray] = [t.numpy() for t in stage_tensors]

    def _load_one_into(args_tuple: tuple[int, str, np.ndarray]) -> None:
        idx, fp, dst = args_tuple
        if raw_meta is not None:
            exp_sz, off, _, _, _ = raw_meta
            try:
                if os.path.getsize(fp) == exp_sz:
                    with open(fp, "rb") as fh:
                        fh.seek(off)
                        fh.readinto(dst[idx].data)
                    return
            except Exception:
                pass
        dst[idx] = np.asarray(read_2d_image(fp)[0], dtype=raw_dtype)

    chunks = [files[s: s + bs] for s in range(0, n_files, bs)]
    global_sum_gpu = torch.zeros(npt, dtype=torch.float64, device=integ.device)
    total_zing_gpu = torch.zeros((), dtype=torch.int64, device=integ.device)
    first_batch_for_kernel: np.ndarray | None = None
    io_total_s = 0.0
    gpu_total_s = 0.0

    cuda_stream = torch.cuda.Stream(device=integ.device) if is_cuda else None
    buf_events: list[Any] = [None, None]

    # Warm up PyTorch CSR kernel outside timed loop
    t_warm = torch.zeros((min(bs, 16), H, W), dtype=integ.dtype, device=integ.device)
    _ = integ.integrate_batch_tensors(t_warm, enable_gpu_zinger=enable_gpu_zinger)
    if is_cuda:
        torch.cuda.synchronize(integ.device)

    t_all0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, int(io_workers))) as pool, ThreadPoolExecutor(max_workers=1) as coordinator:
        def _submit_load(chunk_files: list[str], slot: int) -> None:
            dst = buf_arrays[slot]
            list(pool.map(_load_one_into, [(i, fp, dst) for i, fp in enumerate(chunk_files)]))

        # Kick off chunk 0 synchronously
        t_io0 = time.perf_counter()
        _submit_load(chunks[0], 0)
        io_total_s += time.perf_counter() - t_io0
        if chunks:
            first_batch_for_kernel = buf_arrays[0][: min(len(chunks[0]), 256)].copy()

        # Double-buffered overlap loop (unpinned disk IO -> pinned staging DMA -> GPU SpMM)
        next_fut = None
        for ci, chunk_files in enumerate(chunks):
            slot = ci % 2
            n_cur = len(chunk_files)

            # Submit next chunk's disk read concurrently on IO thread pool
            if ci + 1 < len(chunks):
                next_slot = (ci + 1) % 2
                next_fut = coordinator.submit(_submit_load, chunks[ci + 1], next_slot)
            else:
                next_fut = None

            # Wait for previous DMA on this staging slot, then memcpy from unpinned read buffer
            if buf_events[slot] is not None:
                buf_events[slot].synchronize()
            if use_pin:
                stage_arrays[slot][:n_cur] = buf_arrays[slot][:n_cur]

            # Launch current chunk on GPU
            t_g0 = time.perf_counter()
            if cuda_stream is not None:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(cuda_stream):
                    ev0.record(cuda_stream)
                    out = integ.integrate_batch_tensors(
                        stage_tensors[slot][:n_cur],
                        clip_negative=clip_negative,
                        enable_gpu_zinger=enable_gpu_zinger,
                        non_blocking=use_pin,
                    )
                    global_sum_gpu.add_(out["intensity"].sum(dim=0, dtype=torch.float64))
                    total_zing_gpu.add_(out["n_zingers"].sum(dtype=torch.int64))
                    ev1.record(cuda_stream)
                buf_events[slot] = ev1
                # Wait for current GPU time accounting only when reading final or next slot reuse
                if ci == len(chunks) - 1:
                    ev1.synchronize()
                # Measure GPU time accurately when overlapping on next iteration
                gpu_total_s += float(ev0.elapsed_time(ev1)) * 1e-3 if ev1.query() else 0.0
            else:
                out = integ.integrate_batch_tensors(
                    stage_tensors[slot][:n_cur],
                    clip_negative=clip_negative,
                    enable_gpu_zinger=enable_gpu_zinger,
                )
                global_sum_gpu.add_(out["intensity"].sum(dim=0, dtype=torch.float64))
                total_zing_gpu.add_(out["n_zingers"].sum(dtype=torch.int64))
                gpu_total_s += time.perf_counter() - t_g0

            if next_fut is not None:
                t_w0 = time.perf_counter()
                next_fut.result()
                io_total_s += time.perf_counter() - t_w0

    if is_cuda:
        torch.cuda.synchronize(integ.device)
    total_elapsed = max(time.perf_counter() - t_all0, 1e-9)

    # Measure clean un-overlapped GPU batch FPS (H2D + sparse-delta zinger + SpMM) on real batch
    if measure_extras and first_batch_for_kernel is not None:
        t_fb = torch.from_numpy(first_batch_for_kernel)
        if use_pin:
            t_fb = t_fb.pin_memory()
        # warmup
        _ = integ.integrate_batch_tensors(t_fb, enable_gpu_zinger=enable_gpu_zinger)
        if is_cuda:
            torch.cuda.synchronize(integ.device)
        n_b_it = 12
        tb0 = time.perf_counter()
        for _ in range(n_b_it):
            _ = integ.integrate_batch_tensors(t_fb, enable_gpu_zinger=enable_gpu_zinger, non_blocking=use_pin)
        if is_cuda:
            torch.cuda.synchronize(integ.device)
        dt_b = max(time.perf_counter() - tb0, 1e-9)
        gpu_batch_fps = float((n_b_it * t_fb.shape[0]) / dt_b)
        gpu_total_s = n_files / max(gpu_batch_fps, 1e-9)
        kernel_fps = integ.benchmark_kernel_fps(first_batch_for_kernel, n_iters=n_kernel_iters)
    else:
        gpu_batch_fps = None
        gpu_total_s = 0.0
        kernel_fps = None

    total_zingers = int(total_zing_gpu.cpu().item())
    global_mean = (global_sum_gpu.cpu().numpy()) / max(n_files, 1)

    return {
        "label": label,
        "backend": str(integ.device.type),
        "device": str(integ.device),
        "n_files": n_files,
        "raw_tiff_fastpath": raw_meta is not None,
        "pinned_double_buffer": use_pin,
        "batch_size": bs,
        "total_elapsed_s": round(total_elapsed, 4),
        "end_to_end_fps": round(n_files / total_elapsed, 2),
        "io_total_s": round(io_total_s, 4),
        "gpu_batch_total_s": round(gpu_total_s, 4),
        "gpu_batch_fps": round(gpu_batch_fps, 1) if gpu_batch_fps is not None else None,
        "gpu_kernel_fps": round(kernel_fps, 1) if kernel_fps is not None else None,
        "total_zingers_masked": total_zingers,
        "q": integ.q,
        "global_mean": global_mean,
    }


def run_gpu_hdf5_multidetector_benchmark(
    h5_paths: list[str],
    ai: Any,
    static_mask: np.ndarray | None = None,
    npt_1d: int = 500,
    npt_rad_2d: int = 360,
    npt_azim_2d: int = 180,
    polarization_factor: float | None = 0.95,
    correct_solid_angle: bool = True,
    enable_gpu_zinger: bool = True,
    batch_size: int = 13,
    device: str = "auto",
    n_kernel_iters: int = 20,
    max_h5_files: int | None = None,
) -> dict[str, Any]:
    """
    Benchmark CPU ``pyFAI`` vs CUDA ``TorchCSRIntegrator`` (1D) and ``TorchCake2DIntegrator``
    (2D polar cake) on multi-frame 3D HDF5 detector stacks (e.g. 2.48 MP Pilatus CdTe 2M).
    """
    import time

    import h5py
    import torch

    from ..reduction.gpu_csr_integrator import TorchCake2DIntegrator, TorchCSRIntegrator

    use_paths = list(h5_paths[: int(max_h5_files)]) if max_h5_files is not None else list(h5_paths)
    if not use_paths:
        raise ValueError("h5_paths must contain at least one HDF5 file.")

    def _read_3d_h5(fp: str) -> np.ndarray:
        with h5py.File(fp, "r") as fh:
            for cand in ("entry/data/data", "data"):
                if cand in fh and fh[cand].ndim == 3:
                    return np.asarray(fh[cand][:])
            found: list[np.ndarray] = []
            def _walk(_n: str, obj: Any) -> None:
                if not found and isinstance(obj, h5py.Dataset) and obj.ndim == 3:
                    found.append(np.asarray(obj[:]))
            fh.visititems(_walk)
            if not found:
                raise RuntimeError(f"No 3D detector dataset found in {fp}")
            return found[0]

    # Inspect first stack to build engines once
    stack0 = _read_3d_h5(use_paths[0])
    img_shape = (int(stack0.shape[1]), int(stack0.shape[2]))
    n_pix = img_shape[0] * img_shape[1]

    csr1d = TorchCSRIntegrator(
        ai, img_shape, npt=npt_1d, static_mask=static_mask,
        polarization_factor=polarization_factor, correct_solid_angle=correct_solid_angle,
        device=device,
    )
    cake2d = TorchCake2DIntegrator(
        ai, img_shape, npt_rad=npt_rad_2d, npt_azim=npt_azim_2d, static_mask=static_mask,
        polarization_factor=polarization_factor, correct_solid_angle=correct_solid_angle,
        device=device,
    )
    is_cuda = csr1d.device.type == "cuda" and torch.cuda.is_available()

    # CPU pyFAI baseline on first stack (13 frames typical)
    n_cpu = min(int(stack0.shape[0]), 13)
    use_mask = np.asarray(static_mask, dtype=bool) if (static_mask is not None and np.asarray(static_mask).shape == img_shape) else None
    t0 = time.perf_counter()
    for i in range(n_cpu):
        _ = ai.integrate1d(
            stack0[i], npt_1d, unit="q_A^-1", mask=use_mask, method=("bbox", "csr", "cython"),
            correctSolidAngle=correct_solid_angle, polarization_factor=polarization_factor,
        )
    cpu_1d_fps = n_cpu / max(time.perf_counter() - t0, 1e-9)

    t0 = time.perf_counter()
    for i in range(n_cpu):
        _ = ai.integrate2d(
            stack0[i], npt_rad_2d, npt_azim_2d, unit="q_A^-1", mask=use_mask, method=("bbox", "csr", "cython"),
            correctSolidAngle=correct_solid_angle, polarization_factor=polarization_factor,
        )
    cpu_2d_fps = n_cpu / max(time.perf_counter() - t0, 1e-9)

    # Full HDF5 multi-file GPU 1D & 2D timing
    tot_frames = 0
    gpu_1d_s = 0.0
    gpu_2d_s = 0.0
    h5_read_s = 0.0
    zing_1d = 0
    zing_2d = 0

    for fi, fp in enumerate(use_paths):
        if fi == 0:
            st = stack0
        else:
            tr0 = time.perf_counter()
            st = _read_3d_h5(fp)
            h5_read_s += time.perf_counter() - tr0
        n_f = int(st.shape[0])
        tot_frames += n_f

        for s in range(0, n_f, int(batch_size)):
            chunk = st[s: s + int(batch_size)]
            if is_cuda:
                torch.cuda.synchronize(csr1d.device)
            tg = time.perf_counter()
            o1 = csr1d.integrate_batch_tensors(chunk, enable_gpu_zinger=enable_gpu_zinger)
            zing_1d += int(o1["n_zingers"].sum().cpu().item())
            if is_cuda:
                torch.cuda.synchronize(csr1d.device)
            gpu_1d_s += time.perf_counter() - tg

            tg = time.perf_counter()
            o2 = cake2d.integrate_batch_tensors(chunk, enable_gpu_zinger=enable_gpu_zinger)
            zing_2d += int(o2["n_zingers"].sum().cpu().item())
            if is_cuda:
                torch.cuda.synchronize(cake2d.device)
            gpu_2d_s += time.perf_counter() - tg

    # Measure pure GPU-resident kernel FPS
    k1_fps = csr1d.benchmark_kernel_fps(stack0[: min(int(stack0.shape[0]), 13)], n_iters=n_kernel_iters)
    k2_fps = cake2d.benchmark_kernel_fps(stack0[: min(int(stack0.shape[0]), 13)], n_iters=n_kernel_iters)

    return {
        "n_h5_files": len(use_paths),
        "total_frames": tot_frames,
        "image_shape": list(img_shape),
        "megapixels": round(n_pix / 1e6, 2),
        "device": str(csr1d.device),
        "cpu_pyfai_1d_fps": round(cpu_1d_fps, 2),
        "cpu_pyfai_2d_fps": round(cpu_2d_fps, 2),
        "gpu_1d_batch_fps": round(tot_frames / max(gpu_1d_s, 1e-9), 1),
        "gpu_1d_kernel_fps": round(k1_fps, 1),
        "gpu_2d_batch_fps": round(tot_frames / max(gpu_2d_s, 1e-9), 1),
        "gpu_2d_kernel_fps": round(k2_fps, 1),
        "h5_read_s": round(h5_read_s, 3),
        "gpu_1d_total_s": round(gpu_1d_s, 4),
        "gpu_2d_total_s": round(gpu_2d_s, 4),
        "zingers_1d": zing_1d,
        "zingers_2d": zing_2d,
        "speedup_1d_batch_vs_cpu": round((tot_frames / max(gpu_1d_s, 1e-9)) / max(cpu_1d_fps, 1e-9), 1),
        "speedup_1d_kernel_vs_cpu": round(k1_fps / max(cpu_1d_fps, 1e-9), 1),
        "speedup_2d_batch_vs_cpu": round((tot_frames / max(gpu_2d_s, 1e-9)) / max(cpu_2d_fps, 1e-9), 1),
        "speedup_2d_kernel_vs_cpu": round(k2_fps / max(cpu_2d_fps, 1e-9), 1),
    }
