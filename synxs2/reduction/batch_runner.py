# -*- coding: utf-8 -*-
"""
Thread-Safe Pause/Resume/Cancel Batch Reduction Queue (`BatchReductionRunner`).

Handles high-throughput SAXS/WAXS sequences (thousands of TIF/CBF/EDF or multi-frame HDF5)
with:
  - Per-frame error isolation (one corrupt file never kills the entire batch)
  - Live pause, resume, and cooperative cancel events
  - Optional per-frame 2D dynamic zinger masking
  - Optional monitor/transmission sequence normalization
  - Optional SQLite ProvenanceDB logging
  - Throughput metrics (frames/s, elapsed time, failure summary)
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

os.environ.setdefault("PYFAI_OPENCL", "False")

import numpy as np
import pyFAI

from ..io.provenance_db import ProvenanceDB
from ..io.readers import read_2d_image
from .dynamic_mask import apply_dynamic_zinger_mask
from .pauw_pipeline import ReductionConfig, ReductionResult, integrate_frame

pyFAI.use_opencl = False


@dataclass
class BatchJobItem:
    """One 2D frame job (single image file or HDF5 frame index)."""

    path: str
    frame_index: int = 0
    dataset_path: str | None = None
    monitor_counts: float | None = None
    transmission: float | None = None
    exposure_time: float | None = None
    thickness: float | None = None


@dataclass
class BatchSummary:
    """Aggregate summary returned when a batch run completes or cancels."""

    n_total: int
    n_succeeded: int
    n_failed: int
    cancelled: bool
    elapsed_s: float
    fps: float
    results: list[ReductionResult] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    total_dynamic_outliers: int = 0
    run_id: str | None = None


class BatchReductionRunner:
    """Cooperative pause/resume/cancel batch reduction engine."""

    def __init__(
        self,
        ai: pyFAI.AzimuthalIntegrator,
        base_config: ReductionConfig,
        mask: np.ndarray | None = None,
        use_dynamic_mask: bool = False,
        dynamic_sigma: float = 5.5,
        provenance_db: ProvenanceDB | None = None,
    ) -> None:
        self.ai = ai
        self.base_config = base_config
        self.mask = mask
        self.use_dynamic_mask = bool(use_dynamic_mask)
        self.dynamic_sigma = float(dynamic_sigma)
        self.provenance_db = provenance_db

        self._pause_event = threading.Event()
        self._pause_event.set()  # set = running, cleared = paused
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None

    def pause(self) -> None:
        self._pause_event.clear()

    def resume(self) -> None:
        self._pause_event.set()

    def cancel(self) -> None:
        self._cancel_event.set()
        self._pause_event.set()  # unblock if paused

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def run_sync(
        self,
        items: list[BatchJobItem],
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> BatchSummary:
        """Execute all batch items synchronously (callable directly or from background thread)."""
        self._cancel_event.clear()
        self._pause_event.set()
        t0 = time.perf_counter()

        results: list[ReductionResult] = []
        errors: list[dict[str, Any]] = []
        total_outliers = 0
        n_total = len(items)

        for idx, item in enumerate(items):
            if self._cancel_event.is_set():
                break
            while not self._pause_event.wait(timeout=0.05):
                if self._cancel_event.is_set():
                    break
            if self._cancel_event.is_set():
                break

            label = f"{os.path.basename(item.path)}[{item.frame_index}]"
            try:
                img, meta = read_2d_image(item.path, dataset_path=item.dataset_path, frame_index=item.frame_index)
                from dataclasses import replace
                cfg = replace(self.base_config, monitor_counts=self.base_config.monitor_counts if item.monitor_counts is None else item.monitor_counts,
                              transmission=self.base_config.transmission if item.transmission is None else item.transmission, exposure_time=self.base_config.exposure_time if item.exposure_time is None else item.exposure_time,
                              thickness=self.base_config.thickness if item.thickness is None else item.thickness)
                if self.use_dynamic_mask:
                    dres = apply_dynamic_zinger_mask(
                        img,
                        self.ai,
                        cfg,
                        static_mask=self.mask,
                        source_name=meta["source_name"],
                        sigma_thresh=self.dynamic_sigma,
                    )
                    results.append(dres.result_clean)
                    total_outliers += dres.n_outlier_pixels
                else:
                    r = integrate_frame(img, self.ai, cfg, mask=self.mask, source_name=meta["source_name"])
                    results.append(r)
            except Exception as exc:
                errors.append({"index": idx, "path": item.path, "frame_index": item.frame_index, "error": str(exc)})

            if progress_cb is not None:
                progress_cb(idx + 1, n_total, label)

        elapsed = max(time.perf_counter() - t0, 1e-6)
        n_ok = len(results)
        summary = BatchSummary(
            n_total=n_total,
            n_succeeded=n_ok,
            n_failed=len(errors),
            cancelled=self._cancel_event.is_set(),
            elapsed_s=elapsed,
            fps=n_ok / elapsed,
            results=results,
            errors=errors,
            total_dynamic_outliers=total_outliers,
        )

        if self.provenance_db is not None:
            rid = self.provenance_db.record_run(
                task="batch_reduction",
                params={
                    "n_items": n_total,
                    "npt": self.base_config.npt,
                    "unit": self.base_config.unit,
                    "clip_negative": self.base_config.clip_negative,
                    "use_dynamic_mask": self.use_dynamic_mask,
                    "dynamic_sigma": self.dynamic_sigma,
                },
                summary={
                    "n_succeeded": n_ok,
                    "n_failed": len(errors),
                    "cancelled": summary.cancelled,
                    "elapsed_s": elapsed,
                    "fps": summary.fps,
                    "total_dynamic_outliers": total_outliers,
                },
                source_path=items[0].path if items else None,
                poni_path=self.base_config.poni_path,
                mask_status=results[0].metadata.get("mask_status") if results else "none",
                clip_negative=self.base_config.clip_negative,
                hash_source=False,
            )
            summary.run_id = rid
        return summary

    def run_async(
        self,
        items: list[BatchJobItem],
        progress_cb: Callable[[int, int, str], None] | None = None,
        done_cb: Callable[[BatchSummary], None] | None = None,
    ) -> threading.Thread:
        """Start the batch queue on a daemon background thread."""
        def _worker():
            s = self.run_sync(items, progress_cb=progress_cb)
            if done_cb is not None:
                done_cb(s)

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
        return self._thread
