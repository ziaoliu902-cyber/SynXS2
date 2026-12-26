# -*- coding: utf-8 -*-
"""Tab 1: Pauw (2017) Reduction, HDF5/Monitor Loader, Mask Editor, Engine 2, Batch Queue & FAIR Export."""

from __future__ import annotations

import glob
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ..guardrails import audit_recipe
from ..io import (
    export_colab_notebook,
    export_dat,
    export_nxcansas,
    export_reproducible_script,
    export_sascif,
    list_hdf5_datasets,
    load_beamline_monitor,
    load_geometry,
    load_mask,
    read_2d_image,
)
from ..reduction import (
    BatchJobItem,
    BatchReductionRunner,
    GeometryUncertainty,
    ReductionConfig,
    ReductionResult,
    apply_dynamic_zinger_mask,
    integrate_frame,
    propagate_geometry_covariance,
)
from .mask_editor import MaskEditorDialog
from .theme import OKABE_ITO, style_matplotlib_axis


class ReductionTab(ttk.Frame):
    """Comprehensive Pauw (2017) 2D -> 1D reduction and batch processing tab."""

    def __init__(self, parent: tk.Misc, app: Any) -> None:
        super().__init__(parent, padding=8)
        self.app = app
        self._batch_runner: BatchReductionRunner | None = None
        self._last_img: np.ndarray | None = None
        self._active_mask: np.ndarray | None = None

        self.v_img = tk.StringVar()
        self.v_poni = tk.StringVar()
        self.v_mask = tk.StringVar()
        self.v_mon_file = tk.StringVar()
        self.v_frame = tk.IntVar(value=0)
        self.v_npt = tk.IntVar(value=600)
        self.v_unit = tk.StringVar(value="q_A^-1")
        self.v_pol = tk.DoubleVar(value=0.95)
        self.v_sa = tk.BooleanVar(value=True)
        self.v_mon = tk.DoubleVar(value=1.0)
        self.v_trans = tk.DoubleVar(value=1.0)
        self.v_exp = tk.DoubleVar(value=1.0)
        self.v_thick = tk.DoubleVar(value=1.0)
        self.v_abs = tk.DoubleVar(value=1.0)
        self.v_clip = tk.BooleanVar(value=False)
        self.v_strict_mask = tk.BooleanVar(value=False)
        self.v_dyn_zinger = tk.BooleanVar(value=True)
        self.v_geom_cov = tk.BooleanVar(value=True)
        self.v_progress = tk.DoubleVar(value=0.0)
        self.v_guardrail = tk.StringVar(value="Guardrail: Not audited yet")

        self._build_ui()

    def _build_ui(self) -> None:
        left = ttk.Frame(self)
        left.pack(side="left", fill="y", padx=(0, 8))

        inp = ttk.LabelFrame(left, text="Inputs & Pauw (2017) Corrections", padding=7)
        inp.pack(fill="x", pady=(0, 6))

        def _row(label: str, var: tk.Variable, kind: str | None = None, r: int = 0) -> None:
            ttk.Label(inp, text=label).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(inp, textvariable=var, width=25).grid(row=r, column=1, padx=4, pady=2)
            if kind:
                ttk.Button(inp, text="…", width=3, command=lambda: self._browse(var, kind)).grid(row=r, column=2, pady=2)

        _row("2D Image / HDF5:", self.v_img, "img", 0)
        _row("PONI Geometry:", self.v_poni, "poni", 1)
        _row("Static Mask:", self.v_mask, "mask", 2)
        _row("Monitor Log:", self.v_mon_file, "mon", 3)
        _row("HDF5 Frame Idx:", self.v_frame, None, 4)
        _row("Bins (npt):", self.v_npt, None, 5)
        ttk.Label(inp, text="Radial Unit:").grid(row=6, column=0, sticky="w", pady=2)
        ttk.Combobox(inp, textvariable=self.v_unit, values=["q_A^-1", "q_nm^-1", "2th_deg"], state="readonly", width=22).grid(row=6, column=1, padx=4, pady=2)
        _row("Polarization:", self.v_pol, None, 7)
        _row("Monitor I0:", self.v_mon, None, 8)
        _row("Transmission T:", self.v_trans, None, 9)
        _row("Exposure t (s):", self.v_exp, None, 10)
        _row("Thickness d:", self.v_thick, None, 11)
        _row("Abs Scale S_abs:", self.v_abs, None, 12)

        opts = ttk.LabelFrame(left, text="Physics & Safety Flags", padding=6)
        opts.pack(fill="x", pady=(0, 6))
        ttk.Checkbutton(opts, text="Solid-angle correction", variable=self.v_sa).pack(anchor="w")
        ttk.Checkbutton(opts, text="2D dynamic zinger masking", variable=self.v_dyn_zinger).pack(anchor="w")
        ttk.Checkbutton(opts, text="Propagate PONI cov -> σ_q (Engine 2)", variable=self.v_geom_cov).pack(anchor="w")
        ttk.Checkbutton(opts, text="Strict mask shape match (abort)", variable=self.v_strict_mask).pack(anchor="w")
        ttk.Checkbutton(opts, text="Clip negatives (NOT recommended)", variable=self.v_clip).pack(anchor="w")

        act = ttk.Frame(left)
        act.pack(fill="x", pady=3)
        ttk.Button(act, text="Audit Recipe", command=self.run_audit).pack(side="left", padx=2)
        ttk.Button(act, text="Reduce Frame", style="Accent.TButton", command=self.run_single).pack(side="left", padx=2)
        ttk.Button(act, text="Mask Editor", command=self.open_mask_editor).pack(side="left", padx=2)

        ttk.Label(left, textvariable=self.v_guardrail, style="Muted.TLabel").pack(anchor="w", pady=(0, 4))

        batch = ttk.LabelFrame(left, text="Batch Queue (Folder / Multi-Frame HDF5)", padding=6)
        batch.pack(fill="x", pady=(0, 6))
        bbar = ttk.Frame(batch)
        bbar.pack(fill="x")
        ttk.Button(bbar, text="Run Folder…", command=self.run_batch_folder).pack(side="left", padx=2)
        ttk.Button(bbar, text="Run HDF5 Stack", command=self.run_batch_hdf5).pack(side="left", padx=2)
        ttk.Button(bbar, text="Pause/Resume", command=self.toggle_pause).pack(side="left", padx=2)
        ttk.Button(bbar, text="Cancel", command=self.cancel_batch).pack(side="left", padx=2)
        ttk.Progressbar(batch, variable=self.v_progress, maximum=100.0).pack(fill="x", pady=(5, 0))

        exp = ttk.LabelFrame(left, text="FAIR Exports", padding=6)
        exp.pack(fill="x")
        for label, fmt in [(".dat", "dat"), ("NXcanSAS", "h5"), ("sasCIF", "sascif"), ("Py Script", "py"), ("Colab", "ipynb")]:
            ttk.Button(exp, text=label, width=8, command=lambda f=fmt: self.export_result(f)).pack(side="left", padx=1)

        right = ttk.Frame(self)
        right.pack(side="right", fill="both", expand=True)
        self.fig = Figure(figsize=(6.8, 4.8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        style_matplotlib_axis(self.ax, self.fig, self.app.theme_name)
        self.ax.set_title("Reduced 1D Scattering Curve (with σ_I and σ_q)")
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas, right).update()

        self.log = tk.Text(right, height=7, wrap="word")
        self.log.pack(fill="x", pady=(4, 0))

    def _log(self, msg: str) -> None:
        self.log.insert("end", msg + "\n")
        self.log.see("end")

    def _browse(self, var: tk.Variable, kind: str) -> None:
        ftypes = {
            "img": [("Detector / HDF5", "*.h5 *.hdf5 *.nxs *.tif *.tiff *.cbf *.edf"), ("All", "*.*")],
            "poni": [("Geometry", "*.poni *.json"), ("All", "*.*")],
            "mask": [("Mask", "*.edf *.tif *.npy *.h5"), ("All", "*.*")],
            "mon": [("Monitor log", "*.Iochamber *.fio *.csv *.edf *.h5"), ("All", "*.*")],
        }.get(kind, [("All", "*.*")])
        p = filedialog.askopenfilename(filetypes=ftypes)
        if p:
            var.set(p)
            if kind == "mon":
                self._load_monitor_preview(p)

    def _load_monitor_preview(self, path: str) -> None:
        try:
            info = load_beamline_monitor(path)
            self._log(f"Loaded monitor log ({info['format']}): {os.path.basename(path)}")
            if info["format"] == "bl19u2_iochamber":
                self.v_mon.set(float(info["i0_mean"]))
                self._log(f"  BL19U2 open-shutter I0 = {info['i0_mean']:.4e} ({info['n_open']}/{info['n_total']} rows)")
        except Exception as exc:
            self._log(f"Monitor load error: {exc}")

    def current_recipe(self) -> dict[str, Any]:
        return {
            "task": "quantitative_saxs",
            "image_path": self.v_img.get(),
            "frame_index": int(self.v_frame.get()),
            "poni_path": self.v_poni.get(),
            "mask_path": self.v_mask.get() or None,
            "monitor_file": self.v_mon_file.get() or None,
            "npt": int(self.v_npt.get()),
            "unit": self.v_unit.get(),
            "polarization_factor": float(self.v_pol.get()),
            "correct_solid_angle": bool(self.v_sa.get()),
            "monitor_counts": float(self.v_mon.get()),
            "transmission": float(self.v_trans.get()),
            "exposure_time": float(self.v_exp.get()),
            "thickness": float(self.v_thick.get()),
            "absolute_scale": float(self.v_abs.get()),
            "clip_negative": bool(self.v_clip.get()),
            "strict_mask": bool(self.v_strict_mask.get()),
            "dynamic_zinger_mask": bool(self.v_dyn_zinger.get()),
            "prop_geom_cov": bool(self.v_geom_cov.get()),
            "error_model": "poisson",
        }

    def run_audit(self) -> dict[str, Any]:
        rep = audit_recipe(self.current_recipe())
        self.v_guardrail.set(f"Guardrail: {rep['score']}/100 ({'PASS' if rep['passed'] else 'FAIL'})")
        self._log(f"--- Guardrail Audit: {rep['score']}/100 | passed={rep['passed']} ---")
        for e in rep["errors"]:
            self._log(f"  ERROR: {e}")
        for w in rep["warnings"]:
            self._log(f"  WARN:  {w}")
        return rep

    def _build_config(self) -> ReductionConfig:
        return ReductionConfig(
            poni_path=self.v_poni.get(),
            mask_path=self.v_mask.get() or None,
            npt=int(self.v_npt.get()),
            unit=self.v_unit.get(),
            polarization_factor=float(self.v_pol.get()),
            correct_solid_angle=bool(self.v_sa.get()),
            monitor_counts=float(self.v_mon.get()),
            transmission=float(self.v_trans.get()),
            exposure_time=float(self.v_exp.get()),
            thickness=float(self.v_thick.get()),
            absolute_scale=float(self.v_abs.get()),
            clip_negative=bool(self.v_clip.get()),
            strict_mask=bool(self.v_strict_mask.get()),
        )

    def run_single(self) -> None:
        try:
            img, meta = read_2d_image(self.v_img.get(), frame_index=int(self.v_frame.get()))
            self._last_img = img
            ai = load_geometry(self.v_poni.get())
            mask = self._active_mask if self._active_mask is not None else (load_mask(self.v_mask.get()) if self.v_mask.get() else None)
            cfg = self._build_config()

            if self.v_dyn_zinger.get():
                dres = apply_dynamic_zinger_mask(img, ai, cfg, static_mask=mask, source_name=meta["source_name"])
                res = dres.result_clean
                n_out = dres.n_outlier_pixels
            else:
                res = integrate_frame(img, ai, cfg, mask=mask, source_name=meta["source_name"])
                n_out = 0

            if self.v_geom_cov.get():
                gres = propagate_geometry_covariance(ai, img.shape, res.q, GeometryUncertainty(), mask=mask, unit=cfg.unit)
                res.sigma_q = gres.sigma_q_tot
                res.metadata["geometry_cov_propagated"] = True

            self.app.last_result = res
            self.app.provenance_db.record_run(
                task="reduce_frame",
                params=self.current_recipe(),
                summary={"n_bins": int(res.q.size), "dynamic_outliers": n_out},
                source_path=self.v_img.get(),
                poni_path=self.v_poni.get(),
                mask_status=res.metadata["mask_status"],
                clip_negative=cfg.clip_negative,
                guardrail_report=self.run_audit(),
            )
            self._plot_result(res)
            self._log(f"Reduced {meta['source_name']}: mask_status={res.metadata['mask_status']}, zingers_masked={n_out}")
        except Exception as exc:
            messagebox.showerror("Reduction error", str(exc))

    def _plot_result(self, res: ReductionResult) -> None:
        self.ax.clear()
        style_matplotlib_axis(self.ax, self.fig, self.app.theme_name)
        self.ax.errorbar(
            res.q, res.intensity, yerr=res.sigma_i, xerr=res.sigma_q,
            fmt=".", ms=2.5, color=OKABE_ITO[0], ecolor=OKABE_ITO[5], alpha=0.85,
        )
        self.ax.set_xlabel(res.metadata.get("unit", "q"))
        self.ax.set_ylabel("Intensity (normalized)")
        self.ax.set_title(f"{res.metadata.get('source_name', '')} | mask={res.metadata.get('mask_status', 'none')}")
        self.canvas.draw()

    def open_mask_editor(self) -> None:
        if self._last_img is None:
            if not self.v_img.get():
                messagebox.showinfo("No image", "Load or select a 2D image first.")
                return
            img, _ = read_2d_image(self.v_img.get(), frame_index=int(self.v_frame.get()))
            self._last_img = img
        init_m = self._active_mask if self._active_mask is not None else (load_mask(self.v_mask.get()) if self.v_mask.get() else None)

        def _apply(m: np.ndarray) -> None:
            self._active_mask = m
            self._log(f"Applied interactive mask: {int(np.count_nonzero(m)):,} masked px")

        dlg = MaskEditorDialog(self.winfo_toplevel(), self._last_img, initial_mask=init_m, on_apply=_apply)
        if getattr(self.app, "lang", "en") != "en":
            from .i18n import apply_language_to_widget_tree
            apply_language_to_widget_tree(dlg.win, self.app.lang)

    def run_batch_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select folder of 2D detector images")
        if not folder:
            return
        files = sorted(glob.glob(os.path.join(folder, "*.*")))
        exts = {".tif", ".tiff", ".cbf", ".edf", ".h5", ".hdf5", ".nxs"}
        items = [BatchJobItem(path=f) for f in files if os.path.splitext(f)[1].lower() in exts]
        self._start_batch(items)

    def run_batch_hdf5(self) -> None:
        p = self.v_img.get()
        if not p or not os.path.isfile(p):
            messagebox.showinfo("No HDF5", "Select a multi-frame HDF5 file first.")
            return
        dsets = list_hdf5_datasets(p)
        if not dsets:
            messagebox.showerror("HDF5 error", "No 2D/3D numeric datasets found.")
            return
        n_f = dsets[0]["n_frames"]
        items = [BatchJobItem(path=p, frame_index=i, dataset_path=dsets[0]["path"]) for i in range(n_f)]
        self._start_batch(items)

    def _start_batch(self, items: list[BatchJobItem]) -> None:
        if not items:
            messagebox.showinfo("Empty", "No frames found to process.")
            return
        try:
            ai = load_geometry(self.v_poni.get())
            mask = self._active_mask if self._active_mask is not None else (load_mask(self.v_mask.get()) if self.v_mask.get() else None)
            self._batch_runner = BatchReductionRunner(
                ai=ai,
                base_config=self._build_config(),
                mask=mask,
                use_dynamic_mask=bool(self.v_dyn_zinger.get()),
                provenance_db=self.app.provenance_db,
            )
            self.v_progress.set(0.0)
            self._log(f"Starting batch run: {len(items)} frames...")

            def _prog(done: int, total: int, label: str) -> None:
                self.after(0, lambda: self.v_progress.set(100.0 * done / max(total, 1)))
                self.after(0, lambda: self.app.set_status(f"Batch {done}/{total}: {label}"))

            def _done(summary) -> None:
                def _finish():
                    self.app.series_results = summary.results
                    self.app.set_status(f"Batch finished: {summary.n_succeeded}/{summary.n_total} OK ({summary.fps:.1f} fps)")
                    self._log(
                        f"Batch complete: {summary.n_succeeded} OK, {summary.n_failed} failed, "
                        f"cancelled={summary.cancelled}, {summary.elapsed_s:.2f}s ({summary.fps:.1f} fps), "
                        f"outliers_masked={summary.total_dynamic_outliers}"
                    )
                    if summary.results:
                        self.app.last_result = summary.results[-1]
                        self._plot_result(summary.results[-1])
                self.after(0, _finish)

            self._batch_runner.run_async(items, progress_cb=_prog, done_cb=_done)
        except Exception as exc:
            messagebox.showerror("Batch error", str(exc))

    def toggle_pause(self) -> None:
        if self._batch_runner is None:
            return
        if self._batch_runner.is_paused:
            self._batch_runner.resume()
            self._log("Batch resumed.")
        else:
            self._batch_runner.pause()
            self._log("Batch paused.")

    def cancel_batch(self) -> None:
        if self._batch_runner is not None:
            self._batch_runner.cancel()
            self._log("Batch cancel requested.")

    def export_result(self, fmt: str) -> None:
        if fmt == "py":
            p = filedialog.asksaveasfilename(defaultextension=".py")
            if p:
                export_reproducible_script(p, self.current_recipe())
                self._log(f"Exported standalone script -> {p}")
            return
        if fmt == "ipynb":
            p = filedialog.asksaveasfilename(defaultextension=".ipynb")
            if p:
                export_colab_notebook(p, self.current_recipe())
                self._log(f"Exported Colab GPU notebook -> {p}")
            return
        r = self.app.last_result
        if r is None:
            messagebox.showinfo("No data", "Run a reduction first.")
            return
        p = filedialog.asksaveasfilename(defaultextension=f".{fmt}")
        if not p:
            return
        if fmt == "dat":
            export_dat(p, r.q, r.intensity, r.sigma_i, r.sigma_q, r.metadata)
        elif fmt == "h5":
            export_nxcansas(p, r.q, r.intensity, r.sigma_i, r.sigma_q, r.metadata)
        elif fmt == "sascif":
            export_sascif(p, r.q, r.intensity, r.sigma_i, r.sigma_q, r.metadata)
        self._log(f"Exported {p}")

    def apply_theme(self, theme_name: str) -> None:
        style_matplotlib_axis(self.ax, self.fig, theme_name)
        self.canvas.draw_idle()
