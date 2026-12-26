# -*- coding: utf-8 -*-
"""Tab 2: Engine 1 Bayesian Self-Calibrating BG, Hybrid Frame QC & Auditable Frame Curation."""

from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..background import FrameQualityController, SelfCalibratingBayesianBG
from ..io import read_1d_curve
from ..reduction import ReductionResult, curate_replace_curve
from .theme import OKABE_ITO, QC_TAG_COLORS, style_matplotlib_axis


class BackgroundQCTab(ttk.Frame):
    """Engine 1 Bayesian BG, Frame QC anomaly table, and Auditable Frame Curation."""

    def __init__(self, parent: tk.Misc, app: Any) -> None:
        super().__init__(parent, padding=8)
        self.app = app
        self.v_smp = tk.StringVar()
        self.v_slv = tk.StringVar()
        self.v_hq_lo = tk.DoubleVar(value=0.30)
        self.v_hq_hi = tk.DoubleVar(value=0.55)
        self._build_ui()

    def _build_ui(self) -> None:
        top = ttk.LabelFrame(self, text="Engine 1: Self-Calibrating Bayesian Background Subtraction", padding=6)
        top.pack(fill="x", pady=(0, 6))
        ttk.Label(top, text="Sample 1D:").pack(side="left")
        ttk.Entry(top, textvariable=self.v_smp, width=28).pack(side="left", padx=3)
        ttk.Button(top, text="…", width=3, command=lambda: self._browse(self.v_smp)).pack(side="left")
        ttk.Label(top, text="  Solvent 1D:").pack(side="left")
        ttk.Entry(top, textvariable=self.v_slv, width=28).pack(side="left", padx=3)
        ttk.Button(top, text="…", width=3, command=lambda: self._browse(self.v_slv)).pack(side="left")
        ttk.Label(top, text="  High-q:").pack(side="left")
        ttk.Entry(top, textvariable=self.v_hq_lo, width=6).pack(side="left", padx=2)
        ttk.Entry(top, textvariable=self.v_hq_hi, width=6).pack(side="left", padx=2)
        ttk.Button(top, text="Run Bayesian BG", style="Accent.TButton", command=self.run_bayesian_bg).pack(side="left", padx=8)

        mid = ttk.PanedWindow(self, orient="horizontal")
        mid.pack(fill="both", expand=True)

        left = ttk.LabelFrame(mid, text="Frame QC & Auditable Curation", padding=6)
        mid.add(left, weight=1)
        qbar = ttk.Frame(left)
        qbar.pack(fill="x", pady=(0, 4))
        ttk.Button(qbar, text="Run Frame QC on Series", command=self.run_frame_qc).pack(side="left", padx=2)
        ttk.Button(qbar, text="Auditable Replace Selected…", command=self.curate_selected).pack(side="left", padx=4)

        cols = ("idx", "name", "tag", "score", "zinger")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", height=16)
        for c, w, lbl in [("idx", 40, "#"), ("name", 160, "Frame"), ("tag", 110, "QC Tag"), ("score", 70, "Score"), ("zinger", 70, "Zinger Z")]:
            self.tree.heading(c, text=lbl)
            self.tree.column(c, width=w, anchor="center" if c != "name" else "w")
        for tg, col in QC_TAG_COLORS.items():
            self.tree.tag_configure(tg, foreground=col)
        self.tree.pack(fill="both", expand=True)

        right = ttk.Frame(mid)
        mid.add(right, weight=2)
        self.fig = Figure(figsize=(6.4, 4.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        style_matplotlib_axis(self.ax, self.fig, self.app.theme_name)
        self.ax.set_title("Bayesian Net Signal (Zero-Bias, No Negative Clipping)")
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _browse(self, var: tk.Variable) -> None:
        p = filedialog.askopenfilename(filetypes=[("1D curve", "*.dat *.xy *.txt *.csv"), ("All", "*.*")])
        if p:
            var.set(p)

    def run_bayesian_bg(self) -> None:
        try:
            q, Is, ss, _, _ = read_1d_curve(self.v_smp.get())
            qb, Ib, sb, _, _ = read_1d_curve(self.v_slv.get())
            hq = (float(self.v_hq_lo.get()), float(self.v_hq_hi.get()))
            eng = SelfCalibratingBayesianBG(high_q_range=hq if hq[1] > hq[0] else None)
            res = eng.fit_subtract(q, Is, ss, np.interp(q, qb, Ib), np.interp(q, qb, sb) if sb is not None else None)
            self.app.last_result = ReductionResult(
                q=res.q, intensity=res.I_net, sigma_i=res.sigma_net,
                metadata={"source_name": os.path.basename(self.v_smp.get()), "alpha_solv": float(res.alpha_solv[0]), "clip_negative": False},
            )
            self.ax.clear()
            style_matplotlib_axis(self.ax, self.fig, self.app.theme_name)
            self.ax.plot(q, Is, color="#94a3b8", lw=1.0, label="Raw sample")
            self.ax.plot(q, np.interp(q, qb, Ib), "--", color=OKABE_ITO[2], lw=1.0, label="Solvent")
            self.ax.plot(q, res.I_net, color=OKABE_ITO[1], lw=1.4, label=f"Net (α={res.alpha_solv[0]:.4f}±{res.sigma_alpha_solv[0]:.4f})")
            self.ax.axhline(0.0, color="#334155", ls=":", lw=0.8)
            self.ax.legend(fontsize=8)
            self.ax.set_xlabel("q")
            self.ax.set_ylabel("Intensity")
            self.canvas.draw()
            self.app.set_status(f"Bayesian BG OK: α={res.alpha_solv[0]:.4f} ± {res.sigma_alpha_solv[0]:.4f} ({res.device})")
        except Exception as exc:
            messagebox.showerror("Bayesian BG error", str(exc))

    def run_frame_qc(self) -> None:
        series = self.app.series_results
        if len(series) < 3:
            messagebox.showinfo("Need series", "Load or reduce a series of >= 3 curves first.")
            return
        try:
            q0 = series[0].q
            Y = np.vstack([np.interp(q0, r.q, r.intensity) for r in series])
            names = [r.metadata.get("source_name", f"frame_{i}") for i, r in enumerate(series)]
            rep = FrameQualityController().analyze(q0, Y, frame_names=names)
            for iid in self.tree.get_children():
                self.tree.delete(iid)
            for i in range(rep.n_total):
                tg = rep.tags[i]
                self.tree.insert(
                    "", "end", iid=str(i), tags=(tg,),
                    values=(i, names[i], tg, f"{rep.anomaly_scores[i]:.2f}", f"{rep.features['zinger_zscore'][i]:.1f}"),
                )
            self.app.set_status(f"Frame QC: {rep.n_flagged}/{rep.n_total} flagged | {rep.tag_counts}")
        except Exception as exc:
            messagebox.showerror("Frame QC error", str(exc))

    def curate_selected(self) -> None:
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("No selection", "Select a flagged frame in the table first.")
            return
        idx = int(sel[0])
        if idx >= len(self.app.series_results):
            return
        rep_path = filedialog.askopenfilename(title="Select replacement curve", filetypes=[("1D curve", "*.dat *.xy *.txt *.csv")])
        if not rep_path:
            return
        q, I, si, sq, hdr = read_1d_curve(rep_path)
        hdr["source_name"] = os.path.basename(rep_path)
        rep = ReductionResult(q=q, intensity=I, sigma_i=si, sigma_q=sq, metadata=hdr)
        curated = curate_replace_curve(self.app.series_results[idx], rep, out_of_range="nan", reason="gui_curated_replacement")
        self.app.series_results[idx] = curated
        self.app.set_status(f"Curated frame #{idx} with full provenance (NaN out-of-range, no silent zero-fill).")

    def apply_theme(self, theme_name: str) -> None:
        style_matplotlib_axis(self.ax, self.fig, theme_name)
        self.canvas.draw_idle()
