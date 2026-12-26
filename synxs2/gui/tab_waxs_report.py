# -*- coding: utf-8 -*-
"""Tab 8: Anisotropic WAXS Pawley Refiner, Plugin Registry & Automated HTML/LaTeX Reports."""

from __future__ import annotations

import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..io import read_1d_curve
from ..plugins import GLOBAL_PLUGIN_REGISTRY
from ..reporting import ExperimentReportData, ReportBuilder
from ..waxs_models import PawleyProfileRefiner
from .theme import style_matplotlib_figure


class WAXSReportTab(ttk.Frame):
    """Tab hosting anisotropic Pawley refinement, plugin browser, and publication report export."""

    def __init__(self, parent: ttk.Notebook, app: Any) -> None:
        super().__init__(parent, padding=8)
        self.app = app
        self._last_pawley = None
        self._build_ui()

    def _build_ui(self) -> None:
        ctrl = ttk.Frame(self, padding=(0, 0, 10, 0))
        ctrl.pack(side="left", fill="y")

        g_w = ttk.LabelFrame(ctrl, text="Anisotropic Pawley WAXS Refiner", padding=8)
        g_w.pack(fill="x", pady=(0, 8))
        self.v_xy = tk.StringVar()
        self.v_a = tk.DoubleVar(value=3.8917)
        self.v_d = tk.DoubleVar(value=12.0)
        self.v_wl = tk.DoubleVar(value=0.168746)
        self.v_aniso = tk.BooleanVar(value=True)
        ttk.Label(g_w, text="1D WAXS (.xy/.dat):").pack(anchor="w")
        r = ttk.Frame(g_w); r.pack(fill="x", pady=2)
        ttk.Entry(r, textvariable=self.v_xy, width=22).pack(side="left", fill="x", expand=True)
        ttk.Button(r, text="…", width=3, command=self._browse_xy).pack(side="left", padx=2)
        rp = ttk.Frame(g_w); rp.pack(fill="x", pady=2)
        ttk.Label(rp, text="a (Å):").pack(side="left")
        ttk.Entry(rp, textvariable=self.v_a, width=7).pack(side="left", padx=3)
        ttk.Label(rp, text="D0 (nm):").pack(side="left")
        ttk.Entry(rp, textvariable=self.v_d, width=5).pack(side="left", padx=2)
        ttk.Checkbutton(g_w, text="Stephens Anisotropic Microstrain/Size", variable=self.v_aniso).pack(anchor="w")
        ttk.Button(g_w, text="Run Pawley Refinement", command=self.run_pawley).pack(fill="x", pady=(4, 0))

        g_p = ttk.LabelFrame(ctrl, text="Plugins & Automated Reports", padding=8)
        g_p.pack(fill="x", pady=(0, 8))
        ttk.Button(g_p, text="List Registered Plugins", command=self.refresh_plugins).pack(fill="x", pady=2)
        ttk.Button(g_p, text="Load External Plugin (.py)…", command=self.load_plugin).pack(fill="x", pady=2)
        ttk.Button(g_p, text="Export HTML Report…", command=lambda: self.export_report("html")).pack(fill="x", pady=2)
        ttk.Button(g_p, text="Export LaTeX Table (.tex)…", command=lambda: self.export_report("tex")).pack(fill="x", pady=2)

        self.txt_out = tk.Text(ctrl, width=36, height=16, font=("Consolas", 9))
        self.txt_out.pack(fill="both", expand=True, pady=(4, 0))

        plot_f = ttk.Frame(self)
        plot_f.pack(side="left", fill="both", expand=True)
        self.fig = Figure(figsize=(7.5, 5.2), dpi=100)
        self.ax_top = self.fig.add_subplot(211)
        self.ax_res = self.fig.add_subplot(212, sharex=self.ax_top)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_f)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        style_matplotlib_figure(self.fig, self.app.theme_name)

    def _browse_xy(self) -> None:
        p = filedialog.askopenfilename(filetypes=[("1D WAXS", "*.xy *.dat *.txt *.csv"), ("All", "*.*")])
        if p:
            self.v_xy.set(p)

    def _log(self, text: str) -> None:
        self.txt_out.delete("1.0", "end")
        self.txt_out.insert("1.0", text)

    def run_pawley(self) -> None:
        p = self.v_xy.get().strip()
        if not p:
            messagebox.showwarning("Pawley", "Select a 1D WAXS curve (.xy/.dat).")
            return
        try:
            x, y, s, _, _ = read_1d_curve(p)
            # Heuristic: if x exceeds 12, assume 2theta deg and convert using wavelength
            if float(np.max(x)) > 12.0:
                q = (4.0 * np.pi / float(self.v_wl.get())) * np.sin(np.radians(x) / 2.0)
            else:
                q = x
            ref = PawleyProfileRefiner(lattice_system="cubic", centering="F", anisotropic=bool(self.v_aniso.get()))
            res = ref.refine(q, y, s, a_init=float(self.v_a.get()), d_init_nm=float(self.v_d.get()))
            self._last_pawley = res
            self.ax_top.clear(); self.ax_res.clear()
            self.ax_top.plot(res.q, res.I_obs, "o", ms=2, color="#64748b", label="Observed")
            self.ax_top.plot(res.q, res.I_calc, "-", lw=1.4, color="#D55E00", label=f"Pawley (Rwp={res.r_wp_pct:.2f}%)")
            self.ax_top.plot(res.q, res.I_bg, "--", lw=1.0, color="#009E73", label="Background")
            self.ax_top.legend(fontsize=8)
            self.ax_top.set_title(f"a={res.a:.5f} Å | D_iso={res.d_iso_nm:.1f} nm | R²={res.r2:.4f}")
            self.ax_res.plot(res.q, res.residuals, lw=0.8, color="#0072B2")
            self.ax_res.axhline(0, color="k", lw=0.6, ls=":")
            self.ax_res.set_xlabel("q (Å⁻¹)"); self.ax_res.set_ylabel("Residual")
            style_matplotlib_figure(self.fig, self.app.theme_name)
            self.canvas.draw()
            self._log(json.dumps(res.to_dict(), indent=2))
            self.app.set_status(f"Pawley complete: a={res.a:.5f} Å, D={res.d_iso_nm:.2f} nm, Rwp={res.r_wp_pct:.2f}%")
        except Exception as exc:
            messagebox.showerror("Pawley Error", str(exc))

    def refresh_plugins(self) -> None:
        self._log(json.dumps(GLOBAL_PLUGIN_REGISTRY.list_plugins(), indent=2))

    def load_plugin(self) -> None:
        p = filedialog.askopenfilename(filetypes=[("Python plugin", "*.py")])
        if not p:
            return
        try:
            mod = GLOBAL_PLUGIN_REGISTRY.load_plugin_file(p)
            self.refresh_plugins()
            self.app.set_status(f"Loaded plugin module: {mod}")
        except Exception as exc:
            messagebox.showerror("Plugin Error", str(exc))

    def export_report(self, fmt: str = "html") -> None:
        ext = ".html" if fmt == "html" else ".tex"
        p = filedialog.asksaveasfilename(defaultextension=ext, filetypes=[(fmt.upper(), f"*{ext}")])
        if not p:
            return
        metrics = {}
        tables = []
        if self._last_pawley is not None:
            r = self._last_pawley
            metrics = {"Lattice a (Å)": f"{r.a:.5f} ± {r.a_err:.5f}", "D_iso (nm)": f"{r.d_iso_nm:.2f}", "R_wp (%)": f"{r.r_wp_pct:.2f}"}
            tables.append({
                "title": "Pawley Reflections",
                "headers": ["HKL", "q0 (Å⁻¹)", "D_hkl (nm)", "ε_hkl (%)"],
                "rows": [[m["hkl"], m["q0"], m["d_hkl_nm"], m["eps_hkl_pct"]] for m in r.reflections],
            })
        data = ExperimentReportData(
            title="SynXS 2.1 Analysis Report",
            summary_metrics=metrics,
            tables=tables,
            methods_notes=["Negative clipping disabled by default (clip_negative=False)."],
        )
        rb = ReportBuilder(data, provenance_db=self.app.provenance_db)
        if fmt == "html":
            rb.write_html(p)
        else:
            rb.write_latex(p)
        self.app.set_status(f"Exported {fmt.upper()} report -> {p}")

    def apply_theme(self, theme_name: str) -> None:
        style_matplotlib_figure(self.fig, theme_name)
        self.canvas.draw_idle()
