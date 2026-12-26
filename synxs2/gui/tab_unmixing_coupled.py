# -*- coding: utf-8 -*-
"""Tab 5: Engine 4 Warped Differentiable MCR (Rank Selector + MCR-ALS Compare) & Engine 3 Coupled SAXS-WAXS."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ..coupled import coupled_saxs_waxs_refinement
from ..io import load_calibrant_cif, read_1d_curve
from ..unmixing import WarpedDifferentiableMCR, run_mcr_als, select_chemical_rank
from .theme import OKABE_ITO, style_matplotlib_axis


class UnmixingCoupledTab(ttk.Frame):
    """Warped MCR (Engine 4) + Coupled SAXS-WAXS (Engine 3) + CIF calibrant peak overlay."""

    def __init__(self, parent: tk.Misc, app: Any) -> None:
        super().__init__(parent, padding=8)
        self.app = app
        self.v_k = tk.IntVar(value=2)
        self.v_kin = tk.StringVar(value="none")
        self.v_max_eps = tk.DoubleVar(value=0.05)
        self.v_saxs = tk.StringVar()
        self.v_waxs = tk.StringVar()
        self.v_cif = tk.StringVar()
        self._build_ui()

    def _build_ui(self) -> None:
        bar1 = ttk.LabelFrame(self, text="Engine 4: Strain/Swelling-Decoupled Phase Unmixing (Series from Tab 1/3)", padding=5)
        bar1.pack(fill="x", pady=(0, 4))
        ttk.Label(bar1, text="K:").pack(side="left")
        ttk.Spinbox(bar1, from_=2, to=6, textvariable=self.v_k, width=4).pack(side="left", padx=3)
        ttk.Label(bar1, text="Kinetics:").pack(side="left", padx=(6, 2))
        ttk.Combobox(bar1, textvariable=self.v_kin, values=["none", "first_order", "avrami"], state="readonly", width=11).pack(side="left", padx=3)
        ttk.Label(bar1, text="Max strain:").pack(side="left", padx=(6, 2))
        ttk.Entry(bar1, textvariable=self.v_max_eps, width=6).pack(side="left", padx=2)
        ttk.Button(bar1, text="Suggest Rank (SVD)", command=self.run_rank_check).pack(side="left", padx=5)
        ttk.Button(bar1, text="Run Warped MCR vs MCR-ALS", style="Accent.TButton", command=self.run_warped_mcr).pack(side="left", padx=4)

        bar2 = ttk.LabelFrame(self, text="Engine 3: Coupled SAXS-WAXS & CIF Calibrant Overlay", padding=5)
        bar2.pack(fill="x", pady=(0, 6))
        ttk.Label(bar2, text="SAXS:").pack(side="left")
        ttk.Entry(bar2, textvariable=self.v_saxs, width=22).pack(side="left", padx=3)
        ttk.Button(bar2, text="…", width=3, command=lambda: self._browse(self.v_saxs, "dat")).pack(side="left")
        ttk.Label(bar2, text=" WAXS:").pack(side="left")
        ttk.Entry(bar2, textvariable=self.v_waxs, width=22).pack(side="left", padx=3)
        ttk.Button(bar2, text="…", width=3, command=lambda: self._browse(self.v_waxs, "dat")).pack(side="left")
        ttk.Button(bar2, text="Run Coupled", command=self.run_coupled).pack(side="left", padx=6)
        ttk.Label(bar2, text=" CIF Ref:").pack(side="left")
        ttk.Entry(bar2, textvariable=self.v_cif, width=18).pack(side="left", padx=3)
        ttk.Button(bar2, text="…", width=3, command=lambda: self._browse(self.v_cif, "cif")).pack(side="left")
        ttk.Button(bar2, text="Check CIF Peaks", command=self.preview_cif).pack(side="left", padx=4)

        self.fig = Figure(figsize=(9.5, 4.7), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas, self).update()

        self.txt = tk.Text(self, height=5, wrap="word")
        self.txt.pack(fill="x", pady=(4, 0))

    def _browse(self, var: tk.Variable, kind: str) -> None:
        ft = [("CIF crystal structure", "*.cif")] if kind == "cif" else [("1D curve", "*.dat *.xy *.txt *.csv")]
        p = filedialog.askopenfilename(filetypes=ft + [("All", "*.*")])
        if p:
            var.set(p)

    def _show(self, msg: str) -> None:
        self.txt.delete("1.0", "end")
        self.txt.insert("end", msg)

    def run_rank_check(self) -> None:
        series = self.app.series_results
        if len(series) < 3:
            messagebox.showinfo("Need series", "Load >= 3 curves in Tab 3 first.")
            return
        q0 = series[0].q
        Y = np.vstack([np.interp(q0, r.q, r.intensity) for r in series])
        rk = select_chemical_rank(q0, Y, k_max=min(6, len(series) - 1))
        self._show(
            f"SVD Malinowski IND suggests K = {rk.svd_suggested_k}\n"
            f"Explained variance ratios (top 6): {[round(float(x), 4) for x in rk.explained_var_ratio[:6]]}"
        )

    def run_warped_mcr(self) -> None:
        series = self.app.series_results
        if len(series) < 2:
            messagebox.showinfo("Need series", "Load >= 2 curves in Tab 3 or run a batch reduction first.")
            return
        try:
            q0 = series[0].q
            Y = np.vstack([np.interp(q0, r.q, r.intensity) for r in series])
            k_val = int(self.v_k.get())
            kin = None if self.v_kin.get() == "none" else self.v_kin.get()
            als = run_mcr_als(Y, n_components=k_val, closure=True, max_iter=80)
            res = WarpedDifferentiableMCR(
                n_components=k_val, max_strain=float(self.v_max_eps.get()), kinetic_model=kin, device="auto"
            ).fit(q0, Y)
            self.fig.clear()
            ax1 = self.fig.add_subplot(131)
            ax2 = self.fig.add_subplot(132)
            ax3 = self.fig.add_subplot(133)
            for ax in (ax1, ax2, ax3):
                style_matplotlib_axis(ax, self.fig, self.app.theme_name)
            for k in range(k_val):
                col = OKABE_ITO[k % len(OKABE_ITO)]
                ax1.plot(res.q, res.components_S_q[k], color=col, lw=1.4, label=f"S_{k}")
                ax2.plot(res.t_coords, res.concentrations_C[:, k], "o-", color=col, ms=3.5, label=f"Warped c_{k}")
                ax3.plot(res.t_coords, res.strain_eps[:, k] * 100.0, "s-", color=col, ms=3.5, label=f"ε_{k} (%)")
            ax1.set_title("Pure Spectra S_k(q)"); ax1.legend(fontsize=7.5)
            ax2.set_title(f"Fractions (R²={res.r2:.4f})"); ax2.legend(fontsize=7.5)
            ax3.set_title("Decoupled Strain (%)"); ax3.legend(fontsize=7.5)
            self.fig.tight_layout(); self.canvas.draw()
            self._show(
                f"Device: {res.device} | MCR-ALS R²={als.r2:.5f} (LOF={als.lof_pct:.2f}%) "
                f"vs Warped MCR R²={res.r2:.5f} (χ²_red={res.chi2_red:.3f})\n"
                f"Kinetics: { {k: round(float(v), 5) for k, v in (res.kinetic_params or {}).items() if isinstance(v, (int, float))} }"
            )
        except Exception as exc:
            messagebox.showerror("Warped MCR error", str(exc))

    def run_coupled(self) -> None:
        try:
            qs, Is, ss, _, _ = read_1d_curve(self.v_saxs.get())
            qw, Iw, sw, _, _ = read_1d_curve(self.v_waxs.get())
            res = coupled_saxs_waxs_refinement(qs, Is, qw, Iw, saxs_sigma=ss, waxs_sigma=sw)
            self.fig.clear()
            ax1 = self.fig.add_subplot(121)
            ax2 = self.fig.add_subplot(122)
            style_matplotlib_axis(ax1, self.fig, self.app.theme_name)
            style_matplotlib_axis(ax2, self.fig, self.app.theme_name)
            ax1.plot(res["saxs"]["z"], res["saxs"]["gamma1"], color=OKABE_ITO[0], lw=1.6, label="γ₁(z)")
            ax1.axvline(res["L_long_period"], color=OKABE_ITO[1], ls="--", label=f"L={res['L_long_period']:.1f}")
            ax1.axvline(res["L_c"], color=OKABE_ITO[2], ls=":", label=f"L_c={res['L_c']:.1f}")
            ax1.axhline(0, color="#334155", lw=0.7)
            ax1.set_title(f"Babinet: {res['babinet_status']}"); ax1.legend(fontsize=8)
            ax2.plot(res["waxs"]["q"], res["waxs"]["I_obs"], ".", ms=2.5, color="#64748b", label="Obs")
            ax2.plot(res["waxs"]["q"], res["waxs"]["I_fit"], "-", lw=1.5, color=OKABE_ITO[1], label="Fit")
            ax2.set_title(f"Xc={res['Xc_waxs']:.3f} | φ_stacks={res['phi_stacks']:.3f}"); ax2.legend(fontsize=8)
            self.fig.tight_layout(); self.canvas.draw()
            self._show(
                f"Coupled SAXS-WAXS: L={res['L_long_period']:.2f} | L_c={res['L_c']:.2f} | L_a={res['L_a']:.2f}\n"
                f"phi_c^SAXS={res['phi_c_saxs']:.3f} | Xc^WAXS={res['Xc_waxs']:.3f}±{res['Xc_waxs_err']:.3f} | "
                f"phi_stacks={res['phi_stacks']:.3f}±{res['phi_stacks_err']:.3f} | {res['babinet_status']}"
            )
        except Exception as exc:
            messagebox.showerror("Coupled analysis error", str(exc))

    def preview_cif(self) -> None:
        if not self.v_cif.get():
            messagebox.showinfo("No CIF", "Select a CIF crystal structure file first.")
            return
        try:
            refs = load_calibrant_cif(self.v_cif.get())
            lines = [f"Calibrant CIF reflections (q_A^-1, d_A, hkl) — top 12 of {len(refs)}:"]
            for qv, dv, hkl in refs[:12]:
                lines.append(f"  ({hkl})  q = {qv:.4f} A^-1   d = {dv:.4f} A")
            self._show("\n".join(lines))
        except Exception as exc:
            messagebox.showerror("CIF error", str(exc))

    def apply_theme(self, theme_name: str) -> None:
        self.canvas.draw_idle()
