# -*- coding: utf-8 -*-
"""Tab 4: SAXS Modeling (Auto-Guinier, Porod, Bayesian IFT P(r), Analytical & 3-Slab Bilayer Models)."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ..io import read_1d_curve
from ..reduction import ReductionResult
from ..saxs_models import (
    SAXSModelFitter,
    auto_guinier,
    bayesian_indirect_fourier_transform,
    porod_analysis,
)
from ..saxs_models.form_factors import MODEL_REGISTRY
from .theme import OKABE_ITO, style_matplotlib_axis


class SAXSModelingTab(ttk.Frame):
    """Classical & Bayesian SAXS modeling tab (Guinier, Porod, BIFT, Form Factors)."""

    def __init__(self, parent: tk.Misc, app: Any) -> None:
        super().__init__(parent, padding=8)
        self.app = app
        self.v_path = tk.StringVar()
        self.v_model = tk.StringVar(value="lamellar_bilayer_3slab")
        self._build_ui()

    def _build_ui(self) -> None:
        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 6))
        ttk.Label(top, text="SAXS 1D:").pack(side="left")
        ttk.Entry(top, textvariable=self.v_path, width=30).pack(side="left", padx=4)
        ttk.Button(top, text="…", width=3, command=self._browse).pack(side="left")
        ttk.Button(top, text="Use Active", command=self._use_active).pack(side="left", padx=4)
        ttk.Button(top, text="Auto-Guinier", command=self.run_guinier).pack(side="left", padx=3)
        ttk.Button(top, text="Porod", command=self.run_porod).pack(side="left", padx=3)
        ttk.Button(top, text="BIFT P(r)", command=self.run_bift).pack(side="left", padx=3)
        ttk.Label(top, text="  Model:").pack(side="left")
        ttk.Combobox(top, textvariable=self.v_model, values=sorted(MODEL_REGISTRY.keys()), state="readonly", width=20).pack(side="left", padx=4)
        ttk.Button(top, text="Fit Model", style="Accent.TButton", command=self.run_model).pack(side="left", padx=4)

        self.fig = Figure(figsize=(8.8, 4.6), dpi=100)
        self.ax1 = self.fig.add_subplot(121)
        self.ax2 = self.fig.add_subplot(122)
        style_matplotlib_axis(self.ax1, self.fig, self.app.theme_name)
        style_matplotlib_axis(self.ax2, self.fig, self.app.theme_name)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas, self).update()

        self.txt = tk.Text(self, height=6, wrap="word")
        self.txt.pack(fill="x", pady=(4, 0))

    def _browse(self) -> None:
        p = filedialog.askopenfilename(filetypes=[("1D curve", "*.dat *.xy *.txt *.csv"), ("All", "*.*")])
        if p:
            self.v_path.set(p)

    def _use_active(self) -> None:
        if self.app.last_result is not None:
            self.v_path.set("<active>")

    def _load_curve(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        p = self.v_path.get()
        if p == "<active>" or (not p and self.app.last_result is not None):
            r: ReductionResult = self.app.last_result
            return r.q, r.intensity, r.sigma_i
        if not p:
            raise ValueError("Select a 1D SAXS curve or click 'Use Active'.")
        q, I, si, _, _ = read_1d_curve(p)
        return q, I, si

    def _show(self, msg: str) -> None:
        self.txt.delete("1.0", "end")
        self.txt.insert("end", msg)

    def run_guinier(self) -> None:
        try:
            q, I, si = self._load_curve()
            g = auto_guinier(q, I, si)
            self.ax1.clear(); self.ax2.clear()
            style_matplotlib_axis(self.ax1, self.fig, self.app.theme_name)
            style_matplotlib_axis(self.ax2, self.fig, self.app.theme_name)
            self.ax1.plot(g.q_window ** 2, g.ln_i_obs, "o", ms=4, color=OKABE_ITO[0], label="Obs")
            self.ax1.plot(g.q_window ** 2, g.ln_i_fit, "-", lw=1.6, color=OKABE_ITO[1], label="Guinier fit")
            self.ax1.set_xlabel("q²"); self.ax1.set_ylabel("ln I(q)")
            self.ax1.set_title(f"Rg = {g.rg:.2f} ± {g.rg_err:.2f} | q_max·Rg = {g.q_max_rg:.2f}")
            self.ax1.legend(fontsize=8)
            self.ax2.plot(g.q_window, g.ln_i_obs - g.ln_i_fit, "o-", ms=3.5, color=OKABE_ITO[2])
            self.ax2.axhline(0, color="#334155", ls=":")
            self.ax2.set_xlabel("q"); self.ax2.set_ylabel("Residual")
            self.ax2.set_title(f"R² = {g.r2:.4f}, χ²_red = {g.chi2_red:.2f}")
            self.fig.tight_layout(); self.canvas.draw()
            self._show(f"Auto-Guinier: Rg = {g.rg:.3f} +/- {g.rg_err:.3f} | I(0) = {g.i0:.4e} +/- {g.i0_err:.2e} | window=[{g.q_min_used:.4f}, {g.q_max_used:.4f}] ({g.n_points} pts) | R²={g.r2:.4f}")
        except Exception as exc:
            messagebox.showerror("Guinier error", str(exc))

    def run_porod(self) -> None:
        try:
            q, I, si = self._load_curve()
            p = porod_analysis(q, I, si)
            self.ax1.clear(); self.ax2.clear()
            style_matplotlib_axis(self.ax1, self.fig, self.app.theme_name)
            style_matplotlib_axis(self.ax2, self.fig, self.app.theme_name)
            self.ax1.loglog(q, np.maximum(I, 1e-12), ".", ms=3, color=OKABE_ITO[0], label="Obs")
            qp = np.linspace(p.porod_q_range[0], p.porod_q_range[1], 80)
            self.ax1.loglog(qp, np.maximum(p.kp_porod * qp ** -4 + p.b_fluct, 1e-12), "-", lw=1.6, color=OKABE_ITO[1], label="Porod fit")
            self.ax1.set_xlabel("q"); self.ax1.set_ylabel("I(q)")
            self.ax1.set_title("Porod Regime Fit"); self.ax1.legend(fontsize=8)
            self.ax2.plot(q ** 4, (q ** 4) * I, lw=1.2, color=OKABE_ITO[2])
            self.ax2.set_xlabel("q⁴"); self.ax2.set_ylabel("q⁴ · I(q)")
            self.ax2.set_title(f"Q = {p.q_invariant:.4e} | Vp = {p.porod_volume:.1f}")
            self.fig.tight_layout(); self.canvas.draw()
            self._show(f"Porod: Kp={p.kp_porod:.4e} +/- {p.kp_porod_err:.2e} | B={p.b_fluct:.4e} | Q={p.q_invariant:.4e} | Vp={p.porod_volume:.2f} | S/V={p.specific_surface_ratio:.4f}")
        except Exception as exc:
            messagebox.showerror("Porod error", str(exc))

    def run_bift(self) -> None:
        try:
            q, I, si = self._load_curve()
            res = bayesian_indirect_fourier_transform(q, I, si)
            self.ax1.clear(); self.ax2.clear()
            style_matplotlib_axis(self.ax1, self.fig, self.app.theme_name)
            style_matplotlib_axis(self.ax2, self.fig, self.app.theme_name)
            self.ax1.plot(res.q, res.I_obs, ".", ms=3, color="#64748b", label="Obs")
            self.ax1.plot(res.q, res.I_fit, "-", lw=1.6, color=OKABE_ITO[0], label="BIFT fit")
            self.ax1.set_xlabel("q"); self.ax1.set_ylabel("I(q)")
            self.ax1.set_title(f"BIFT Fit (χ²_red={res.chi2_red:.2f})"); self.ax1.legend(fontsize=8)
            self.ax2.plot(res.r, res.p_r, "-", lw=1.6, color=OKABE_ITO[1], label="P(r)")
            self.ax2.fill_between(res.r, res.p_r - res.sigma_p_r, res.p_r + res.sigma_p_r, color=OKABE_ITO[1], alpha=0.25)
            self.ax2.axhline(0, color="#334155", ls=":")
            self.ax2.set_xlabel("r"); self.ax2.set_ylabel("P(r)")
            self.ax2.set_title(f"D_max={res.d_max:.1f} | Rg^IFT={res.rg_ift:.2f}±{res.rg_ift_err:.2f}")
            self.fig.tight_layout(); self.canvas.draw()
            self._show(f"BIFT: D_max={res.d_max:.2f} | Rg={res.rg_ift:.3f} +/- {res.rg_ift_err:.3f} | I(0)={res.i0_ift:.4e} | log_ev={res.log_evidence:.2f} | χ²_red={res.chi2_red:.2f}")
        except Exception as exc:
            messagebox.showerror("BIFT error", str(exc))

    def run_model(self) -> None:
        try:
            q, I, si = self._load_curve()
            mname = self.v_model.get()
            fitter = SAXSModelFitter(mname)
            # Sensible positive defaults for common models
            defaults = {
                "sphere": {"scale": 1.0, "radius": 25.0, "sld_diff": 1.0, "bg": 0.0, "pd_sigma": 0.05},
                "guinier_porod": {"scale": max(float(np.max(I)), 1e-3), "rg": 20.0, "porod_exp": 4.0, "dim": 0.0, "bg": 0.0},
                "lamellar_bilayer_3slab": {"scale": 1e-3, "d_head": 8.0, "d_tail": 14.0, "rho_ratio": -0.6, "d_spacing": 64.0, "n_layers": 4.0, "caille_eta": 0.08, "bg": 0.0},
            }.get(mname, {})
            res = fitter.fit(q, I, si, initial=defaults)
            self.ax1.clear(); self.ax2.clear()
            style_matplotlib_axis(self.ax1, self.fig, self.app.theme_name)
            style_matplotlib_axis(self.ax2, self.fig, self.app.theme_name)
            self.ax1.plot(res.q, res.I_obs, ".", ms=3, color="#64748b", label="Obs")
            self.ax1.plot(res.q, res.I_fit, "-", lw=1.6, color=OKABE_ITO[1], label=f"{mname} fit")
            self.ax1.set_xlabel("q"); self.ax1.set_ylabel("I(q)"); self.ax1.legend(fontsize=8)
            self.ax1.set_title(f"{mname} (R²={res.r2:.4f})")
            self.ax2.plot(res.q, res.residuals, "o-", ms=2.5, color=OKABE_ITO[2])
            self.ax2.axhline(0, color="#334155", ls=":")
            self.ax2.set_xlabel("q"); self.ax2.set_ylabel("Residual")
            self.ax2.set_title(f"χ²_red = {res.chi2_red:.2f}")
            self.fig.tight_layout(); self.canvas.draw()
            lines = [f"Model: {mname} | R²={res.r2:.5f} | χ²_red={res.chi2_red:.3f}"]
            for k, v in res.params.items():
                lines.append(f"  {k} = {v:.5g} +/- {res.param_errors.get(k, 0.0):.2g}")
            self._show("\n".join(lines))
        except Exception as exc:
            messagebox.showerror("Model fit error", str(exc))

    def apply_theme(self, theme_name: str) -> None:
        style_matplotlib_axis(self.ax1, self.fig, theme_name)
        style_matplotlib_axis(self.ax2, self.fig, theme_name)
        self.canvas.draw_idle()
