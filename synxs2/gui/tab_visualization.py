# -*- coding: utf-8 -*-
"""Tab 3: Multi-Dimensional Visualization (Waterfall, 3D Surface, Contour, Kratky, Porod, 2D Cake)."""

from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ..io import load_geometry, load_mask, read_1d_curve, read_2d_image
from ..reduction import (
    ReductionResult,
    compute_hermans_orientation,
    decompose_azimuthal_harmonics,
    integrate_cake_2d,
)
from ..saxs_models import porod_debye_transform
from .theme import OKABE_ITO, style_matplotlib_axis


class VisualizationTab(ttk.Frame):
    """Multi-dimensional 1D series and 2D polar cake / anisotropy visualization tab."""

    def __init__(self, parent: tk.Misc, app: Any) -> None:
        super().__init__(parent, padding=8)
        self.app = app
        self.v_mode = tk.StringVar(value="waterfall")
        self.v_offset = tk.DoubleVar(value=0.25)
        self._build_ui()

    def _build_ui(self) -> None:
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 6))
        ttk.Button(bar, text="Load 1D Series…", command=self.load_series).pack(side="left", padx=2)
        ttk.Label(bar, text="  View:").pack(side="left")
        ttk.Combobox(
            bar, textvariable=self.v_mode,
            values=["waterfall", "contour", "surface3d", "kratky", "porod_debye", "cake_2d"],
            state="readonly", width=13,
        ).pack(side="left", padx=4)
        ttk.Label(bar, text="Offset:").pack(side="left")
        ttk.Entry(bar, textvariable=self.v_offset, width=6).pack(side="left", padx=2)
        ttk.Button(bar, text="Render", style="Accent.TButton", command=self.render).pack(side="left", padx=6)
        ttk.Button(bar, text="Save Figure (300 dpi)…", command=self.save_figure).pack(side="right", padx=4)

        self.fig = Figure(figsize=(9.0, 5.2), dpi=100)
        self.ax = self.fig.add_subplot(111)
        style_matplotlib_axis(self.ax, self.fig, self.app.theme_name)
        self.ax.set_title("Multi-Dimensional SAXS/WAXS Visualization")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas, self).update()

    def load_series(self) -> None:
        paths = filedialog.askopenfilenames(filetypes=[("1D curve", "*.dat *.xy *.txt *.csv"), ("All", "*.*")])
        if not paths:
            return
        loaded = []
        for p in sorted(paths):
            q, I, si, sq, hdr = read_1d_curve(p)
            hdr["source_name"] = os.path.basename(p)
            loaded.append(ReductionResult(q=q, intensity=I, sigma_i=si, sigma_q=sq, metadata=hdr))
        self.app.series_results = loaded
        self.app.last_result = loaded[0]
        self.app.set_status(f"Loaded {len(loaded)} curves into series.")
        self.render()

    def render(self) -> None:
        mode = self.v_mode.get()
        if mode == "cake_2d":
            self._render_cake()
            return
        series = self.app.series_results
        if not series:
            messagebox.showinfo("No data", "Load a 1D series or run a batch reduction first.")
            return

        self.fig.clear()
        if mode == "surface3d":
            ax = self.fig.add_subplot(111, projection="3d")
            q0 = series[0].q
            Y = np.vstack([np.interp(q0, r.q, r.intensity) for r in series])
            T = Y.shape[0]
            Q, Tgrid = np.meshgrid(q0, np.arange(T))
            ax.plot_surface(Q, Tgrid, Y, cmap="viridis", linewidth=0, antialiased=True)
            ax.set_xlabel("q"); ax.set_ylabel("Frame"); ax.set_zlabel("I")
            ax.set_title("3D Intensity Surface I(q, t)")
            self.ax = ax
        else:
            ax = self.fig.add_subplot(111)
            style_matplotlib_axis(ax, self.fig, self.app.theme_name)
            if mode == "waterfall":
                span = max(float(np.nanmax(series[0].intensity) - np.nanmin(series[0].intensity)), 1e-6)
                off = float(self.v_offset.get()) * span
                for i, r in enumerate(series):
                    ax.plot(r.q, r.intensity + i * off, lw=1.1, color=OKABE_ITO[i % len(OKABE_ITO)])
                ax.set_xlabel("q"); ax.set_ylabel("I + offset")
                ax.set_title(f"2D Waterfall ({len(series)} curves)")
            elif mode == "contour":
                q0 = series[0].q
                Y = np.vstack([np.interp(q0, r.q, r.intensity) for r in series])
                im = ax.contourf(q0, np.arange(len(series)), Y, levels=24, cmap="viridis")
                self.fig.colorbar(im, ax=ax, shrink=0.85, label="Intensity")
                ax.set_xlabel("q"); ax.set_ylabel("Frame index")
                ax.set_title("Filled Contour Map I(q, t)")
            elif mode == "kratky":
                for i, r in enumerate(series[:12]):
                    ax.plot(r.q, (r.q ** 2) * r.intensity, lw=1.1, color=OKABE_ITO[i % len(OKABE_ITO)])
                ax.set_xlabel("q"); ax.set_ylabel("q² · I(q)")
                ax.set_title("Kratky Plot (q²·I vs q)")
            elif mode == "porod_debye":
                for i, r in enumerate(series[:12]):
                    q4, q4i = porod_debye_transform(r.q, r.intensity)
                    ax.plot(q4, q4i, lw=1.1, color=OKABE_ITO[i % len(OKABE_ITO)])
                ax.set_xlabel("q⁴"); ax.set_ylabel("q⁴ · I(q)")
                ax.set_title("Porod-Debye Plot (q⁴·I vs q⁴)")
            self.ax = ax
        self.fig.tight_layout()
        self.canvas.draw()

    def _render_cake(self) -> None:
        img_path = self.app.tab_reduction.v_img.get()
        poni_path = self.app.tab_reduction.v_poni.get()
        if not (img_path and poni_path):
            messagebox.showinfo("Need 2D image", "Select a 2D image and PONI file in Tab 1 first.")
            return
        try:
            img, _ = read_2d_image(img_path, frame_index=int(self.app.tab_reduction.v_frame.get()))
            ai = load_geometry(poni_path)
            mp = self.app.tab_reduction.v_mask.get()
            mask = load_mask(mp) if mp else None
            cake = integrate_cake_2d(img, ai, npt_rad=300, npt_azim=180, mask=mask)
            aniso = decompose_azimuthal_harmonics(cake)
            self.fig.clear()
            ax1 = self.fig.add_subplot(121)
            im = ax1.imshow(
                np.log10(np.maximum(cake.intensity_2d, 0.0) + 1.0),
                aspect="auto", origin="lower",
                extent=[cake.q[0], cake.q[-1], cake.chi_deg[0], cake.chi_deg[-1]],
                cmap="viridis",
            )
            self.fig.colorbar(im, ax=ax1, shrink=0.82)
            ax1.set_xlabel("q"); ax1.set_ylabel("Azimuth χ (deg)")
            ax1.set_title("2D Polar Cake I(q, χ)")
            ax2 = self.fig.add_subplot(122)
            style_matplotlib_axis(ax2, self.fig, self.app.theme_name)
            ax2.plot(aniso.q, aniso.anisotropy_index, color=OKABE_ITO[1], lw=1.3)
            ax2.set_xlabel("q"); ax2.set_ylabel("Anisotropy Index")
            ax2.set_title(f"Global AI={aniso.global_anisotropy_index:.3f} (χ₀={aniso.global_chi0_deg:.1f}°)")
            self.ax = ax2
            self.fig.tight_layout()
            self.canvas.draw()
            try:
                q_mid = float(0.5 * (cake.q[0] + cake.q[-1]))
                span = float(0.1 * (cake.q[-1] - cake.q[0]))
                h = compute_hermans_orientation(cake, (q_mid - span, q_mid + span))
                self.app.set_status(f"2D Cake OK | AI={aniso.global_anisotropy_index:.3f}, Herman f_H={h.herman_f:.3f}±{h.herman_f_err:.3f}")
            except Exception:
                self.app.set_status(f"2D Cake OK | AI={aniso.global_anisotropy_index:.3f}")
        except Exception as exc:
            messagebox.showerror("2D Cake error", str(exc))

    def save_figure(self) -> None:
        p = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")])
        if p:
            self.fig.savefig(p, dpi=300, bbox_inches="tight")
            self.app.set_status(f"Saved figure -> {p}")

    def apply_theme(self, theme_name: str) -> None:
        if hasattr(self.ax, "spines"):
            style_matplotlib_axis(self.ax, self.fig, theme_name)
            self.canvas.draw_idle()
