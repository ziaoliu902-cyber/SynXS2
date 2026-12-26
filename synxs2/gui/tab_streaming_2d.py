# -*- coding: utf-8 -*-
"""Tab 7: Online Streaming Monitor, 2D Bragg Ring Stress Ellipse & GIWAXS (q_r, q_z) Viewer."""

from __future__ import annotations

import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..io import load_geometry, load_mask, read_2d_image
from ..reciprocal import extract_pole_figure_cut, fit_2d_ring_strain_ellipse, remap_to_qr_qz
from ..reduction import integrate_cake_2d
from ..streaming import LiveStreamConfig, run_folder_stream_replay
from .theme import style_matplotlib_figure


class Streaming2DTab(ttk.Frame):
    """Tab integrating live folder streaming replay, 2D ring stress ellipse, and GIWAXS mapping."""

    def __init__(self, parent: ttk.Notebook, app: Any) -> None:
        super().__init__(parent, padding=8)
        self.app = app
        self._build_ui()

    def _build_ui(self) -> None:
        ctrl = ttk.Frame(self, padding=(0, 0, 10, 0))
        ctrl.pack(side="left", fill="y")

        # Streaming Replay group
        g_s = ttk.LabelFrame(ctrl, text="Online Streaming Replay", padding=8)
        g_s.pack(fill="x", pady=(0, 8))
        self.v_folder = tk.StringVar()
        self.v_max_frames = tk.IntVar(value=50)
        self.v_workers = tk.IntVar(value=2)
        ttk.Label(g_s, text="Detector Folder:").pack(anchor="w")
        r = ttk.Frame(g_s); r.pack(fill="x", pady=2)
        ttk.Entry(r, textvariable=self.v_folder, width=22).pack(side="left", fill="x", expand=True)
        ttk.Button(r, text="…", width=3, command=self._browse_folder).pack(side="left", padx=2)
        rf = ttk.Frame(g_s); rf.pack(fill="x", pady=2)
        ttk.Label(rf, text="Max frames:").pack(side="left")
        ttk.Entry(rf, textvariable=self.v_max_frames, width=6).pack(side="left", padx=4)
        ttk.Label(rf, text="Workers:").pack(side="left")
        ttk.Entry(rf, textvariable=self.v_workers, width=4).pack(side="left", padx=2)
        ttk.Button(g_s, text="Run Streaming Replay", command=self.run_streaming_replay).pack(fill="x", pady=(4, 0))

        # 2D Stress Ellipse & GIWAXS group
        g_r = ttk.LabelFrame(ctrl, text="2D Stress Ellipse / GIWAXS", padding=8)
        g_r.pack(fill="x", pady=(0, 8))
        self.v_img = tk.StringVar()
        self.v_poni = tk.StringVar()
        self.v_mask = tk.StringVar()
        self.v_qtarget = tk.DoubleVar(value=2.796)
        self.v_alpha_i = tk.DoubleVar(value=0.15)
        self.v_frame = tk.IntVar(value=0)
        for lbl, var, fn in [
            ("2D Image / H5:", self.v_img, lambda: self._pick_file(self.v_img)),
            ("PONI file:", self.v_poni, lambda: self._pick_file(self.v_poni)),
            ("Mask (opt):", self.v_mask, lambda: self._pick_file(self.v_mask)),
        ]:
            ttk.Label(g_r, text=lbl).pack(anchor="w")
            rw = ttk.Frame(g_r); rw.pack(fill="x", pady=1)
            ttk.Entry(rw, textvariable=var, width=22).pack(side="left", fill="x", expand=True)
            ttk.Button(rw, text="…", width=3, command=fn).pack(side="left", padx=2)
        rp = ttk.Frame(g_r); rp.pack(fill="x", pady=2)
        ttk.Label(rp, text="q0 (Å⁻¹):").pack(side="left")
        ttk.Entry(rp, textvariable=self.v_qtarget, width=7).pack(side="left", padx=3)
        ttk.Label(rp, text="αi (°):").pack(side="left")
        ttk.Entry(rp, textvariable=self.v_alpha_i, width=5).pack(side="left", padx=2)
        ttk.Button(g_r, text="Fit 2D Ring Stress Ellipse", command=self.run_stress_ellipse).pack(fill="x", pady=(4, 2))
        ttk.Button(g_r, text="Remap GIWAXS (qr, qz)", command=self.run_giwaxs_remap).pack(fill="x", pady=2)

        self.txt_out = tk.Text(ctrl, width=34, height=12, font=("Consolas", 9))
        self.txt_out.pack(fill="both", expand=True, pady=(4, 0))

        # Plot area
        plot_f = ttk.Frame(self)
        plot_f.pack(side="left", fill="both", expand=True)
        self.fig = Figure(figsize=(7.5, 5.2), dpi=100)
        self.ax1 = self.fig.add_subplot(121)
        self.ax2 = self.fig.add_subplot(122)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_f)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        style_matplotlib_figure(self.fig, self.app.theme_name)

    def _browse_folder(self) -> None:
        d = filedialog.askdirectory()
        if d:
            self.v_folder.set(d)

    def _pick_file(self, var: tk.StringVar) -> None:
        p = filedialog.askopenfilename()
        if p:
            var.set(p)

    def _log(self, text: str) -> None:
        self.txt_out.delete("1.0", "end")
        self.txt_out.insert("1.0", text)

    def run_streaming_replay(self) -> None:
        folder = self.v_folder.get().strip()
        poni = self.v_poni.get().strip() or self.app.tab_reduction.v_poni.get().strip()
        if not (folder and poni):
            messagebox.showwarning("Streaming", "Provide both detector folder and PONI file.")
            return
        try:
            ai = load_geometry(poni)
            mp = self.v_mask.get().strip() or self.app.tab_reduction.v_mask.get().strip()
            mask = load_mask(mp) if mp else None
            cfg = LiveStreamConfig(n_workers=int(self.v_workers.get()))
            rep = run_folder_stream_replay(
                folder, ai, static_mask=mask, config=cfg, max_frames=int(self.v_max_frames.get()), n_blocks=6
            )
            self.ax1.clear(); self.ax2.clear()
            self.ax1.plot(rep.frame_latencies_ms, lw=1.0, color="#0072B2")
            self.ax1.set_title(f"Latency ({rep.metrics.fps:.1f} FPS)")
            self.ax1.set_xlabel("Frame"); self.ax1.set_ylabel("ms")
            self.ax2.imshow(np.maximum(rep.block_means, 0.0), aspect="auto", origin="lower", cmap="viridis")
            self.ax2.set_title("Time-binned Waterfall")
            self.ax2.set_xlabel("q bin"); self.ax2.set_ylabel("Block")
            style_matplotlib_figure(self.fig, self.app.theme_name)
            self.canvas.draw()
            self._log(json.dumps(rep.to_dict(), indent=2))
            self.app.set_status(f"Streaming replay done: {rep.n_files} frames @ {rep.metrics.fps:.1f} FPS")
        except Exception as exc:
            messagebox.showerror("Streaming Error", str(exc))

    def run_stress_ellipse(self) -> None:
        img_p = self.v_img.get().strip()
        poni = self.v_poni.get().strip() or self.app.tab_reduction.v_poni.get().strip()
        if not (img_p and poni):
            messagebox.showwarning("Stress Ellipse", "Provide 2D image and PONI file.")
            return
        try:
            ai = load_geometry(poni)
            mp = self.v_mask.get().strip() or self.app.tab_reduction.v_mask.get().strip()
            mask = load_mask(mp) if mp else None
            img, _ = read_2d_image(img_p, frame_index=int(self.v_frame.get()))
            qt = float(self.v_qtarget.get())
            cake = integrate_cake_2d(img, ai, npt_rad=260, npt_azim=180, mask=mask, radial_range=(qt - 0.3, qt + 0.3))
            res = fit_2d_ring_strain_ellipse(cake, q_target=qt)
            self.ax1.clear(); self.ax2.clear()
            self.ax1.errorbar(res.chi_deg, res.q_obs, yerr=res.q_obs_err, fmt="o", ms=3, color="#0072B2", label="Observed")
            order = np.argsort(res.chi_deg)
            self.ax1.plot(res.chi_deg[order], res.q_fit[order], "-", color="#D55E00", lw=1.6, label="Ellipse fit")
            self.ax1.set_xlabel("χ (deg)"); self.ax1.set_ylabel("q_peak (Å⁻¹)")
            self.ax1.set_title(f"Ring Ellipticity (R²={res.r2:.3f})"); self.ax1.legend(fontsize=8)
            self.ax2.imshow(np.log10(np.maximum(cake.intensity_2d, 0.0) + 1.0), aspect="auto", origin="lower", cmap="viridis")
            self.ax2.set_title("2D Polar Cake")
            style_matplotlib_figure(self.fig, self.app.theme_name)
            self.canvas.draw()
            self._log(json.dumps(res.to_dict(), indent=2))
            self.app.set_status(f"2D Stress Ellipse: Δσ={res.delta_sigma_mpa:.1f} MPa, R²={res.r2:.3f}")
        except Exception as exc:
            messagebox.showerror("Stress Ellipse Error", str(exc))

    def run_giwaxs_remap(self) -> None:
        img_p = self.v_img.get().strip()
        poni = self.v_poni.get().strip() or self.app.tab_reduction.v_poni.get().strip()
        if not (img_p and poni):
            messagebox.showwarning("GIWAXS", "Provide 2D image and PONI file.")
            return
        try:
            ai = load_geometry(poni)
            mp = self.v_mask.get().strip() or self.app.tab_reduction.v_mask.get().strip()
            mask = load_mask(mp) if mp else None
            img, _ = read_2d_image(img_p, frame_index=int(self.v_frame.get()))
            rmap = remap_to_qr_qz(img, ai, alpha_i_deg=float(self.v_alpha_i.get()), mask=mask, n_qr=180, n_qz=180)
            self.ax1.clear(); self.ax2.clear()
            self.ax1.imshow(
                np.log10(np.maximum(np.nan_to_num(rmap.intensity, nan=0.0), 0.0) + 1.0),
                aspect="auto", origin="lower",
                extent=[rmap.qr[0], rmap.qr[-1], rmap.qz[0], rmap.qz[-1]],
                cmap="inferno",
            )
            self.ax1.set_xlabel("q_r (Å⁻¹)"); self.ax1.set_ylabel("q_z (Å⁻¹)")
            self.ax1.set_title(f"GIWAXS (αi={rmap.geometry.alpha_i_deg}°)")
            try:
                pf = extract_pole_figure_cut(rmap, q_center=float(self.v_qtarget.get()), q_width=0.14)
                self.ax2.plot(pf["chi_deg"], pf["intensity"], color="#0072B2", lw=1.4)
                self.ax2.set_title(f"Pole Figure (fH={pf['hermans_fH']:.3f})")
                self.ax2.set_xlabel("χ (deg)"); self.ax2.set_ylabel("I(χ)")
            except Exception:
                self.ax2.text(0.5, 0.5, "Pole figure outside range", ha="center", va="center", transform=self.ax2.transAxes)
            style_matplotlib_figure(self.fig, self.app.theme_name)
            self.canvas.draw()
            self._log(json.dumps(rmap.to_dict(), indent=2))
            self.app.set_status("GIWAXS (qr, qz) remapping complete.")
        except Exception as exc:
            messagebox.showerror("GIWAXS Error", str(exc))

    def apply_theme(self, theme_name: str) -> None:
        style_matplotlib_figure(self.fig, theme_name)
        self.canvas.draw_idle()
