# -*- coding: utf-8 -*-
"""
Interactive 2D Detector Mask Editor Dialog (`MaskEditorDialog`).

Provides a dedicated Toplevel window for inspecting 2D diffraction/scattering detector images
(with log/linear stretch) and constructing static pixel masks interactively:
  - Circle (beamstop / central shadow)
  - Rectangle (panel gap / bad module)
  - Threshold masking (dead/negative pixels & hot/saturated pixels)
  - Undo stack + clear + save as `.edf` or `.npy`
"""

from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable

import fabio
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle


class MaskEditorDialog:
    """Interactive 2D detector mask builder dialog."""

    def __init__(
        self,
        parent: tk.Misc,
        image: np.ndarray,
        initial_mask: np.ndarray | None = None,
        on_apply: Callable[[np.ndarray], None] | None = None,
        title: str = "SynXS 2.1 — Interactive 2D Mask Editor",
    ) -> None:
        self.image = np.asarray(image, dtype=np.float64)
        self.ny, self.nx = self.image.shape
        if initial_mask is not None and np.asarray(initial_mask).shape == self.image.shape:
            self.mask = np.asarray(initial_mask, dtype=bool).copy()
        else:
            self.mask = np.zeros_like(self.image, dtype=bool)
        self._undo_stack: list[np.ndarray] = []
        self._on_apply = on_apply

        self._drag_start: tuple[float, float] | None = None
        self._preview_patch = None

        self.win = tk.Toplevel(parent)
        self.win.title(title)
        self.win.geometry("940x680")
        self.win.transient(parent)

        self.v_tool = tk.StringVar(value="circle")
        self.v_scale = tk.StringVar(value="log")
        self.v_lo = tk.DoubleVar(value=-0.5)
        self.v_hi = tk.DoubleVar(value=1e6)

        self._build_ui()
        self._redraw()

    def _build_ui(self) -> None:
        bar = ttk.Frame(self.win, padding=6)
        bar.pack(fill="x")

        ttk.Label(bar, text="Draw tool:").pack(side="left")
        ttk.Combobox(bar, textvariable=self.v_tool, values=["circle", "rect", "unmask_rect"], state="readonly", width=12).pack(side="left", padx=4)
        ttk.Label(bar, text="Stretch:").pack(side="left", padx=(10, 2))
        cb_s = ttk.Combobox(bar, textvariable=self.v_scale, values=["log", "linear"], state="readonly", width=8)
        cb_s.pack(side="left", padx=2)
        cb_s.bind("<<ComboboxSelected>>", lambda _e: self._redraw())

        ttk.Button(bar, text="Undo", command=self.undo).pack(side="left", padx=(10, 2))
        ttk.Button(bar, text="Clear Mask", command=self.clear_mask).pack(side="left", padx=2)
        ttk.Button(bar, text="Save Mask…", command=self.save_mask).pack(side="left", padx=6)
        ttk.Button(bar, text="Apply & Close", command=self.apply_and_close).pack(side="right", padx=4)

        tbar = ttk.Frame(self.win, padding=(6, 0, 6, 4))
        tbar.pack(fill="x")
        ttk.Label(tbar, text="Threshold mask (< min or > max):").pack(side="left")
        ttk.Entry(tbar, textvariable=self.v_lo, width=8).pack(side="left", padx=3)
        ttk.Label(tbar, text="to").pack(side="left")
        ttk.Entry(tbar, textvariable=self.v_hi, width=10).pack(side="left", padx=3)
        ttk.Button(tbar, text="Apply Threshold", command=self.apply_threshold).pack(side="left", padx=6)
        self.lbl_stats = ttk.Label(tbar, text="")
        self.lbl_stats.pack(side="right", padx=6)

        self.fig = Figure(figsize=(8.6, 5.5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.win)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, self.win)
        toolbar.update()

        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)

    def _push_undo(self) -> None:
        self._undo_stack.append(self.mask.copy())
        if len(self._undo_stack) > 25:
            self._undo_stack.pop(0)

    def apply_threshold(self) -> None:
        self._push_undo()
        lo = float(self.v_lo.get())
        hi = float(self.v_hi.get())
        bad = (~np.isfinite(self.image)) | (self.image < lo) | (self.image > hi)
        self.mask |= bad
        self._redraw()

    def mask_circle(self, cx: float, cy: float, radius: float, unmask: bool = False) -> None:
        """Programmatically mask or unmask a circular region (also used in tests)."""
        self._push_undo()
        yy, xx = np.ogrid[:self.ny, :self.nx]
        sel = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
        if unmask:
            self.mask &= ~sel
        else:
            self.mask |= sel

    def mask_rect(self, x0: float, y0: float, x1: float, y1: float, unmask: bool = False) -> None:
        """Programmatically mask or unmask a rectangular region."""
        self._push_undo()
        xa, xb = int(max(0, np.floor(min(x0, x1)))), int(min(self.nx, np.ceil(max(x0, x1))))
        ya, yb = int(max(0, np.floor(min(y0, y1)))), int(min(self.ny, np.ceil(max(y0, y1))))
        if unmask:
            self.mask[ya:yb, xa:xb] = False
        else:
            self.mask[ya:yb, xa:xb] = True

    def undo(self) -> None:
        if self._undo_stack:
            self.mask = self._undo_stack.pop()
            self._redraw()

    def clear_mask(self) -> None:
        self._push_undo()
        self.mask[:] = False
        self._redraw()

    def save_mask(self) -> None:
        p = filedialog.asksaveasfilename(
            defaultextension=".edf",
            filetypes=[("ESRF Data Format", "*.edf"), ("NumPy array", "*.npy")],
        )
        if not p:
            return
        try:
            if p.lower().endswith(".npy"):
                np.save(p, self.mask.astype(np.uint8))
            else:
                fabio.edfimage.edfimage(data=self.mask.astype(np.uint8)).write(p)
            messagebox.showinfo("Saved", f"Mask saved to {os.path.basename(p)}")
        except Exception as exc:
            messagebox.showerror("Save error", str(exc))

    def apply_and_close(self) -> None:
        if self._on_apply is not None:
            self._on_apply(self.mask.copy())
        self.win.destroy()

    def _display_array(self) -> np.ndarray:
        if self.v_scale.get() == "log":
            return np.log10(np.maximum(self.image, 0.0) + 1.0)
        return self.image

    def _redraw(self) -> None:
        self.ax.clear()
        disp = self._display_array()
        vmin = float(np.nanpercentile(disp, 2))
        vmax = float(np.nanpercentile(disp, 99.5))
        self.ax.imshow(disp, origin="lower", cmap="viridis", vmin=vmin, vmax=max(vmax, vmin + 1e-6))
        if np.any(self.mask):
            overlay = np.zeros((self.ny, self.nx, 4), dtype=np.float32)
            overlay[self.mask] = [0.95, 0.15, 0.15, 0.45]
            self.ax.imshow(overlay, origin="lower")
        n_m = int(np.count_nonzero(self.mask))
        frac = 100.0 * n_m / max(self.mask.size, 1)
        self.lbl_stats.config(text=f"Masked: {n_m:,} px ({frac:.2f}%)")
        self.ax.set_title("Drag to draw mask (red = masked)")
        self.canvas.draw_idle()

    def _on_press(self, event) -> None:
        if event.inaxes is not self.ax or event.button != 1:
            return
        self._drag_start = (event.xdata, event.ydata)

    def _on_motion(self, event) -> None:
        if self._drag_start is None or event.inaxes is not self.ax:
            return
        x0, y0 = self._drag_start
        x1, y1 = event.xdata, event.ydata
        if self._preview_patch is not None:
            self._preview_patch.remove()
            self._preview_patch = None
        if self.v_tool.get() == "circle":
            r = float(np.hypot(x1 - x0, y1 - y0))
            self._preview_patch = Circle((x0, y0), r, fill=False, ec="red", lw=1.5, ls="--")
        else:
            col = "lime" if self.v_tool.get() == "unmask_rect" else "red"
            self._preview_patch = Rectangle((min(x0, x1), min(y0, y1)), abs(x1 - x0), abs(y1 - y0), fill=False, ec=col, lw=1.5, ls="--")
        self.ax.add_patch(self._preview_patch)
        self.canvas.draw_idle()

    def _on_release(self, event) -> None:
        if self._drag_start is None:
            return
        x0, y0 = self._drag_start
        self._drag_start = None
        if self._preview_patch is not None:
            self._preview_patch.remove()
            self._preview_patch = None
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            self._redraw()
            return
        x1, y1 = event.xdata, event.ydata
        tool = self.v_tool.get()
        if tool == "circle":
            self.mask_circle(x0, y0, float(np.hypot(x1 - x0, y1 - y0)))
        elif tool == "rect":
            self.mask_rect(x0, y0, x1, y1, unmask=False)
        else:
            self.mask_rect(x0, y0, x1, y1, unmask=True)
        self._redraw()
