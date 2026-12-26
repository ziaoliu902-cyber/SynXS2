# -*- coding: utf-8 -*-
"""
Scientific light/dark theme helpers, colorblind-safe Okabe-Ito palette, and Matplotlib styling.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any

import matplotlib as mpl


# Okabe-Ito colorblind-safe palette
OKABE_ITO = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]

QC_TAG_COLORS = {
    "Normal": "#15803d",
    "Zinger_Spike": "#d97706",
    "Beam_Drop": "#dc2626",
    "Bubble_Empty": "#7c3aed",
    "Radiation_Drift": "#0284c7",
}

LIGHT_THEME = {
    "name": "light",
    "bg": "#f5f7fa",
    "surface": "#ffffff",
    "fg": "#1e293b",
    "muted": "#64748b",
    "accent": "#0072B2",
    "border": "#cbd5e1",
    "fig_bg": "#ffffff",
    "ax_bg": "#ffffff",
}

DARK_THEME = {
    "name": "dark",
    "bg": "#0f172a",
    "surface": "#1e293b",
    "fg": "#e2e8f0",
    "muted": "#94a3b8",
    "accent": "#38bdf8",
    "border": "#334155",
    "fig_bg": "#1e293b",
    "ax_bg": "#0f172a",
}


def apply_tk_theme(root: tk.Misc, theme_name: str = "light") -> dict[str, str]:
    """Apply clean scientific ttk styling to `root` and return active color palette."""
    pal = DARK_THEME if theme_name == "dark" else LIGHT_THEME
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    root.configure(bg=pal["bg"]) if isinstance(root, (tk.Tk, tk.Toplevel)) else None
    style.configure(".", background=pal["bg"], foreground=pal["fg"], font=("Segoe UI", 9))
    style.configure("TFrame", background=pal["bg"])
    style.configure("TLabelframe", background=pal["bg"], foreground=pal["fg"], bordercolor=pal["border"])
    style.configure("TLabelframe.Label", background=pal["bg"], foreground=pal["accent"], font=("Segoe UI", 9, "bold"))
    style.configure("TLabel", background=pal["bg"], foreground=pal["fg"])
    style.configure("Muted.TLabel", background=pal["bg"], foreground=pal["muted"], font=("Segoe UI", 8))
    style.configure("Title.TLabel", background=pal["bg"], foreground=pal["fg"], font=("Segoe UI", 13, "bold"))
    style.configure("TButton", background=pal["surface"], foreground=pal["fg"], padding=(6, 3))
    style.configure("Accent.TButton", background=pal["accent"], foreground="#ffffff", padding=(8, 4))
    style.map("Accent.TButton", background=[("active", "#0284c7")])
    style.configure("TNotebook", background=pal["bg"], borderwidth=0)
    style.configure("TNotebook.Tab", background=pal["surface"], foreground=pal["fg"], padding=(10, 5))
    style.map("TNotebook.Tab", background=[("selected", pal["accent"])], foreground=[("selected", "#ffffff")])
    style.configure("Treeview", background=pal["surface"], foreground=pal["fg"], fieldbackground=pal["surface"])
    style.configure("Treeview.Heading", background=pal["border"], foreground=pal["fg"], font=("Segoe UI", 9, "bold"))
    return pal


def style_matplotlib_axis(ax: Any, fig: Any = None, theme_name: str = "light") -> None:
    """Apply clean publication-grade Matplotlib styling consistent with active theme."""
    pal = DARK_THEME if theme_name == "dark" else LIGHT_THEME
    if fig is not None:
        fig.patch.set_facecolor(pal["fig_bg"])
    ax.set_facecolor(pal["ax_bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(pal["muted"])
    ax.tick_params(colors=pal["fg"], labelsize=8.5)
    ax.xaxis.label.set_color(pal["fg"])
    ax.yaxis.label.set_color(pal["fg"])
    ax.title.set_color(pal["fg"])
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.35, color=pal["muted"])
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=OKABE_ITO)


def style_matplotlib_figure(fig: Any, theme_name: str = "light") -> None:
    """Style every axis inside a Matplotlib Figure consistently with the active theme."""
    pal = DARK_THEME if theme_name == "dark" else LIGHT_THEME
    fig.patch.set_facecolor(pal["fig_bg"])
    for ax in fig.axes:
        style_matplotlib_axis(ax, fig=fig, theme_name=theme_name)
