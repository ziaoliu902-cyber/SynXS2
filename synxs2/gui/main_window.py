# -*- coding: utf-8 -*-
"""SynXS 2.1 Modular Main Window (8 tabs, .synxsproj Store, Undo/Redo, Provenance DB, Theme Switcher, MCP Info)."""

from __future__ import annotations

import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")

from .. import __version__
from ..io import CommandHistory, ProvenanceDB, SynXSProject
from ..reduction import ReductionResult
from ..reporting import ExperimentReportData, ReportBuilder
from .tab_background_qc import BackgroundQCTab
from .tab_reduction import ReductionTab
from .tab_saxs_modeling import SAXSModelingTab
from .tab_streaming_2d import Streaming2DTab
from .tab_unmixing_coupled import UnmixingCoupledTab
from .i18n import apply_language_to_widget_tree, normalize_language, tr
from .tab_visualization import VisualizationTab
from .tab_waxs_report import WAXSReportTab
from .theme import apply_tk_theme


class SynXS2App:
    """Full modular desktop GUI wiring all SynXS 2.1 engines."""

    def __init__(self, root: tk.Tk, provenance_db_path: str = ":memory:", lang: str = "en") -> None:
        self.root = root
        self.lang = normalize_language(lang)
        self.root.title(f"SynXS {__version__} — Physics-Auditable SAXS/WAXS Platform")
        self.root.geometry("1260x800")

        self.theme_name = "light"
        self.palette = apply_tk_theme(self.root, self.theme_name)
        self.provenance_db = ProvenanceDB(provenance_db_path)
        self.history = CommandHistory(maxlen=50)

        self.last_result: ReductionResult | None = None
        self.series_results: list[ReductionResult] = []

        self._build_menu()

        header = ttk.Frame(self.root, padding=(12, 8))
        header.pack(fill="x")
        ttk.Label(header, text=f"SynXS {__version__}", style="Title.TLabel").pack(side="left")
        ttk.Label(
            header,
            text="   Pauw (2017) · Dynamic Zinger Mask · Geometry Cov · Water Calib · Bayesian BG · Frame QC · BIFT · Warped MCR · Coupled SAXS-WAXS · MCP",
            style="Muted.TLabel",
        ).pack(side="left")
        ttk.Button(header, text="Toggle Theme", command=self.toggle_theme).pack(side="right", padx=4)
        self.btn_lang = ttk.Button(header, text="中文 / EN", command=self.toggle_language)
        self.btn_lang.pack(side="right", padx=4)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        self.tab_reduction = ReductionTab(self.notebook, self)
        self.tab_background_qc = BackgroundQCTab(self.notebook, self)
        self.tab_visualization = VisualizationTab(self.notebook, self)
        self.tab_saxs_modeling = SAXSModelingTab(self.notebook, self)
        self.tab_unmixing_coupled = UnmixingCoupledTab(self.notebook, self)
        self.tab_streaming_2d = Streaming2DTab(self.notebook, self)
        self.tab_waxs_report = WAXSReportTab(self.notebook, self)
        self.tab_provenance = self._build_provenance_tab()

        self.notebook.add(self.tab_reduction, text="1. Pauw Reduction & Batch")
        self.notebook.add(self.tab_background_qc, text="2. Bayesian BG & QC")
        self.notebook.add(self.tab_visualization, text="3. Multi-D Viz & Cake")
        self.notebook.add(self.tab_saxs_modeling, text="4. SAXS Modeling & BIFT")
        self.notebook.add(self.tab_unmixing_coupled, text="5. Warped MCR & Coupled")
        self.notebook.add(self.tab_streaming_2d, text="6. Streaming, Stress & GIWAXS")
        self.notebook.add(self.tab_waxs_report, text="7. WAXS Pawley & Reports")
        self.notebook.add(self.tab_provenance, text="8. Provenance DB")
        self.history.push("init", self.tab_reduction.current_recipe())

        self.status_var = tk.StringVar(
            value="Ready | Default negative clipping: OFF (unbiased quantitative SAXS mode)"
        )
        ttk.Label(self.root, textvariable=self.status_var, relief="sunken", anchor="w", padding=(8, 3)).pack(fill="x")
        if self.lang != "en":
            self.set_language(self.lang)

    def _build_menu(self) -> None:
        mb = tk.Menu(self.root)
        fm = tk.Menu(mb, tearoff=0)
        fm.add_command(label="Save Project (.synxsproj)…", command=self._save_project)
        fm.add_command(label="Open Project (.synxsproj)…", command=self._open_project)
        fm.add_separator()
        fm.add_command(label="Save Recipe JSON…", command=self._save_recipe)
        fm.add_command(label="Load Recipe JSON…", command=self._load_recipe)
        fm.add_separator()
        fm.add_command(label="Generate HTML/LaTeX Report…", command=self._generate_report)
        fm.add_command(label="Export Provenance Manifest JSON…", command=self._export_manifest)
        fm.add_separator()
        fm.add_command(label="Exit", command=self.root.quit)
        mb.add_cascade(label="File", menu=fm)

        em = tk.Menu(mb, tearoff=0)
        em.add_command(label="Snapshot Recipe State", command=lambda: self.history.push("snapshot", self.tab_reduction.current_recipe()))
        em.add_command(label="Undo Recipe Change", command=self._undo_recipe)
        em.add_command(label="Redo Recipe Change", command=self._redo_recipe)
        mb.add_cascade(label="Edit", menu=em)

        tm = tk.Menu(mb, tearoff=0)
        tm.add_command(label="Toggle Light/Dark Theme", command=self.toggle_theme)
        tm.add_command(label="Switch Language (中文 / EN)", command=self.toggle_language)
        tm.add_command(label="MCP Agent Server Info", command=self._show_mcp_info)
        mb.add_cascade(label="Tools", menu=tm)

        self.root.config(menu=mb)

    def _build_provenance_tab(self) -> ttk.Frame:
        frame = ttk.Frame(self.notebook, padding=8)
        bar = ttk.Frame(frame)
        bar.pack(fill="x", pady=(0, 6))
        ttk.Button(bar, text="Refresh Catalog", command=self.refresh_provenance).pack(side="left", padx=2)
        ttk.Button(bar, text="Export Manifest JSON…", command=self._export_manifest).pack(side="left", padx=4)
        self.lbl_prov_stats = ttk.Label(bar, text="Runs: 0", style="Muted.TLabel")
        self.lbl_prov_stats.pack(side="right", padx=6)

        cols = ("run_id", "created", "task", "mask_status", "score")
        self.prov_tree = ttk.Treeview(frame, columns=cols, show="headings")
        for c, w, lbl in [
            ("run_id", 240, "Run ID"),
            ("created", 190, "Created (UTC)"),
            ("task", 150, "Task"),
            ("mask_status", 170, "Mask Status"),
            ("score", 90, "Guardrail"),
        ]:
            self.prov_tree.heading(c, text=lbl)
            self.prov_tree.column(c, width=w, anchor="w" if c != "score" else "center")
        self.prov_tree.pack(fill="both", expand=True)
        return frame

    def refresh_provenance(self) -> None:
        for iid in self.prov_tree.get_children():
            self.prov_tree.delete(iid)
        runs = self.provenance_db.list_runs(limit=100)
        for r in runs:
            self.prov_tree.insert(
                "", "end",
                values=(r["run_id"], r["created_utc"][:19], r["task"], r["mask_status"] or "n/a", f"{r['guardrail_score']}/100"),
            )
        st = self.provenance_db.stats()
        self.lbl_prov_stats.config(
            text=f"Runs: {st['total_runs']} | Artifacts: {st['total_artifacts']} | Curations: {st['total_curation_events']}"
        )

    def _save_recipe(self) -> None:
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON recipe", "*.json")])
        if not p:
            return
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(self.tab_reduction.current_recipe(), fh, indent=2)
        self.set_status(f"Saved recipe -> {os.path.basename(p)}")

    def _apply_recipe_dict(self, rec: dict) -> None:
        t = self.tab_reduction
        for key, var in [
            ("image_path", t.v_img), ("poni_path", t.v_poni), ("mask_path", t.v_mask),
            ("frame_index", t.v_frame), ("npt", t.v_npt), ("unit", t.v_unit),
            ("polarization_factor", t.v_pol), ("correct_solid_angle", t.v_sa),
            ("monitor_counts", t.v_mon), ("transmission", t.v_trans),
            ("exposure_time", t.v_exp), ("thickness", t.v_thick),
            ("clip_negative", t.v_clip), ("strict_mask", t.v_strict_mask),
        ]:
            if key in rec and rec[key] is not None:
                var.set(rec[key])

    def _save_project(self) -> None:
        p = filedialog.asksaveasfilename(defaultextension=".synxsproj", filetypes=[("SynXS Project", "*.synxsproj")])
        if not p:
            return
        curves = {}
        if self.last_result is not None:
            curves["last_reduced"] = {"q": self.last_result.q, "I": self.last_result.intensity, "sigma": self.last_result.sigma_i}
        proj = SynXSProject(name=os.path.basename(p), recipe=self.tab_reduction.current_recipe(), curves=curves)
        proj.save(p)
        self.set_status(f"Saved project -> {os.path.basename(p)}")

    def _open_project(self) -> None:
        p = filedialog.askopenfilename(filetypes=[("SynXS Project", "*.synxsproj")])
        if not p:
            return
        proj = SynXSProject.load(p)
        self._apply_recipe_dict(proj.recipe)
        self.history.push(f"open:{proj.name}", proj.recipe)
        self.set_status(f"Opened project <- {proj.name} ({len(proj.curves)} curves)")

    def _undo_recipe(self) -> None:
        res = self.history.undo()
        if res is not None:
            lbl, st = res
            self._apply_recipe_dict(st)
            self.set_status(f"Undo -> {lbl}")

    def _redo_recipe(self) -> None:
        res = self.history.redo()
        if res is not None:
            lbl, st = res
            self._apply_recipe_dict(st)
            self.set_status(f"Redo -> {lbl}")

    def _generate_report(self) -> None:
        p = filedialog.asksaveasfilename(defaultextension=".html", filetypes=[("HTML Report", "*.html")])
        if not p:
            return
        data = ExperimentReportData(title="SynXS 2.1 Session Report", summary_metrics=self.provenance_db.stats())
        rb = ReportBuilder(data, provenance_db=self.provenance_db)
        rb.write_html(p)
        self.set_status(f"Generated report -> {os.path.basename(p)}")

    def _load_recipe(self) -> None:
        p = filedialog.askopenfilename(filetypes=[("JSON recipe", "*.json")])
        if not p:
            return
        with open(p, "r", encoding="utf-8") as fh:
            rec = json.load(fh)
        self._apply_recipe_dict(rec)
        self.history.push(f"load:{os.path.basename(p)}", rec)
        self.set_status(f"Loaded recipe <- {os.path.basename(p)}")

    def _export_manifest(self) -> None:
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON manifest", "*.json")])
        if p:
            self.provenance_db.export_manifest_json(p)
            self.set_status(f"Exported provenance manifest -> {os.path.basename(p)}")

    def _show_mcp_info(self) -> None:
        if self.lang == "zh":
            messagebox.showinfo(
                f"SynXS {__version__} MCP 服务",
                "可通过以下命令启动面向 AI Agent 的 Model Context Protocol (JSON-RPC 2.0 stdio) 服务：\n\n"
                "    python -m synxs2.cli mcp-serve\n\n"
                "在 Pauw (2017) 物理护栏引擎保护下暴露 21 个物理审计工具。",
            )
        else:
            messagebox.showinfo(
                f"SynXS {__version__} MCP Server",
                "Start the AI-ready Model Context Protocol (JSON-RPC 2.0 stdio) server via:\n\n"
                "    python -m synxs2.cli mcp-serve\n\n"
                "Exposes 21 physics-audited tools behind the Pauw (2017) guardrail engine.",
            )

    def set_language(self, lang: str) -> int:
        self.lang = normalize_language(lang)
        if self.lang == "zh":
            self.root.title(f"SynXS {__version__} — 物理可审计 SAXS/WAXS 平台")
        else:
            self.root.title(f"SynXS {__version__} — Physics-Auditable SAXS/WAXS Platform")
        count = apply_language_to_widget_tree(self.root, self.lang)
        self.btn_lang.config(text="English" if self.lang == "zh" else "中文 / EN")
        cur_status = self.status_var.get()
        if cur_status:
            self.status_var.set(tr(cur_status, self.lang))
        return count

    def toggle_language(self) -> int:
        return self.set_language("zh" if self.lang == "en" else "en")

    def toggle_theme(self) -> None:
        self.theme_name = "dark" if self.theme_name == "light" else "light"
        self.palette = apply_tk_theme(self.root, self.theme_name)
        for tab in (
            self.tab_reduction,
            self.tab_background_qc,
            self.tab_visualization,
            self.tab_saxs_modeling,
            self.tab_unmixing_coupled,
            self.tab_streaming_2d,
            self.tab_waxs_report,
        ):
            tab.apply_theme(self.theme_name)

    def set_status(self, message: str) -> None:
        self.status_var.set(tr(message, self.lang))


def launch_gui(provenance_db_path: str = "synxs2_provenance.db", lang: str = "en") -> None:
    root = tk.Tk()
    SynXS2App(root, provenance_db_path=provenance_db_path, lang=lang)
    root.mainloop()
