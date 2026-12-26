# -*- coding: utf-8 -*-
"""Lightweight bilingual (English / Simplified Chinese) i18n engine for SynXS 2.1 GUI.

Supports live runtime switching across the entire Tkinter/ttk widget tree
(menus, notebook tabs, frames, labels, buttons, checkbuttons, treeviews,
window titles and status bars) without destroying state or loaded data.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from weakref import WeakKeyDictionary

SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "zh")

# Canonical English -> Simplified Chinese translation table covering all 8 GUI tabs,
# menus, dialogs, Mask Editor, and Provenance DB browser.
EN_TO_ZH: dict[str, str] = {
    # Window & Header
    "Physics-Auditable SAXS/WAXS Platform": "物理可审计 SAXS/WAXS 同步辐射分析平台",
    "Pauw (2017) · Dynamic Zinger Mask · Geometry Cov · Water Calib · Bayesian BG · Frame QC · BIFT · Warped MCR · Coupled SAXS-WAXS · MCP": (
        "Pauw (2017) 审计 · 动态噪点掩膜 · 几何协方差 · 水绝对标定 · 贝叶斯背景 · 帧质控 · BIFT · 形变 MCR · 跨尺度联立 · MCP"
    ),
    "Toggle Theme": "切换深浅主题",
    "中文 / EN": "EN / 中文",
    "Ready | Default negative clipping: OFF (unbiased quantitative SAXS mode)": (
        "就绪 | 默认负值截断：关闭（无偏定量 SAXS 物理保真模式）"
    ),
    # Top-level Menus
    "File": "文件",
    "Edit": "编辑",
    "Tools": "工具",
    "Save Project (.synxsproj)…": "保存项目 (.synxsproj)…",
    "Open Project (.synxsproj)…": "打开项目 (.synxsproj)…",
    "Save Recipe JSON…": "保存还原配方 JSON…",
    "Load Recipe JSON…": "加载还原配方 JSON…",
    "Generate HTML/LaTeX Report…": "生成 HTML/LaTeX 报告…",
    "Export Provenance Manifest JSON…": "导出溯源清单 JSON…",
    "Exit": "退出",
    "Snapshot Recipe State": "记录当前配方快照",
    "Undo Recipe Change": "撤销配方修改",
    "Redo Recipe Change": "重做配方修改",
    "Toggle Light/Dark Theme": "切换浅色/深色主题",
    "Switch Language (中文 / EN)": "切换界面语言 (中文 / EN)",
    "MCP Agent Server Info": "MCP 智能体服务信息",
    # 8 Notebook Tabs
    "1. Pauw Reduction & Batch": "1. 物理还原与批处理",
    "2. Bayesian BG & QC": "2. 贝叶斯背景与质控",
    "3. Multi-D Viz & Cake": "3. 多维可视化与饼图",
    "4. SAXS Modeling & BIFT": "4. SAXS 建模与 BIFT",
    "5. Warped MCR & Coupled": "5. 形变 MCR 与跨尺度联立",
    "6. Streaming, Stress & GIWAXS": "6. 流式监控、应力与 GIWAXS",
    "7. WAXS Pawley & Reports": "7. WAXS 精修与报告",
    "8. Provenance DB": "8. 溯源数据库",
    # Tab 1: Reduction
    "Inputs & Pauw (2017) Corrections": "输入文件与 Pauw (2017) 物理校正",
    "2D Image / HDF5:": "二维图像 / HDF5:",
    "PONI Geometry:": "PONI 几何标定:",
    "Static Mask:": "静态掩膜文件:",
    "Monitor Log:": "束流监测日志:",
    "HDF5 Frame Idx:": "HDF5 帧索引:",
    "Bins (npt):": "径向分箱数 (npt):",
    "Radial Unit:": "径向坐标单位:",
    "Polarization:": "偏振因子:",
    "Monitor I0:": "入射光强 I0:",
    "Transmission T:": "透过率 T:",
    "Exposure t (s):": "曝光时间 t (s):",
    "Thickness d:": "样品厚度 d:",
    "Abs Scale S_abs:": "绝对标定因子:",
    "Physics & Safety Flags": "物理保真与安全护栏",
    "Solid-angle correction": "立体角校正",
    "2D dynamic zinger masking": "二维动态噪点/宇宙射线掩膜",
    "Propagate PONI cov -> σ_q (Engine 2)": "传递 PONI 几何协方差 -> σ_q（引擎 2）",
    "Strict mask shape match (abort)": "严格掩膜维度一致性校验（不符即中止）",
    "Clip negatives (NOT recommended)": "截断负值强度（不推荐，会引入统计偏置）",
    "Audit Recipe": "审计配方",
    "Reduce Frame": "还原当前帧",
    "Mask Editor": "掩膜编辑器",
    "Guardrail: Not audited yet": "物理护栏: 尚未审计",
    "Batch Queue (Folder / Multi-Frame HDF5)": "批量队列（文件夹 / 多帧 HDF5）",
    "Run Folder…": "批量处理文件夹…",
    "Run HDF5 Stack": "批量处理 HDF5 堆栈",
    "Pause/Resume": "暂停/继续",
    "Cancel": "取消",
    "FAIR Exports": "FAIR 标准化导出",
    "Py Script": "Python 脚本",
    # Tab 2: Background & QC
    "Engine 1: Self-Calibrating Bayesian Background Subtraction": "引擎 1：自标定贝叶斯背景扣除",
    "Sample 1D:": "样品 1D 谱:",
    "Solvent 1D:": "溶剂/背景 1D:",
    "High-q:": "高 q 区间:",
    "Run Bayesian BG": "运行贝叶斯扣背",
    "Frame QC & Auditable Curation": "帧质量控制与可审计筛选",
    "Run Frame QC on Series": "对序列运行帧质控",
    "Auditable Replace Selected…": "可审计替换所选帧…",
    "Frame": "帧名称",
    "QC Tag": "质控标签",
    "Score": "评分",
    "Zinger Z": "噪点 Z 值",
    # Tab 3: Visualization
    "Load 1D Series…": "加载 1D 序列…",
    "View:": "视图模式:",
    "Offset:": "纵向偏移:",
    "Render": "渲染绘图",
    "Save Figure (300 dpi)…": "保存高清图 (300 dpi)…",
    # Tab 4: SAXS Modeling
    "SAXS 1D:": "SAXS 1D 曲线:",
    "Use Active": "使用当前结果",
    "Auto-Guinier": "自动 Guinier",
    "Porod": "Porod 分析",
    "BIFT P(r)": "贝叶斯 BIFT P(r)",
    "Model:": "结构模型:",
    "Fit Model": "拟合模型",
    # Tab 5: Warped MCR & Coupled
    "Engine 4: Strain/Swelling-Decoupled Phase Unmixing (Series from Tab 1/3)": (
        "引擎 4：应变/溶胀解耦相分离（使用标签 1/3 已加载序列）"
    ),
    "Kinetics:": "动力学约束:",
    "Max strain:": "最大应变:",
    "Suggest Rank (SVD)": "推荐组分数 (SVD)",
    "Run Warped MCR vs MCR-ALS": "运行形变 MCR 对比 MCR-ALS",
    "Engine 3: Coupled SAXS-WAXS & CIF Calibrant Overlay": "引擎 3：跨尺度 SAXS–WAXS 联立与 CIF 标样叠加",
    "Run Coupled": "运行跨尺度联立",
    "CIF Ref:": "CIF 参考结构:",
    "Check CIF Peaks": "校验 CIF 衍射峰",
    # Tab 6: Streaming, Stress & GIWAXS
    "Online Streaming Replay": "在线流式还原重放",
    "Detector Folder:": "探测器数据文件夹:",
    "Max frames:": "最大帧数:",
    "Workers:": "工作线程:",
    "Run Streaming Replay": "运行流式重放",
    "2D Stress Ellipse / GIWAXS": "二维应力椭圆与 GIWAXS 映射",
    "2D Image / H5:": "二维图像 / H5:",
    "PONI file:": "PONI 标定文件:",
    "Mask (opt):": "掩膜（可选）:",
    "Fit 2D Ring Stress Ellipse": "拟合二维衍射环应力椭圆",
    "Remap GIWAXS (qr, qz)": "GIWAXS (qr, qz) 倒易空间重映射",
    # Tab 7: WAXS Pawley & Reports
    "Anisotropic Pawley WAXS Refiner": "Stephens 各向异性 Pawley 全谱精修",
    "1D WAXS (.xy/.dat):": "一维 WAXS (.xy/.dat):",
    "Stephens Anisotropic Microstrain/Size": "启用 Stephens 各向异性微应变/晶粒尺寸模型",
    "Run Pawley Refinement": "运行 Pawley 精修",
    "Plugins & Automated Reports": "插件生态与自动化报告",
    "List Registered Plugins": "查看已注册插件",
    "Load External Plugin (.py)…": "加载外部插件 (.py)…",
    "Export HTML Report…": "导出 HTML5 报告…",
    "Export LaTeX Table (.tex)…": "导出 LaTeX 表格 (.tex)…",
    # Tab 8: Provenance DB
    "Refresh Catalog": "刷新溯源目录",
    "Runs: 0": "运行记录: 0",
    "Run ID": "运行 ID",
    "Created (UTC)": "创建时间 (UTC)",
    "Task": "任务类型",
    "Mask Status": "掩膜状态",
    "Guardrail": "护栏评分",
    # Mask Editor Dialog
    "Draw tool:": "绘制工具:",
    "Stretch:": "对比度拉伸:",
    "Undo": "撤销",
    "Clear Mask": "清空掩膜",
    "Save Mask…": "保存掩膜…",
    "Apply & Close": "应用并关闭",
    "Threshold mask (< min or > max):": "阈值掩膜 (< 最小 或 > 最大):",
    "to": "至",
    "Apply Threshold": "应用阈值",
}

# Weak-key caches storing canonical English strings for live round-trip translation
_ORIG_WIDGET_TEXT: WeakKeyDictionary[tk.Misc, str] = WeakKeyDictionary()
_ORIG_TAB_TEXTS: WeakKeyDictionary[ttk.Notebook, dict[str, str]] = WeakKeyDictionary()
_ORIG_MENU_LABELS: WeakKeyDictionary[tk.Menu, dict[int, str]] = WeakKeyDictionary()
_ORIG_TREE_HEADINGS: WeakKeyDictionary[ttk.Treeview, dict[str, str]] = WeakKeyDictionary()


def normalize_language(lang: str | None) -> str:
    """Normalize user language specifiers to 'en' or 'zh'."""
    if not lang:
        return "en"
    low = str(lang).strip().lower().replace("-", "_")
    if low.startswith("zh") or low in ("cn", "chinese"):
        return "zh"
    return "en"


def tr(en_text: str, lang: str = "en") -> str:
    """Translate a canonical English UI string into the target language."""
    norm = normalize_language(lang)
    if norm == "en" or not en_text:
        return en_text
    if en_text in EN_TO_ZH:
        return EN_TO_ZH[en_text]
    stripped = en_text.strip()
    if stripped in EN_TO_ZH:
        lead = en_text[: len(en_text) - len(en_text.lstrip())]
        trail = en_text[len(en_text.rstrip()) :]
        return f"{lead}{EN_TO_ZH[stripped]}{trail}"
    # Dynamic prefix patterns
    if en_text.startswith("Runs: ") and " | Artifacts: " in en_text:
        return (
            en_text.replace("Runs:", "运行记录:")
            .replace("Artifacts:", "产出文件:")
            .replace("Curations:", "审计修订:")
        )
    if en_text.startswith("Masked: "):
        return en_text.replace("Masked:", "已掩膜:")
    return en_text


def _translate_menu(menu: tk.Menu, lang: str) -> int:
    count = 0
    end_idx = menu.index("end")
    if end_idx is None:
        return 0
    cache = _ORIG_MENU_LABELS.setdefault(menu, {})
    for idx in range(end_idx + 1):
        mtype = menu.type(idx)
        if mtype in ("command", "cascade", "checkbutton", "radiobutton"):
            if idx not in cache:
                cache[idx] = str(menu.entrycget(idx, "label"))
            orig = cache[idx]
            new_lbl = tr(orig, lang)
            if new_lbl != str(menu.entrycget(idx, "label")):
                menu.entryconfigure(idx, label=new_lbl)
            count += 1
            if mtype == "cascade":
                sub_name = menu.entrycget(idx, "menu")
                if sub_name:
                    try:
                        sub_menu = menu.nametowidget(sub_name)
                        if isinstance(sub_menu, tk.Menu):
                            count += _translate_menu(sub_menu, lang)
                    except KeyError:
                        pass
    return count


def apply_language_to_widget_tree(root: tk.Misc, lang: str) -> int:
    """Recursively translate all Tk/ttk widgets, menus, notebook tabs, and treeviews."""
    norm = normalize_language(lang)
    count = 0

    def _walk(w: tk.Misc) -> None:
        nonlocal count
        # Menubar attached to a Tk/Toplevel window
        if isinstance(w, (tk.Tk, tk.Toplevel)):
            menu_name = str(w.cget("menu"))
            if menu_name:
                try:
                    mb = w.nametowidget(menu_name)
                    if isinstance(mb, tk.Menu):
                        count += _translate_menu(mb, norm)
                except KeyError:
                    pass

        # Notebook tabs
        if isinstance(w, ttk.Notebook):
            tab_cache = _ORIG_TAB_TEXTS.setdefault(w, {})
            for tab_id in w.tabs():
                if tab_id not in tab_cache:
                    tab_cache[tab_id] = str(w.tab(tab_id, "text"))
                orig = tab_cache[tab_id]
                w.tab(tab_id, text=tr(orig, norm))
                count += 1

        # Treeview column headings
        elif isinstance(w, ttk.Treeview):
            hd_cache = _ORIG_TREE_HEADINGS.setdefault(w, {})
            for col in w["columns"]:
                if col not in hd_cache:
                    hd_cache[col] = str(w.heading(col, "text"))
                orig = hd_cache[col]
                w.heading(col, text=tr(orig, norm))
                count += 1

        # Standard widgets with a "text" option (excluding Entry/Text/Combobox/Spinbox)
        elif not isinstance(w, (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox, ttk.Spinbox, tk.Menu)):
            try:
                opts = w.keys()
            except Exception:
                opts = ()
            if "text" in opts:
                # Skip widgets driven purely by a textvariable
                tv = ""
                if "textvariable" in opts:
                    try:
                        tv = str(w.cget("textvariable"))
                    except Exception:
                        tv = ""
                if not tv:
                    if w not in _ORIG_WIDGET_TEXT:
                        _ORIG_WIDGET_TEXT[w] = str(w.cget("text"))
                    orig = _ORIG_WIDGET_TEXT[w]
                    if orig:
                        w.configure(text=tr(orig, norm))
                        count += 1

        for child in w.winfo_children():
            _walk(child)

    _walk(root)
    return count
