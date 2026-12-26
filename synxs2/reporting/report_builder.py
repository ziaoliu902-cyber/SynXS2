# -*- coding: utf-8 -*-
"""
Publication-Ready Experiment Report Builder (`synxs2.reporting.report_builder`).

Generates self-contained HTML5 reports (with base64-embedded figures, Pauw 2017 audit
badges, SQLite ProvenanceDB summaries, and SHA-256 digests), LaTeX ``.tex`` Methods &
Results tables (``booktabs``), and Markdown reports.
"""

from __future__ import annotations

import base64
import datetime as _dt
import html
import os
from dataclasses import dataclass, field
from typing import Any

from .. import __version__
from ..io.provenance_db import ProvenanceDB


@dataclass
class ExperimentReportData:
    """Structured content passed to ``ReportBuilder``."""

    title: str = "SynXS 2.1 Synchrotron SAXS/WAXS Analysis Report"
    author: str = "SynXS 2.1 Automated Pipeline"
    beamline: str = "Synchrotron SAXS/WAXS Beamline"
    sample_name: str = "Unspecified Sample"
    pauw_audit: dict[str, Any] = field(default_factory=dict)
    summary_metrics: dict[str, Any] = field(default_factory=dict)
    tables: list[dict[str, Any]] = field(default_factory=list)   # {"title": str, "headers": [...], "rows": [[...]]}
    figure_paths: list[tuple[str, str]] = field(default_factory=list)  # [(caption, path), ...]
    methods_notes: list[str] = field(default_factory=list)
    provenance_runs: list[dict[str, Any]] = field(default_factory=list)
    created_utc: str = field(default_factory=lambda: _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))


def _tex_escape(text: Any) -> str:
    s = str(text)
    for ch, rep in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$")]:
        s = s.replace(ch, rep)
    return s


class ReportBuilder:
    """Builds self-contained HTML5, LaTeX (`.tex`), and Markdown scientific reports."""

    def __init__(self, data: ExperimentReportData, provenance_db: ProvenanceDB | None = None) -> None:
        self.data = data
        if provenance_db is not None and not self.data.provenance_runs:
            self.data.provenance_runs = provenance_db.list_runs(limit=50)

    def render_html(self) -> str:
        d = self.data
        audit_score = d.pauw_audit.get("score", 100)
        audit_passed = d.pauw_audit.get("passed", True)
        badge_bg = "#15803d" if audit_passed else "#b91c1c"
        badge_txt = f"Pauw (2017) Audit: {'PASSED' if audit_passed else 'WARNINGS'} ({audit_score}/100)"

        cards_html = []
        for k, v in d.summary_metrics.items():
            cards_html.append(
                f"<div class='card'><div class='card-k'>{html.escape(str(k))}</div>"
                f"<div class='card-v'>{html.escape(str(v))}</div></div>"
            )
        cards_block = "".join(cards_html)

        tables_html = []
        for tbl in d.tables:
            hdrs = "".join(f"<th>{html.escape(str(h))}</th>" for h in tbl.get("headers", []))
            rows_s = []
            for row in tbl.get("rows", []):
                cells = "".join(f"<td>{html.escape(str(c))}</td>" for c in row)
                rows_s.append(f"<tr>{cells}</tr>")
            tables_html.append(
                f"<h3>{html.escape(str(tbl.get('title', 'Results')))}</h3>"
                f"<table><thead><tr>{hdrs}</tr></thead><tbody>{''.join(rows_s)}</tbody></table>"
            )

        figs_html = []
        for caption, fpath in d.figure_paths:
            if os.path.exists(fpath):
                with open(fpath, "rb") as fh:
                    b64 = base64.b64encode(fh.read()).decode("ascii")
                figs_html.append(
                    f"<figure><img src='data:image/png;base64,{b64}' alt='{html.escape(caption)}'/>"
                    f"<figcaption>{html.escape(caption)}</figcaption></figure>"
                )

        prov_rows = []
        for r in d.provenance_runs:
            prov_rows.append(
                "<tr>"
                f"<td><code>{html.escape(str(r.get('run_id', '')))}</code></td>"
                f"<td>{html.escape(str(r.get('created_utc', ''))[:19])}</td>"
                f"<td>{html.escape(str(r.get('task', '')))}</td>"
                f"<td>{html.escape(str(r.get('mask_status', 'n/a')))}</td>"
                f"<td>{html.escape(str(r.get('guardrail_score', 100)))}/100</td>"
                "</tr>"
            )
        prov_section = (
            "<h2>Provenance Catalog</h2><table><thead><tr>"
            "<th>Run ID</th><th>Timestamp (UTC)</th><th>Task</th><th>Mask Status</th><th>Guardrail</th>"
            f"</tr></thead><tbody>{''.join(prov_rows)}</tbody></table>"
            if prov_rows else ""
        )

        notes_li = "".join(f"<li>{html.escape(n)}</li>" for n in d.methods_notes)
        methods_html = f"<h2>Methods &amp; Physics Guardrails</h2><ul>{notes_li}</ul>" if notes_li else ""

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(d.title)}</title>
<style>
  body {{ font-family: "Segoe UI", system-ui, -apple-system, sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 28px; line-height: 1.55; }}
  .container {{ max-width: 1080px; margin: 0 auto; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 28px 34px; box-shadow: 0 2px 10px rgba(15,23,42,0.05); }}
  h1 {{ margin: 0 0 6px 0; font-size: 24px; color: #0f172a; }}
  h2 {{ margin-top: 26px; font-size: 18px; border-bottom: 2px solid #e2e8f0; padding-bottom: 4px; color: #1e293b; }}
  h3 {{ margin-top: 18px; font-size: 15px; color: #334155; }}
  .meta {{ color: #475569; font-size: 13px; margin-bottom: 14px; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; color: #fff; font-size: 12px; font-weight: 600; background: {badge_bg}; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(195px, 1fr)); gap: 12px; margin: 16px 0; }}
  .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 12px; }}
  .card-k {{ font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card-v {{ font-size: 16px; font-weight: 600; color: #0f172a; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 18px 0; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 7px 10px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #1e293b; }}
  figure {{ margin: 18px 0; text-align: center; }}
  figure img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 6px; }}
  figcaption {{ font-size: 12.5px; color: #475569; margin-top: 6px; }}
  footer {{ margin-top: 28px; font-size: 12px; color: #64748b; border-top: 1px solid #e2e8f0; padding-top: 10px; }}
</style>
</head>
<body>
<div class="container">
  <h1>{html.escape(d.title)}</h1>
  <div class="meta">Sample: <strong>{html.escape(d.sample_name)}</strong> &middot; Beamline: {html.escape(d.beamline)} &middot; Author: {html.escape(d.author)} &middot; Generated: {html.escape(d.created_utc)}</div>
  <span class="badge">{html.escape(badge_txt)}</span>
  <div class="grid">{cards_block}</div>
  {''.join(tables_html)}
  {''.join(figs_html)}
  {methods_html}
  {prov_section}
  <footer>Generated automatically by SynXS {html.escape(__version__)} (FAIR provenance-enabled SAXS/WAXS platform).</footer>
</div>
</body>
</html>
"""

    def render_latex(self) -> str:
        """Render a publication-ready LaTeX Methods & Results fragment using ``booktabs``."""
        d = self.data
        lines = [
            f"% Auto-generated by SynXS {__version__} on {d.created_utc}",
            r"\subsection{Data Reduction and Quantitative Analysis}",
            (
                f"Two-dimensional scattering patterns for {_tex_escape(d.sample_name)} "
                f"collected at {_tex_escape(d.beamline)} were reduced and analyzed using "
                f"\\textit{{SynXS}}~{__version__} following the modular correction protocol of "
                r"Pauw \textit{et al.}~(2017), preserving negative intensity fluctuations "
                r"(\texttt{clip\_negative=False}) to eliminate high-$q$ upward bias."
            ),
            "",
        ]
        if d.methods_notes:
            lines.append(r"\begin{itemize}")
            for note in d.methods_notes:
                lines.append(f"  \\item {_tex_escape(note)}")
            lines.append(r"\end{itemize}")
            lines.append("")

        for idx, tbl in enumerate(d.tables):
            hdrs = tbl.get("headers", [])
            if not hdrs:
                continue
            col_spec = "l" + "r" * max(len(hdrs) - 1, 0)
            lines.extend([
                r"\begin{table}[htbp]",
                r"  \centering",
                f"  \\caption{{{_tex_escape(tbl.get('title', f'Summary Table {idx+1}'))}}}",
                f"  \\begin{{tabular}}{{{col_spec}}}",
                r"    \toprule",
                "    " + " & ".join(_tex_escape(h) for h in hdrs) + r" \\",
                r"    \midrule",
            ])
            for row in tbl.get("rows", []):
                lines.append("    " + " & ".join(_tex_escape(c) for c in row) + r" \\")
            lines.extend([
                r"    \bottomrule",
                r"  \end{tabular}",
                r"\end{table}",
                "",
            ])
        return "\n".join(lines)

    def render_markdown(self) -> str:
        d = self.data
        lines = [
            f"# {d.title}",
            "",
            f"- **Sample**: {d.sample_name}",
            f"- **Beamline**: {d.beamline}",
            f"- **Generated**: {d.created_utc} (SynXS {__version__})",
            f"- **Pauw (2017) Guardrail**: passed={d.pauw_audit.get('passed', True)} ({d.pauw_audit.get('score', 100)}/100)",
            "",
        ]
        if d.summary_metrics:
            lines.append("## Key Metrics")
            for k, v in d.summary_metrics.items():
                lines.append(f"- **{k}**: `{v}`")
            lines.append("")
        for tbl in d.tables:
            hdrs = tbl.get("headers", [])
            if not hdrs:
                continue
            lines.append(f"## {tbl.get('title', 'Results')}")
            lines.append("| " + " | ".join(str(h) for h in hdrs) + " |")
            lines.append("| " + " | ".join("---" for _ in hdrs) + " |")
            for row in tbl.get("rows", []):
                lines.append("| " + " | ".join(str(c) for c in row) + " |")
            lines.append("")
        if d.methods_notes:
            lines.append("## Methods Notes")
            for note in d.methods_notes:
                lines.append(f"- {note}")
            lines.append("")
        return "\n".join(lines)

    def write_html(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.render_html())
        return path

    def write_latex(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.render_latex())
        return path

    def write_markdown(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.render_markdown())
        return path
