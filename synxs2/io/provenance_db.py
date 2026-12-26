# -*- coding: utf-8 -*-
"""
SQLite Provenance & FAIR Lineage Catalog (`ProvenanceDB`).

Tracks every reduction run, input file SHA-256 checksum, geometry/mask state, Pauw (2017)
corrections, physics guardrail audit score, auditable frame-curation event, and exported
artifact — enabling instant search, lineage replay, and journal-ready deposition bundles.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any

from .. import __version__


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_utc TEXT NOT NULL,
    software_version TEXT NOT NULL,
    task TEXT NOT NULL,
    source_path TEXT,
    source_sha256 TEXT,
    poni_path TEXT,
    mask_status TEXT,
    clip_negative INTEGER,
    guardrail_passed INTEGER,
    guardrail_score INTEGER,
    params_json TEXT NOT NULL,
    summary_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    artifact_type TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT,
    created_utc TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS curation_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    frame_index INTEGER,
    action TEXT NOT NULL,
    original_source TEXT,
    replacement_source TEXT,
    out_of_range_policy TEXT,
    reason TEXT,
    details_json TEXT,
    created_utc TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS audit_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    level TEXT NOT NULL,
    message TEXT NOT NULL,
    created_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_task ON runs(task);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_utc);
CREATE INDEX IF NOT EXISTS idx_artifacts_run ON artifacts(run_id);
CREATE INDEX IF NOT EXISTS idx_curation_run ON curation_events(run_id);
"""


def compute_file_sha256(path: str | None, chunk_size: int = 1 << 20) -> str | None:
    """Compute SHA-256 hex digest of a local file, or None if missing."""
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class ProvenanceDB:
    """Lightweight SQLite lineage catalog for reproducible SynXS 2.1 processing."""

    def __init__(self, db_path: str = "synxs2_provenance.db") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(db_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            finally:
                self._conn = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "ProvenanceDB":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def record_run(
        self,
        task: str,
        params: dict[str, Any],
        summary: dict[str, Any] | None = None,
        source_path: str | None = None,
        poni_path: str | None = None,
        mask_status: str | None = None,
        clip_negative: bool = False,
        guardrail_report: dict[str, Any] | None = None,
        run_id: str | None = None,
        hash_source: bool = True,
    ) -> str:
        """Insert a new processing run and return its unique `run_id`."""
        rid = run_id or str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        src_sha = compute_file_sha256(source_path) if hash_source else None
        g_passed = int(bool(guardrail_report["passed"])) if guardrail_report else 1
        g_score = int(guardrail_report["score"]) if guardrail_report else 100

        self._conn.execute(
            """
            INSERT INTO runs (
                run_id, created_utc, software_version, task, source_path, source_sha256,
                poni_path, mask_status, clip_negative, guardrail_passed, guardrail_score,
                params_json, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rid,
                now,
                __version__,
                str(task),
                source_path,
                src_sha,
                poni_path,
                mask_status,
                int(bool(clip_negative)),
                g_passed,
                g_score,
                json.dumps(params, ensure_ascii=False, default=str),
                json.dumps(summary or {}, ensure_ascii=False, default=str),
            ),
        )
        if guardrail_report:
            for w in guardrail_report.get("warnings", []):
                self.log_event(rid, "WARNING", w, commit=False)
            for e in guardrail_report.get("errors", []):
                self.log_event(rid, "ERROR", e, commit=False)
        self._conn.commit()
        return rid

    def record_artifact(
        self,
        run_id: str,
        artifact_type: str,
        path: str,
        hash_file: bool = True,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        sha = compute_file_sha256(path) if hash_file else None
        cur = self._conn.execute(
            """
            INSERT INTO artifacts (run_id, artifact_type, path, sha256, created_utc)
            VALUES (?, ?, ?, ?, ?)
            """,
            (run_id, str(artifact_type), str(path), sha, now),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def record_curation(
        self,
        run_id: str,
        action: str,
        frame_index: int | None = None,
        original_source: str = "",
        replacement_source: str = "",
        out_of_range_policy: str = "nan",
        reason: str = "",
        details: dict[str, Any] | None = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        cur = self._conn.execute(
            """
            INSERT INTO curation_events (
                run_id, frame_index, action, original_source, replacement_source,
                out_of_range_policy, reason, details_json, created_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                frame_index,
                str(action),
                str(original_source),
                str(replacement_source),
                str(out_of_range_policy),
                str(reason),
                json.dumps(details or {}, ensure_ascii=False, default=str),
                now,
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def log_event(self, run_id: str | None, level: str, message: str, commit: bool = True) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT INTO audit_logs (run_id, level, message, created_utc) VALUES (?, ?, ?, ?)",
            (run_id, str(level), str(message), now),
        )
        if commit:
            self._conn.commit()

    def list_runs(self, task: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if task:
            rows = self._conn.execute(
                "SELECT * FROM runs WHERE task = ? ORDER BY created_utc DESC LIMIT ?",
                (task, int(limit)),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY created_utc DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_run(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        out = self._row_to_run(row)
        out["artifacts"] = [
            dict(a)
            for a in self._conn.execute(
                "SELECT * FROM artifacts WHERE run_id = ? ORDER BY artifact_id ASC",
                (run_id,),
            ).fetchall()
        ]
        out["curation_events"] = [
            self._row_to_curation(c)
            for c in self._conn.execute(
                "SELECT * FROM curation_events WHERE run_id = ? ORDER BY event_id ASC",
                (run_id,),
            ).fetchall()
        ]
        out["audit_logs"] = [
            dict(l)
            for l in self._conn.execute(
                "SELECT * FROM audit_logs WHERE run_id = ? ORDER BY log_id ASC",
                (run_id,),
            ).fetchall()
        ]
        return out

    def stats(self) -> dict[str, Any]:
        n_runs = self._conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        n_art = self._conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0]
        n_cur = self._conn.execute("SELECT COUNT(*) FROM curation_events").fetchone()[0]
        by_task = {
            r[0]: r[1]
            for r in self._conn.execute("SELECT task, COUNT(*) FROM runs GROUP BY task").fetchall()
        }
        return {
            "total_runs": int(n_runs),
            "total_artifacts": int(n_art),
            "total_curation_events": int(n_cur),
            "runs_by_task": by_task,
        }

    def export_manifest_json(self, output_path: str, limit: int = 500) -> str:
        """Export full lineage catalog as a FAIR JSON deposition manifest."""
        runs = [self.get_run(r["run_id"]) for r in self.list_runs(limit=limit)]
        manifest = {
            "schema": "SynXS2-Provenance-Manifest-v1",
            "software_version": __version__,
            "exported_utc": datetime.now(timezone.utc).isoformat(),
            "stats": self.stats(),
            "runs": runs,
        }
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, ensure_ascii=False, default=str)
        return output_path

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["clip_negative"] = bool(d["clip_negative"])
        d["guardrail_passed"] = bool(d["guardrail_passed"])
        d["params"] = json.loads(d.pop("params_json") or "{}")
        d["summary"] = json.loads(d.pop("summary_json") or "{}")
        return d

    @staticmethod
    def _row_to_curation(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["details"] = json.loads(d.pop("details_json") or "{}")
        return d
