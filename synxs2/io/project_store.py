# -*- coding: utf-8 -*-
"""
SynXS 2.1 Project Archive (`.synxsproj`) & Undo/Redo Command History (`synxs2.io.project_store`).

Saves and restores complete interactive analysis sessions as portable ZIP archives
containing recipe JSON, reduced 1D curves (`.npz`), active 2D mask (`.npy`),
curation events, and provenance metadata.
"""

from __future__ import annotations

import copy
import datetime as _dt
import io
import json
import os
import zipfile
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import __version__


class CommandHistory:
    """Bounded Undo/Redo state snapshot stack for GUI recipes, masks, and curation actions."""

    def __init__(self, maxlen: int = 50) -> None:
        self.maxlen = max(int(maxlen), 2)
        self._undo_stack: list[tuple[str, Any]] = []
        self._redo_stack: list[tuple[str, Any]] = []

    def push(self, label: str, state: Any) -> None:
        self._undo_stack.append((str(label), copy.deepcopy(state)))
        if len(self._undo_stack) > self.maxlen:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) >= 2

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) >= 1

    def undo(self) -> tuple[str, Any] | None:
        if not self.can_undo:
            return None
        current = self._undo_stack.pop()
        self._redo_stack.append(current)
        lbl, st = self._undo_stack[-1]
        return lbl, copy.deepcopy(st)

    def redo(self) -> tuple[str, Any] | None:
        if not self.can_redo:
            return None
        nxt = self._redo_stack.pop()
        self._undo_stack.append(nxt)
        lbl, st = nxt
        return lbl, copy.deepcopy(st)

    def clear(self) -> None:
        self._undo_stack.clear()
        self._redo_stack.clear()


@dataclass
class SynXSProject:
    """Portable project archive bundle serialized as ``.synxsproj`` (ZIP)."""

    name: str = "Untitled_SynXS_Project"
    recipe: dict[str, Any] = field(default_factory=dict)
    curves: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    mask: np.ndarray | None = None
    curation_log: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""
    provenance_manifest: dict[str, Any] = field(default_factory=dict)
    created_utc: str = field(default_factory=lambda: _dt.datetime.now(_dt.timezone.utc).isoformat())

    def save(self, path: str) -> str:
        """Write project archive to ``path`` (typically ending with ``.synxsproj``)."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        meta = {
            "format": "synxsproj",
            "format_version": "1.0",
            "synxs_version": __version__,
            "name": self.name,
            "created_utc": self.created_utc,
            "notes": self.notes,
            "curve_names": sorted(self.curves.keys()),
            "has_mask": self.mask is not None,
        }
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("project_meta.json", json.dumps(meta, indent=2))
            zf.writestr("recipe.json", json.dumps(self.recipe, indent=2, default=str))
            zf.writestr("curation_log.json", json.dumps(self.curation_log, indent=2, default=str))
            zf.writestr("provenance_manifest.json", json.dumps(self.provenance_manifest, indent=2, default=str))

            if self.curves:
                packed: dict[str, np.ndarray] = {}
                for cname, cdict in self.curves.items():
                    safe = cname.replace("/", "_").replace("\\", "_")
                    for arr_k, arr_v in cdict.items():
                        packed[f"{safe}__{arr_k}"] = np.asarray(arr_v)
                buf = io.BytesIO()
                np.savez_compressed(buf, **packed)
                zf.writestr("curves.npz", buf.getvalue())

            if self.mask is not None:
                mbuf = io.BytesIO()
                np.save(mbuf, np.asarray(self.mask, dtype=bool))
                zf.writestr("mask.npy", mbuf.getvalue())
        return path

    @classmethod
    def load(cls, path: str) -> "SynXSProject":
        """Restore a ``SynXSProject`` from a ``.synxsproj`` archive."""
        with zipfile.ZipFile(path, "r") as zf:
            meta = json.loads(zf.read("project_meta.json").decode("utf-8"))
            recipe = json.loads(zf.read("recipe.json").decode("utf-8"))
            curation = json.loads(zf.read("curation_log.json").decode("utf-8"))
            prov = json.loads(zf.read("provenance_manifest.json").decode("utf-8"))

            curves: dict[str, dict[str, np.ndarray]] = {}
            if "curves.npz" in zf.namelist():
                with np.load(io.BytesIO(zf.read("curves.npz")), allow_pickle=False) as npz:
                    for key in npz.files:
                        if "__" in key:
                            cname, arr_k = key.rsplit("__", 1)
                            curves.setdefault(cname, {})[arr_k] = npz[key].copy()

            mask = None
            if "mask.npy" in zf.namelist():
                mask = np.load(io.BytesIO(zf.read("mask.npy")), allow_pickle=False)

        return cls(
            name=meta.get("name", os.path.basename(path)),
            recipe=recipe,
            curves=curves,
            mask=mask,
            curation_log=curation,
            notes=meta.get("notes", ""),
            provenance_manifest=prov,
            created_utc=meta.get("created_utc", ""),
        )
