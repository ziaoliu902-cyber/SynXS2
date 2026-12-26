# -*- coding: utf-8 -*-
"""
Beamline monitor & flux log parsers:
- SSRF BL19U2 `.Iochamber`
- DESY PETRA III `.fio`
- Generic CSV monitor table (filename/index, monitor, transmission, exposure, thickness)
"""

from __future__ import annotations

import csv
import re
from typing import Any

import numpy as np


def parse_bl19u2_iochamber(path: str, shutter_threshold_frac: float = 0.05) -> dict[str, Any]:
    """
    Parse an SSRF BL19U2 `.Iochamber` file.

    Automatically detects open-shutter readings (above `shutter_threshold_frac * max`)
    so dark-current leading rows (e.g. 1e-12 A vs 1.5e-8 A) do not bias mean flux I0.
    """
    meta: dict[str, str] = {}
    times: list[str] = []
    values: list[float] = []

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                body = s[1:].strip()
                if ":" in body:
                    k, v = body.split(":", 1)
                    meta[k.strip()] = v.strip()
                continue
            parts = s.split()
            if len(parts) >= 2:
                try:
                    val = float(parts[1])
                except ValueError:
                    continue
                times.append(parts[0])
                values.append(val)

    if not values:
        raise ValueError(f"No ion-chamber readings found in {path}")
    arr = np.asarray(values, dtype=np.float64)
    vmax = float(np.max(arr))
    open_mask = arr >= (shutter_threshold_frac * vmax) if vmax > 0 else np.ones_like(arr, dtype=bool)
    open_vals = arr[open_mask] if np.any(open_mask) else arr

    return {
        "format": "bl19u2_iochamber",
        "beamline": meta.get("Beamline", "BL19U2"),
        "timestamp": meta.get("Time", ""),
        "times": times,
        "values": arr,
        "open_mask": open_mask,
        "i0_mean": float(np.mean(open_vals)),
        "i0_std": float(np.std(open_vals, ddof=1)) if open_vals.size > 1 else 0.0,
        "n_total": int(arr.size),
        "n_open": int(open_vals.size),
        "source_path": path,
    }


def parse_desy_fio(path: str) -> dict[str, Any]:
    """
    Parse a DESY PETRA III `.fio` scan log (`%c` comments, `%p` parameters, `%d` data table).
    """
    comments: list[str] = []
    params: dict[str, Any] = {}
    col_names: list[str] = []
    rows: list[list[float]] = []

    section: str | None = None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("!"):
                continue
            if s.startswith("%c"):
                section = "c"
                continue
            if s.startswith("%p"):
                section = "p"
                continue
            if s.startswith("%d"):
                section = "d"
                continue

            if section == "c":
                comments.append(s)
            elif section == "p":
                if "=" in s:
                    k, v = s.split("=", 1)
                    k = k.strip()
                    v_str = v.strip()
                    try:
                        params[k] = float(v_str)
                    except ValueError:
                        params[k] = v_str
            elif section == "d":
                m_col = re.match(r"^Col\s+\d+\s+(\S+)", s, flags=re.IGNORECASE)
                if m_col:
                    col_names.append(m_col.group(1))
                    continue
                parts = s.split()
                try:
                    rows.append([float(x) for x in parts])
                except ValueError:
                    continue

    data = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, len(col_names)), dtype=np.float64)
    columns: dict[str, np.ndarray] = {}
    if data.size > 0:
        for idx, cname in enumerate(col_names):
            if idx < data.shape[1]:
                columns[cname] = data[:, idx]

    # Identify common short aliases (e.g. POS, ZS, IPETRA, VFC01)
    short_columns: dict[str, np.ndarray] = {}
    for cname, arr in columns.items():
        short = cname.split("_")[-1]
        if short not in short_columns:
            short_columns[short] = arr

    return {
        "format": "desy_fio",
        "comments": comments,
        "params": params,
        "energy_ev": float(params["ENERGY"]) if "ENERGY" in params and isinstance(params["ENERGY"], (int, float)) else None,
        "column_names": col_names,
        "columns": columns,
        "short_columns": short_columns,
        "data": data,
        "n_rows": int(data.shape[0]),
        "source_path": path,
    }


def parse_monitor_csv(path: str) -> list[dict[str, Any]]:
    """
    Parse a generic CSV monitor table with flexible column names:
    filename/frame/index, monitor/i0, transmission/trans/t, exposure/time/exp, thickness/d.
    """
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, r in enumerate(reader):
            norm = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in r.items() if k}

            def _get_float(keys: tuple[str, ...], default: float = 1.0) -> float:
                for k in keys:
                    if k in norm and norm[k] != "":
                        return float(norm[k])
                return default

            rows.append({
                "index": idx,
                "name": norm.get("filename") or norm.get("file") or norm.get("name") or str(idx),
                "monitor": _get_float(("monitor", "i0", "flux", "ionchamber"), 1.0),
                "transmission": _get_float(("transmission", "trans", "t"), 1.0),
                "exposure": _get_float(("exposure", "exposure_time", "exp", "time"), 1.0),
                "thickness": _get_float(("thickness", "path_length", "d"), 1.0),
            })
    return rows


def parse_esrf_edf_header(path: str) -> dict[str, Any]:
    """
    Extract monitor counts, exposure time, transmission, and wavelength from an ESRF EDF/SPEC
    frame header (reads only the ASCII `{ ... }` header block, zero pixel loading overhead).
    """
    header: dict[str, str] = {}
    with open(path, "rb") as fh:
        raw = fh.read(65536)
    txt = raw.decode("ascii", errors="ignore")
    end_idx = txt.find("}")
    if end_idx > 0:
        txt = txt[:end_idx]
    for line in txt.splitlines():
        s = line.strip().rstrip(";").strip()
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        header[k.strip()] = v.strip()

    def _find_float(keys: tuple[str, ...]) -> float | None:
        lower_map = {k.lower(): v for k, v in header.items()}
        for cand in keys:
            if cand.lower() in lower_map:
                m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", lower_map[cand.lower()])
                if m:
                    return float(m.group(0))
        return None

    # Also check counter_pos / counter_mne pairs used at ESRF ID02/BM20
    counters: dict[str, float] = {}
    if "counter_mne" in header and "counter_pos" in header:
        mnes = header["counter_mne"].split()
        vals = header["counter_pos"].split()
        for nm, vs in zip(mnes, vals):
            try:
                counters[nm] = float(vs)
            except ValueError:
                pass

    return {
        "format": "esrf_edf_header",
        "source_path": path,
        "header": header,
        "counters": counters,
        "exposure_time": _find_float(("count_time", "exposure_time", "time", "exp_time")),
        "monitor_counts": _find_float(("monitor", "i0", "mon", "cnt_mon")) or counters.get("mon") or counters.get("i0"),
        "transmission": _find_float(("transmission", "trans")) or counters.get("trans"),
        "wavelength_A": _find_float(("wavelength",)),
    }


def extract_nexus_monitors(path: str) -> dict[str, Any]:
    """
    Search an HDF5/NeXus file for standard NXmonitor / detector metadata datasets
    (incident flux, transmission, exposure_time, count_time, wavelength).
    """
    import h5py

    candidates: dict[str, Any] = {}
    wanted = {
        "monitor": ("monitor", "i0", "incident_flux", "flux", "ionchamber"),
        "transmission": ("transmission", "trans", "sample_transmission"),
        "exposure_time": ("count_time", "exposure_time", "frame_time", "acquisition_time"),
        "wavelength": ("incident_wavelength", "wavelength"),
    }

    with h5py.File(path, "r") as fh:
        def _visitor(name: str, obj: Any) -> None:
            if not isinstance(obj, h5py.Dataset):
                return
            lname = name.lower()
            leaf = lname.split("/")[-1]
            for field, aliases in wanted.items():
                if field in candidates:
                    continue
                if any(a == leaf or (field == "monitor" and "monitor" in lname and leaf == "data") for a in aliases):
                    try:
                        val = obj[()]
                        if isinstance(val, np.ndarray):
                            if val.size == 1:
                                candidates[field] = float(val.reshape(-1)[0])
                            elif val.ndim == 1 and np.issubdtype(val.dtype, np.number):
                                candidates[field] = val.astype(np.float64)
                        elif isinstance(val, (int, float, np.number)):
                            candidates[field] = float(val)
                    except Exception:
                        continue
        fh.visititems(_visitor)

    return {
        "format": "nexus_hdf5_monitors",
        "source_path": path,
        "monitor": candidates.get("monitor"),
        "transmission": candidates.get("transmission"),
        "exposure_time": candidates.get("exposure_time"),
        "wavelength": candidates.get("wavelength"),
    }


def load_beamline_monitor(path: str) -> dict[str, Any]:
    """Auto-dispatch beamline monitor parser based on file extension."""
    import os
    ext = os.path.splitext(path)[1].lower()
    if ext == ".iochamber":
        return parse_bl19u2_iochamber(path)
    if ext == ".fio":
        return parse_desy_fio(path)
    if ext in (".edf", ".cor"):
        return parse_esrf_edf_header(path)
    if ext in (".h5", ".hdf5", ".nxs", ".nx"):
        return extract_nexus_monitors(path)
    if ext in (".csv", ".tsv"):
        return {"format": "csv", "source_path": path, "rows": parse_monitor_csv(path)}
    raise ValueError(f"Unsupported monitor log format '{ext}' for {path}")
