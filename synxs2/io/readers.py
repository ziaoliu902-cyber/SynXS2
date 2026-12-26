# -*- coding: utf-8 -*-
"""
Unified readers for synchrotron 2D area-detector frames (HDF5/NeXus, TIF, CBF, EDF),
1D scattering curves, pyFAI geometries, masks, and CIF calibrant structures.
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Any

os.environ.setdefault("PYFAI_OPENCL", "False")

import fabio
import h5py
import numpy as np
import pyFAI

pyFAI.use_opencl = False

GEOMETRY_SUPPORTED_HINT = (
    "Supported geometry files: a pyFAI .poni file (native), or a JSON dictionary holding the "
    "same pyFAI keys (detector, dist, poni1, poni2, rot1, rot2, rot3, wavelength). "
    "A CIF file describes a crystal structure, not a detector geometry, and is NOT accepted here."
)

HDF5_EXTS = {".h5", ".hdf5", ".nxs", ".nx"}
PREFERRED_H5_PATHS = (
    "/entry/data/data",
    "/entry/instrument/detector/data",
    "/entry1/data/data",
    "/data/data",
    "/data",
)


def list_hdf5_datasets(path: str) -> list[dict[str, Any]]:
    """Return metadata for all 2D or 3D numeric datasets inside an HDF5/NeXus file."""
    found: list[dict[str, Any]] = []
    with h5py.File(path, "r") as fh:
        def _visitor(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset) and obj.ndim in (2, 3):
                if np.issubdtype(obj.dtype, np.number):
                    found.append({
                        "path": "/" + name.lstrip("/"),
                        "shape": tuple(int(s) for s in obj.shape),
                        "dtype": str(obj.dtype),
                        "ndim": int(obj.ndim),
                        "n_frames": int(obj.shape[0]) if obj.ndim == 3 else 1,
                        "attrs": {k: _safe_attr(v) for k, v in obj.attrs.items()},
                    })
        fh.visititems(_visitor)
    return found


def _safe_attr(val: Any) -> Any:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, np.ndarray):
        return val.tolist() if val.size <= 16 else f"ndarray{val.shape}"
    return val


def _select_h5_dataset(fh: h5py.File, dataset_path: str | None = None) -> str:
    if dataset_path:
        key = dataset_path if dataset_path in fh else dataset_path.lstrip("/")
        if key not in fh:
            raise KeyError(f"Dataset '{dataset_path}' not found in HDF5 file.")
        return "/" + key.lstrip("/")

    for cand in PREFERRED_H5_PATHS:
        key = cand.lstrip("/")
        if key in fh and isinstance(fh[key], h5py.Dataset) and fh[key].ndim in (2, 3):
            return "/" + key

    candidates: list[tuple[int, str]] = []

    def _visitor(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset) and obj.ndim in (2, 3) and np.issubdtype(obj.dtype, np.number):
            # Prefer largest pixel area (y * x)
            area = int(obj.shape[-2]) * int(obj.shape[-1])
            candidates.append((area, "/" + name.lstrip("/")))

    fh.visititems(_visitor)
    if not candidates:
        raise ValueError("No 2D/3D numeric detector dataset found in HDF5 file.")
    candidates.sort(reverse=True)
    return candidates[0][1]


def read_2d_image(
    path: str,
    dataset_path: str | None = None,
    frame_index: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Read a single 2D detector frame from HDF5/NeXus (.h5/.hdf5/.nxs) or any FabIO format
    (.tif/.tiff/.cbf/.edf/.raw/.img).

    Returns
    -------
    image : np.ndarray (float64)
    metadata : dict with source path, format, frame_index, n_frames, dataset_path, header/attrs
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in HDF5_EXTS:
        with h5py.File(path, "r") as fh:
            dpath = _select_h5_dataset(fh, dataset_path)
            ds = fh[dpath.lstrip("/")]
            if ds.ndim == 2:
                n_frames = 1
                if frame_index != 0:
                    raise IndexError(f"2D dataset '{dpath}' only has 1 frame; got frame_index={frame_index}.")
                img = np.asarray(ds[()], dtype=np.float64)
            elif ds.ndim == 3:
                n_frames = int(ds.shape[0])
                if not (0 <= frame_index < n_frames):
                    raise IndexError(f"frame_index={frame_index} out of range [0, {n_frames - 1}] for '{dpath}'.")
                img = np.asarray(ds[frame_index], dtype=np.float64)
            else:
                raise ValueError(f"Expected 2D or 3D dataset, got shape {ds.shape}.")
            attrs = {k: _safe_attr(v) for k, v in ds.attrs.items()}
            # Collect optional entry-level header/metadata
            header_text = ""
            hdr_key = os.path.dirname(dpath.lstrip("/")) + "/headers"
            if hdr_key in fh and isinstance(fh[hdr_key], h5py.Dataset):
                try:
                    raw_h = fh[hdr_key][frame_index] if fh[hdr_key].ndim >= 1 and frame_index < len(fh[hdr_key]) else fh[hdr_key][()]
                    header_text = raw_h.decode("utf-8", errors="replace") if isinstance(raw_h, (bytes, bytearray)) else str(raw_h)
                except Exception:
                    header_text = ""
            meta = {
                "source_path": path,
                "source_name": f"{os.path.basename(path)}[{frame_index}]" if n_frames > 1 else os.path.basename(path),
                "format": "hdf5",
                "dataset_path": dpath,
                "frame_index": int(frame_index),
                "n_frames": int(n_frames),
                "attrs": attrs,
                "header_text": header_text[:1000],
            }
            return img, meta

    fimg = fabio.open(path)
    img = np.asarray(fimg.data, dtype=np.float64)
    meta = {
        "source_path": path,
        "source_name": os.path.basename(path),
        "format": ext.lstrip(".") or "fabio",
        "dataset_path": None,
        "frame_index": 0,
        "n_frames": int(getattr(fimg, "nframes", 1) or 1),
        "header": {str(k): str(v) for k, v in getattr(fimg, "header", {}).items()},
    }
    return img, meta


def read_2d_stack(
    path_or_dir: str,
    indices: list[int] | None = None,
    dataset_path: str | None = None,
    pattern: str = "*",
) -> tuple[list[np.ndarray], list[str], list[dict[str, Any]]]:
    """Read a sequence of 2D frames from a multi-frame HDF5 file or a directory of images."""
    frames: list[np.ndarray] = []
    names: list[str] = []
    metas: list[dict[str, Any]] = []

    if os.path.isfile(path_or_dir) and os.path.splitext(path_or_dir)[1].lower() in HDF5_EXTS:
        with h5py.File(path_or_dir, "r") as fh:
            dpath = _select_h5_dataset(fh, dataset_path)
            ds = fh[dpath.lstrip("/")]
            n_frames = int(ds.shape[0]) if ds.ndim == 3 else 1
            sel = list(range(n_frames)) if indices is None else list(indices)
            for idx in sel:
                arr = np.asarray(ds[idx] if ds.ndim == 3 else ds[()], dtype=np.float64)
                frames.append(arr)
                nm = f"{os.path.basename(path_or_dir)}[{idx}]"
                names.append(nm)
                metas.append({
                    "source_path": path_or_dir,
                    "source_name": nm,
                    "format": "hdf5",
                    "dataset_path": dpath,
                    "frame_index": int(idx),
                    "n_frames": n_frames,
                })
        return frames, names, metas

    if os.path.isdir(path_or_dir):
        all_files = sorted(glob.glob(os.path.join(path_or_dir, pattern)))
        exts = HDF5_EXTS | {".tif", ".tiff", ".cbf", ".edf", ".img", ".raw", ".mccd", ".mar3450"}
        img_files = [f for f in all_files if os.path.isfile(f) and os.path.splitext(f)[1].lower() in exts]
        if indices is not None:
            img_files = [img_files[i] for i in indices]
        for fp in img_files:
            img, meta = read_2d_image(fp, dataset_path=dataset_path, frame_index=0)
            frames.append(img)
            names.append(meta["source_name"])
            metas.append(meta)
        return frames, names, metas

    raise FileNotFoundError(f"Path not found: {path_or_dir}")


def read_1d_curve(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, str]]:
    """
    Parse a 2-, 3-, or 4-column 1D scattering file (.dat, .xy, .txt, .csv).
    Columns: q, I[, sigma_I[, sigma_q]].
    Returns (q, I, sigma_I, sigma_q, header_dict).
    """
    header: dict[str, str] = {}
    rows: list[list[float]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#") or s.startswith("!"):
                body = s.lstrip("#! ").strip()
                if ":" in body:
                    k, v = body.split(":", 1)
                    header[k.strip()] = v.strip()
                elif "=" in body:
                    k, v = body.split("=", 1)
                    header[k.strip()] = v.strip()
                continue
            parts = re.split(r"[\s,;]+", s)
            try:
                vals = [float(x) for x in parts if x]
            except ValueError:
                continue
            if len(vals) >= 2:
                rows.append(vals)

    if not rows:
        raise ValueError(f"No numeric data rows found in {path}")
    ncols = min(len(r) for r in rows)
    arr = np.asarray([r[:ncols] for r in rows], dtype=np.float64)
    q = arr[:, 0]
    intensity = arr[:, 1]
    sigma_i = arr[:, 2] if ncols >= 3 else None
    sigma_q = arr[:, 3] if ncols >= 4 else None
    if ncols == 3 and header.get("columns", "").split()[-1:] == ["sigma_q"]:
        sigma_i, sigma_q = None, arr[:, 2]
    return q, intensity, sigma_i, sigma_q, header


def load_geometry(file_path: str) -> pyFAI.AzimuthalIntegrator:
    """Load a detector geometry from a pyFAI .poni file or pyFAI-style JSON dict. Rejects .cif."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".cif":
        raise ValueError(
            f"Cannot use a CIF file as a detector geometry: {file_path}\n{GEOMETRY_SUPPORTED_HINT}"
        )
    errors = []
    try:
        return pyFAI.load(file_path)
    except Exception as exc:
        errors.append(f"pyFAI.load: {exc}")
    try:
        with open(file_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise TypeError("JSON root is not an object")
        return pyFAI.AzimuthalIntegrator(**data)
    except Exception as exc:
        errors.append(f"JSON dict: {exc}")
    raise ValueError(
        f"Unable to parse geometry file: {file_path}\n{GEOMETRY_SUPPORTED_HINT}\nDetails: {' | '.join(errors)}"
    )


def load_mask(mask_path: str | None) -> np.ndarray | None:
    """Load a 2D detector mask (.edf, .tif, .npy, .h5) as a boolean array (True = masked)."""
    if not mask_path:
        return None
    ext = os.path.splitext(mask_path)[1].lower()
    if ext == ".npy":
        return np.asarray(np.load(mask_path), dtype=bool)
    if ext in HDF5_EXTS:
        arr, _ = read_2d_image(mask_path)
        return np.asarray(arr != 0, dtype=bool)
    arr = fabio.open(mask_path).data
    return np.asarray(arr != 0, dtype=bool)


def _cif_number(text: str) -> float | None:
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text or "")
    return float(m.group(0)) if m else None


def _centring_allows(letter: str, h: int, k: int, l: int) -> bool:
    letter = (letter or "P").upper()[:1]
    if letter == "P":
        return True
    if letter == "I":
        return (h + k + l) % 2 == 0
    if letter == "F":
        return abs(h) % 2 == abs(k) % 2 == abs(l) % 2
    if letter == "C":
        return (h + k) % 2 == 0
    if letter == "A":
        return (k + l) % 2 == 0
    if letter == "B":
        return (h + l) % 2 == 0
    if letter == "R":
        return (-h + k + l) % 3 == 0
    return True


def load_calibrant_cif(
    path: str,
    hkl_max: int = 12,
    d_min: float = 0.8,
    d_max: float = 60.0,
) -> list[tuple[float, float, str]]:
    """Read Bragg reflections (q_A^-1, d_A, hkl) from a CIF crystal structure for peak indexing."""
    values: dict[str, float | None] = {}
    symbol = ""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s.startswith("_"):
                continue
            parts = s.split(None, 1)
            key = parts[0].lower()
            val = parts[1] if len(parts) > 1 else ""
            if key in (
                "_cell_length_a", "_cell_length_b", "_cell_length_c",
                "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma",
            ):
                values[key] = _cif_number(val)
            elif key in (
                "_symmetry_space_group_name_h-m",
                "_space_group_name_h-m_alt",
                "_symmetry_space_group_name_h-m_alt",
            ):
                symbol = val.strip().strip("'\"").strip()

    a = values.get("_cell_length_a")
    b = values.get("_cell_length_b", a)
    c = values.get("_cell_length_c", a)
    if not a or not b or not c:
        raise ValueError(f"No unit-cell parameters found in {os.path.basename(path)}")
    al = values.get("_cell_angle_alpha") or 90.0
    be = values.get("_cell_angle_beta") or 90.0
    ga = values.get("_cell_angle_gamma") or 90.0

    ar, br, gr = np.radians([al, be, ga])
    G = np.array([
        [a * a, a * b * np.cos(gr), a * c * np.cos(br)],
        [a * b * np.cos(gr), b * b, b * c * np.cos(ar)],
        [a * c * np.cos(br), b * c * np.cos(ar), c * c],
    ], dtype=np.float64)
    Ginv = np.linalg.inv(G)
    centring = symbol[:1] if symbol else "P"

    seen: dict[float, tuple[int, int, int]] = {}
    out: list[tuple[float, float, str]] = []
    for h in range(-hkl_max, hkl_max + 1):
        for k in range(-hkl_max, hkl_max + 1):
            for l in range(-hkl_max, hkl_max + 1):
                if h == 0 and k == 0 and l == 0:
                    continue
                if not _centring_allows(centring, h, k, l):
                    continue
                v = np.array([h, k, l], dtype=np.float64)
                inv_d2 = float(v @ Ginv @ v)
                if inv_d2 <= 0:
                    continue
                d = 1.0 / np.sqrt(inv_d2)
                if not (d_min <= d <= d_max):
                    continue
                srt = tuple(sorted((abs(h), abs(k), abs(l)), reverse=True))
                key = round(d, 4)
                if key in seen and seen[key] >= srt:
                    continue
                seen[key] = srt
                out.append((2.0 * np.pi / d, d, f"{srt[0]}{srt[1]}{srt[2]}"))
    out.sort()
    if not out:
        raise ValueError("No reflections found — check the unit-cell parameters in the CIF.")
    return out
