# -*- coding: utf-8 -*-
"""
FAIR exporters for SynXS 2.1:
- Self-describing 2/3/4-column `.dat` (q, I[, sigma_I[, sigma_q]])
- Standard `NXcanSAS` v1.1 HDF5 (`/sasentry01/sasdata01/...`)
- Standard `sasCIF` STAR/CIF text
- Standalone reproducible zero-GUI Python script
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import h5py
import numpy as np

from .. import __version__


def _format_scalar(v: Any) -> str:
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def export_dat(
    path: str,
    q: np.ndarray,
    intensity: np.ndarray,
    sigma_i: np.ndarray | None = None,
    sigma_q: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Write a self-describing 2-, 3-, or 4-column `.dat` file with full provenance header."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    meta = dict(metadata or {})
    q = np.asarray(q, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)

    cols = ["q", "I"]
    arrays = [q, intensity]
    if sigma_i is not None:
        cols.append("sigma_I")
        arrays.append(np.asarray(sigma_i, dtype=np.float64))
    if sigma_q is not None:
        cols.append("sigma_q")
        arrays.append(np.asarray(sigma_q, dtype=np.float64))
    data = np.column_stack(arrays)

    unit = meta.get("unit", "q_A^-1")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# software: SynXS {__version__}\n")
        fh.write(f"# timestamp_utc: {datetime.now(timezone.utc).isoformat()}\n")
        fh.write(f"# q_unit: {unit}\n")
        fh.write(f"# columns: {' '.join(cols)}\n")
        for key in sorted(meta.keys()):
            if key == "unit":
                continue
            fh.write(f"# {key}: {_format_scalar(meta[key])}\n")
        for row in data:
            fh.write("  ".join(f"{x:.8e}" for x in row) + "\n")
    return path


def export_nxcansas(
    path: str,
    q: np.ndarray,
    intensity: np.ndarray,
    sigma_i: np.ndarray | None = None,
    sigma_q: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
    entry_name: str = "sasentry01",
) -> str:
    """
    Write a standard NXcanSAS v1.1 HDF5 file compatible with pyIrena, SasView, DAWN, and ATSAS.
    Layout: /<entry>/sasdata01/{Q, I[, Idev[, Qdev]]} and /<entry>/sasprocess01/...
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    meta = dict(metadata or {})
    q = np.asarray(q, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    q_unit = "1/angstrom" if "A" in str(meta.get("unit", "q_A^-1")) else "1/nm"

    with h5py.File(path, "w") as fh:
        fh.attrs["default"] = entry_name
        fh.attrs["file_name"] = os.path.basename(path)
        fh.attrs["file_time"] = datetime.now(timezone.utc).isoformat()
        fh.attrs["creator"] = f"SynXS {__version__}"
        fh.attrs["NeXus_version"] = "4.4.3"

        entry = fh.create_group(entry_name)
        entry.attrs["NX_class"] = "NXentry"
        entry.attrs["canSAS_class"] = "SASentry"
        entry.attrs["version"] = "1.1"
        entry.attrs["default"] = "sasdata01"
        entry.create_dataset("definition", data="NXcanSAS")
        entry.create_dataset("title", data=str(meta.get("source_name", "SynXS 2.1 reduced curve")))

        sasdata = entry.create_group("sasdata01")
        sasdata.attrs["NX_class"] = "NXdata"
        sasdata.attrs["canSAS_class"] = "SASdata"
        sasdata.attrs["signal"] = "I"
        sasdata.attrs["I_axes"] = "Q"
        sasdata.attrs["Q_indices"] = np.asarray([0], dtype=np.int64)

        ds_q = sasdata.create_dataset("Q", data=q)
        ds_q.attrs["units"] = q_unit
        ds_i = sasdata.create_dataset("I", data=intensity)
        ds_i.attrs["units"] = str(meta.get("intensity_units", "a.u."))

        if sigma_i is not None:
            ds_si = sasdata.create_dataset("Idev", data=np.asarray(sigma_i, dtype=np.float64))
            ds_si.attrs["units"] = ds_i.attrs["units"]
            ds_i.attrs["uncertainties"] = "Idev"
        if sigma_q is not None:
            ds_sq = sasdata.create_dataset("Qdev", data=np.asarray(sigma_q, dtype=np.float64))
            ds_sq.attrs["units"] = q_unit
            ds_q.attrs["uncertainties"] = "Qdev"

        proc = entry.create_group("sasprocess01")
        proc.attrs["NX_class"] = "NXprocess"
        proc.attrs["canSAS_class"] = "SASprocess"
        proc.create_dataset("name", data=f"SynXS {__version__}")
        proc.create_dataset("date", data=datetime.now(timezone.utc).isoformat())
        proc.create_dataset("description", data="Pauw (2017) modular SAXS/WAXS reduction with full provenance")
        proc.create_dataset("metadata_json", data=json.dumps(meta, ensure_ascii=False, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else str(v)))

        notes = proc.create_group("note")
        notes.attrs["NX_class"] = "NXnote"
        for key, val in meta.items():
            safe_k = "".join(c if c.isalnum() or c == "_" else "_" for c in str(key))
            notes.attrs[safe_k] = _format_scalar(val)

    return path


def export_sascif(
    path: str,
    q: np.ndarray,
    intensity: np.ndarray,
    sigma_i: np.ndarray | None = None,
    sigma_q: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Write a valid sasCIF (Kachala, Westbrook & Svergun, 2016) file with provenance tags."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    meta = dict(metadata or {})
    q = np.asarray(q, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    sig_i = np.asarray(sigma_i, dtype=np.float64) if sigma_i is not None else np.zeros_like(q)
    sig_q = np.asarray(sigma_q, dtype=np.float64) if sigma_q is not None else None
    data_id = "".join(c if c.isalnum() or c == "_" else "_" for c in str(meta.get("source_name", "synxs_curve")))

    def _cif_q(s: Any) -> str:
        txt = _format_scalar(s).replace("'", '"')
        return f"'{txt}'"

    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"data_{data_id}\n\n")
        fh.write(f"_sas_result.id                    1\n")
        fh.write(f"_sas_result.software              {_cif_q('SynXS ' + __version__)}\n")
        fh.write(f"_sas_result.reduction_date        {datetime.now(timezone.utc).strftime('%Y-%m-%d')}\n")
        fh.write(f"_sas_result.q_unit                {_cif_q(meta.get('unit', 'q_A^-1'))}\n")
        fh.write(f"_sas_result.mask_status           {_cif_q(meta.get('mask_status', 'unknown'))}\n")
        fh.write(f"_sas_result.clip_negative         {_cif_q(meta.get('clip_negative', False))}\n")
        fh.write(f"_sas_result.polarization_factor   {_cif_q(meta.get('polarization_factor', 'n/a'))}\n")
        fh.write(f"_sas_result.solid_angle_corrected {_cif_q(meta.get('correct_solid_angle', 'n/a'))}\n")
        fh.write(f"_sas_result.transmission          {_cif_q(meta.get('transmission', 'n/a'))}\n")
        fh.write(f"_sas_result.monitor_counts        {_cif_q(meta.get('monitor_counts', 'n/a'))}\n")
        fh.write(f"_sas_result.exposure_time         {_cif_q(meta.get('exposure_time', 'n/a'))}\n")
        fh.write(f"_sas_result.curation_history      {_cif_q(meta.get('curation_history', []))}\n\n")

        fh.write("loop_\n")
        fh.write("_sas_scan_intensity.id\n")
        fh.write("_sas_scan_intensity.momentum_transfer\n")
        fh.write("_sas_scan_intensity.intensity\n")
        fh.write("_sas_scan_intensity.intensity_su_counting\n")
        if sig_q is not None:
            fh.write("_sas_scan_intensity.momentum_transfer_su\n")
        for i in range(q.size):
            line = f"{i + 1:6d}  {q[i]:.8e}  {intensity[i]:.8e}  {sig_i[i]:.8e}"
            if sig_q is not None:
                line += f"  {sig_q[i]:.8e}"
            fh.write(line + "\n")
    return path


def export_reproducible_script(path: str, recipe_dict: dict[str, Any]) -> str:
    """Emit a clean, standalone, zero-GUI Python script reproducing the given SynXS 2.1 recipe."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    recipe_json = json.dumps(recipe_dict, indent=4, ensure_ascii=False, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else str(v))
    script = f'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Auto-generated standalone reproducible script from SynXS {__version__}.
Generated UTC: {datetime.now(timezone.utc).isoformat()}

Run directly without any GUI:
    python {os.path.basename(path)}
"""

import json
import os
os.environ["PYFAI_OPENCL"] = "False"

from synxs2.guardrails.physics_audit import audit_recipe
from synxs2.io import read_2d_image, load_geometry, load_mask, export_dat, export_nxcansas, export_sascif
from synxs2.reduction import ReductionConfig, integrate_frame

RECIPE = json.loads(r"""{recipe_json}""")


def main():
    audit = audit_recipe(RECIPE)
    print("Physics guardrail score:", audit["score"], "| passed:", audit["passed"])
    for msg in audit["warnings"]:
        print("  WARNING:", msg)
    for msg in audit["errors"]:
        print("  ERROR:", msg)
    if not audit["passed"]:
        raise RuntimeError("Recipe failed physics guardrail audit.")

    img, meta = read_2d_image(
        RECIPE["image_path"],
        dataset_path=RECIPE.get("dataset_path"),
        frame_index=int(RECIPE.get("frame_index", 0)),
    )
    ai = load_geometry(RECIPE["poni_path"])
    mask = load_mask(RECIPE.get("mask_path"))

    cfg = ReductionConfig(
        poni_path=RECIPE["poni_path"],
        mask_path=RECIPE.get("mask_path"),
        npt=int(RECIPE.get("npt", 1000)),
        unit=RECIPE.get("unit", "q_A^-1"),
        polarization_factor=RECIPE.get("polarization_factor", 0.95),
        correct_solid_angle=bool(RECIPE.get("correct_solid_angle", True)),
        error_model=RECIPE.get("error_model", "poisson"),
        monitor_counts=float(RECIPE.get("monitor_counts", 1.0)),
        transmission=float(RECIPE.get("transmission", 1.0)),
        exposure_time=float(RECIPE.get("exposure_time", 1.0)),
        thickness=float(RECIPE.get("thickness", 1.0)),
        absolute_scale=float(RECIPE.get("absolute_scale", 1.0)),
        dark_current=RECIPE.get("dark_current", 0),
        radial_range=RECIPE.get("radial_range", None),
        azimuth_range=RECIPE.get("azimuth_range", None),
        dummy=RECIPE.get("dummy", None),
        bg_q=RECIPE.get("bg_q", None),
        bg_intensity=RECIPE.get("bg_intensity", None),
        bg_sigma=RECIPE.get("bg_sigma", None),
        bg_scale=RECIPE.get("bg_scale", 1),
        bg_scale_err=RECIPE.get("bg_scale_err", 0),
        monitor_counts_err=RECIPE.get("monitor_counts_err", 0),
        transmission_err=RECIPE.get("transmission_err", 0),
        exposure_time_err=RECIPE.get("exposure_time_err", 0),
        thickness_err=RECIPE.get("thickness_err", 0),
        absolute_scale_err=RECIPE.get("absolute_scale_err", 0),
        clip_negative=bool(RECIPE.get("clip_negative", False)),
        strict_mask=bool(RECIPE.get("strict_mask", False)),
    )
    res = integrate_frame(img, ai, cfg, mask=mask, source_name=meta["source_name"])

    out_prefix = RECIPE.get("output_prefix", "synxs2_output")
    export_dat(out_prefix + ".dat", res.q, res.intensity, res.sigma_i, res.sigma_q, res.metadata)
    export_nxcansas(out_prefix + ".h5", res.q, res.intensity, res.sigma_i, res.sigma_q, res.metadata)
    export_sascif(out_prefix + ".sascif", res.q, res.intensity, res.sigma_i, res.sigma_q, res.metadata)
    print(f"Exported {{out_prefix}}.dat / .h5 (NXcanSAS) / .sascif successfully.")


if __name__ == "__main__":
    main()
'''
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(script)
    return path


def export_nxcansas_stack(
    path: str,
    q: np.ndarray,
    I_2d: np.ndarray,
    sigma_i_2d: np.ndarray | None = None,
    t_coords: np.ndarray | None = None,
    sigma_q: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
    entry_name: str = "sasentry01",
    axis_name: str = "frame_index",
    axis_units: str = "index",
) -> str:
    """
    Write a 2D time-resolved / spatial-scan NXcanSAS v1.1 HDF5 stack.
    Layout: /<entry>/sasdata01/{Q, I(T, Nq)[, Idev(T, Nq)[, Qdev(Nq)]], <axis_name>(T)}.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    meta = dict(metadata or {})
    q_np = np.asarray(q, dtype=np.float64)
    Y_np = np.asarray(I_2d, dtype=np.float64)
    if Y_np.ndim != 2:
        raise ValueError(f"Expected 2D intensity array (T, Nq), got shape {Y_np.shape}.")
    T, Nq = Y_np.shape
    if q_np.size != Nq:
        raise ValueError(f"q length {q_np.size} does not match I_2d axis 1 ({Nq}).")
    t_np = np.arange(T, dtype=np.float64) if t_coords is None else np.asarray(t_coords, dtype=np.float64)
    q_unit = "1/angstrom" if "A" in str(meta.get("unit", "q_A^-1")) else "1/nm"

    with h5py.File(path, "w") as fh:
        fh.attrs["default"] = entry_name
        fh.attrs["file_name"] = os.path.basename(path)
        fh.attrs["file_time"] = datetime.now(timezone.utc).isoformat()
        fh.attrs["creator"] = f"SynXS {__version__}"
        fh.attrs["NeXus_version"] = "4.4.3"

        entry = fh.create_group(entry_name)
        entry.attrs["NX_class"] = "NXentry"
        entry.attrs["canSAS_class"] = "SASentry"
        entry.attrs["version"] = "1.1"
        entry.attrs["default"] = "sasdata01"
        entry.create_dataset("definition", data="NXcanSAS")
        entry.create_dataset("title", data=str(meta.get("title", f"SynXS {__version__} 2D series ({T} frames)")))

        sasdata = entry.create_group("sasdata01")
        sasdata.attrs["NX_class"] = "NXdata"
        sasdata.attrs["canSAS_class"] = "SASdata"
        sasdata.attrs["signal"] = "I"
        sasdata.attrs["I_axes"] = f"{axis_name},Q"
        sasdata.attrs["Q_indices"] = np.asarray([1], dtype=np.int64)

        ds_t = sasdata.create_dataset(axis_name, data=t_np)
        ds_t.attrs["units"] = axis_units
        ds_q = sasdata.create_dataset("Q", data=q_np)
        ds_q.attrs["units"] = q_unit
        ds_i = sasdata.create_dataset("I", data=Y_np)
        ds_i.attrs["units"] = str(meta.get("intensity_units", "a.u."))
        if sigma_i_2d is not None:
            ds_si = sasdata.create_dataset("Idev", data=np.asarray(sigma_i_2d, dtype=np.float64))
            ds_si.attrs["units"] = ds_i.attrs["units"]
            ds_i.attrs["uncertainties"] = "Idev"
        if sigma_q is not None:
            ds_sq = sasdata.create_dataset("Qdev", data=np.asarray(sigma_q, dtype=np.float64))
            ds_sq.attrs["units"] = q_unit
            ds_q.attrs["uncertainties"] = "Qdev"

        proc = entry.create_group("sasprocess01")
        proc.attrs["NX_class"] = "NXprocess"
        proc.attrs["canSAS_class"] = "SASprocess"
        proc.create_dataset("name", data=f"SynXS {__version__}")
        proc.create_dataset("date", data=datetime.now(timezone.utc).isoformat())
        proc.create_dataset("metadata_json", data=json.dumps(meta, ensure_ascii=False, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else str(v)))
    return path


def export_colab_notebook(path: str, recipe_dict: dict[str, Any]) -> str:
    """Export a customized, GPU-ready Google Colab `.ipynb` reproducing a SynXS 2.1 recipe."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    recipe_json = json.dumps(recipe_dict, indent=2, ensure_ascii=False, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else str(v))
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# SynXS {__version__} — Exported GPU Workflow Notebook\n",
                    "\n",
                    f"Generated UTC: `{datetime.now(timezone.utc).isoformat()}`\n",
                    "\n",
                    "Upload your data and the `synxs2` package, then run all cells.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!pip install -q numpy scipy matplotlib fabio pyFAI h5py scikit-learn lmfit\n",
                    "import os, json, torch\n",
                    "os.environ['PYFAI_OPENCL'] = 'False'\n",
                    "print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from synxs2.guardrails import audit_recipe\n",
                    f"RECIPE = json.loads(r'''{recipe_json}''')\n",
                    "audit = audit_recipe(RECIPE)\n",
                    "print('Guardrail:', audit)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from synxs2.guardrails.workflow_runner import WorkflowRunner\n",
                    "runner = WorkflowRunner()\n",
                    "result = runner.run(RECIPE)\n",
                    "print('Workflow status:', result['status'])\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
    return path
