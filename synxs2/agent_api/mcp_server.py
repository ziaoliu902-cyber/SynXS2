# -*- coding: utf-8 -*-
"""
AI-Ready Typed Tool API & Model Context Protocol (MCP) JSON-RPC 2.0 Stdio Server.

Aligned with the 2026 JAC trend (e.g., pyIrena's MCP integration), this module exposes
21 physics-audited SynXS 2.1 tools via a typed JSON schema registry so automated pipelines
and LLM agents can invoke SAXS/WAXS reduction, quality control, modeling, and unmixing
safely behind the Pauw (2017) guardrail layer.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Callable

os.environ.setdefault("PYFAI_OPENCL", "False")

import numpy as np

from .. import __version__
from ..background import FrameQualityController, SelfCalibratingBayesianBG
from ..coupled import coupled_saxs_waxs_refinement
from ..guardrails import audit_recipe
from ..io import (
    ProvenanceDB,
    export_dat,
    list_hdf5_datasets,
    load_geometry,
    load_mask,
    read_1d_curve,
    read_2d_image,
)
from ..reciprocal import (
    decouple_harmonic_wobble_and_stress,
    extract_pole_figure_cut,
    fit_2d_ring_strain_ellipse,
    remap_to_qr_qz,
)
from ..reduction import (
    AdaptiveCSRIntegrator,
    GeometryUncertainty,
    ReductionConfig,
    TorchCake2DIntegrator,
    TorchCSRIntegrator,
    apply_dynamic_zinger_mask,
    calibrate_empirical_resolution,
    integrate_cake_2d,
    integrate_frame,
    probe_hardware_tiers,
    propagate_geometry_covariance,
)
from ..reporting import ExperimentReportData, ReportBuilder
from ..saxs_models import SAXSModelFitter, auto_guinier, run_affine_invariant_mcmc
from ..streaming import GPUInVRAMPhysicsStreamer
from ..unmixing import DualScalePhysicalMCR, ScaleSpaceWarpedMCR, WarpedDifferentiableMCR
from ..waxs_models import PawleyProfileRefiner


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


class SynXSAgentAPI:
    """Physics-audited typed JSON API exposing 21 core SynXS 2.1 operations."""

    def __init__(self, provenance_db_path: str | None = None) -> None:
        self.db_path = provenance_db_path
        self._db: ProvenanceDB | None = ProvenanceDB(provenance_db_path) if provenance_db_path else None
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "audit_recipe": self._tool_audit_recipe,
            "inspect_hdf5": self._tool_inspect_hdf5,
            "reduce_frame": self._tool_reduce_frame,
            "calibrate_empirical_resolution": self._tool_calibrate_resolution,
            "run_bayesian_bg": self._tool_bayesian_bg,
            "run_frame_qc": self._tool_frame_qc,
            "fit_saxs_model": self._tool_fit_saxs_model,
            "run_warped_mcr": self._tool_warped_mcr,
            "run_coupled_saxs_waxs": self._tool_coupled,
            "query_provenance_db": self._tool_query_db,
            "fit_2d_stress_ellipse": self._tool_fit_2d_stress,
            "remap_giwaxs_qr_qz": self._tool_giwaxs_remap,
            "refine_waxs_anisotropic": self._tool_waxs_refine,
            "run_saxs_mcmc": self._tool_saxs_mcmc,
            "generate_experiment_report": self._tool_generate_report,
            "run_scale_space_mcr": self._tool_scale_space_mcr,
            "decouple_harmonic_stress": self._tool_harmonic_stress,
            "gpu_batch_integrate": self._tool_gpu_batch_integrate,
            "run_dual_scale_mcr": self._tool_dual_scale_mcr,
            "gpu_invram_physics_stream": self._tool_gpu_invram_stream,
            "probe_hardware_backends": self._tool_probe_hardware,
        }

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def tool_definitions(self) -> list[dict[str, Any]]:
        """Return MCP-compatible tool definitions with JSON schemas."""
        return [
            {
                "name": "audit_recipe",
                "description": "Audit a SAXS/WAXS reduction recipe against Pauw (2017) physics guardrails.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"recipe": {"type": "object"}},
                    "required": ["recipe"],
                },
            },
            {
                "name": "inspect_hdf5",
                "description": "List 2D/3D detector datasets, shapes, dtypes, and frame counts in an HDF5/NeXus file.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
            {
                "name": "reduce_frame",
                "description": "Reduce a 2D detector frame (HDF5/TIF/CBF/EDF) with Pauw (2017) corrections and optional dynamic zinger masking & sigma_q propagation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "image_path": {"type": "string"},
                        "poni_path": {"type": "string"},
                        "mask_path": {"type": "string"},
                        "frame_index": {"type": "integer", "default": 0},
                        "npt": {"type": "integer", "default": 500},
                        "clip_negative": {"type": "boolean", "default": False},
                        "dynamic_zinger_mask": {"type": "boolean", "default": False},
                        "prop_geom_cov": {"type": "boolean", "default": False},
                        "output_dat": {"type": "string"},
                    },
                    "required": ["image_path", "poni_path"],
                },
            },
            {
                "name": "calibrate_empirical_resolution",
                "description": "Fit Caglioti instrumental resolution law FWHM_inst^2(q) = U*q^2 + V*q + W from a calibrant 1D pattern (CeO2/LaB6).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "curve_path": {"type": "string"},
                        "calibrant_q_list": {"type": "array", "items": {"type": "number"}},
                        "half_window": {"type": "number", "default": 0.12},
                    },
                    "required": ["curve_path", "calibrant_q_list"],
                },
            },
            {
                "name": "run_bayesian_bg",
                "description": "Engine 1: Self-calibrating Bayesian background subtraction without negative clipping.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sample_path": {"type": "string"},
                        "solvent_path": {"type": "string"},
                        "output_dat": {"type": "string"},
                    },
                    "required": ["sample_path", "solvent_path"],
                },
            },
            {
                "name": "run_frame_qc",
                "description": "Run hybrid physics + PyTorch Autoencoder QC tagging on a list of 1D scattering curves.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "curve_paths": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["curve_paths"],
                },
            },
            {
                "name": "fit_saxs_model",
                "description": "Run Auto-Guinier or analytical SAXS form-factor fitting (sphere, core_shell, cylinder, guinier_porod, beaucage, lamellar_bilayer_3slab).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "curve_path": {"type": "string"},
                        "model_name": {"type": "string", "default": "auto_guinier"},
                        "initial": {"type": "object"},
                    },
                    "required": ["curve_path"],
                },
            },
            {
                "name": "run_warped_mcr",
                "description": "Engine 4: Strain/swelling-decoupled differentiable phase unmixing across a series of 1D curves.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "curve_paths": {"type": "array", "items": {"type": "string"}},
                        "n_components": {"type": "integer", "default": 2},
                        "kinetic_model": {"type": "string"},
                    },
                    "required": ["curve_paths"],
                },
            },
            {
                "name": "run_coupled_saxs_waxs",
                "description": "Engine 3: Cross-scale coupled SAXS-WAXS co-refinement resolving Babinet ambiguity.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "saxs_path": {"type": "string"},
                        "waxs_path": {"type": "string"},
                        "n_cryst_peaks": {"type": "integer", "default": 2},
                    },
                    "required": ["saxs_path", "waxs_path"],
                },
            },
            {
                "name": "query_provenance_db",
                "description": "Query recent runs and statistics from the SQLite ProvenanceDB lineage catalog.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string"},
                        "limit": {"type": "integer", "default": 20},
                    },
                },
            },
            {
                "name": "fit_2d_stress_ellipse",
                "description": "Fit Debye-Scherrer Bragg ring ellipticity from a 2D frame to extract in-plane 2D strain tensor and differential biaxial stress.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "image_path": {"type": "string"},
                        "poni_path": {"type": "string"},
                        "mask_path": {"type": "string"},
                        "frame_index": {"type": "integer", "default": 0},
                        "q_target": {"type": "number"},
                        "q0_ref": {"type": "number"},
                    },
                    "required": ["image_path", "poni_path", "q_target"],
                },
            },
            {
                "name": "remap_giwaxs_qr_qz",
                "description": "Remap a 2D detector frame into GIWAXS (qr, qz) reciprocal space with explicit missing-wedge tracking.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "image_path": {"type": "string"},
                        "poni_path": {"type": "string"},
                        "mask_path": {"type": "string"},
                        "alpha_i_deg": {"type": "number", "default": 0.15},
                        "n_bins": {"type": "integer", "default": 180},
                        "pole_q": {"type": "number"},
                    },
                    "required": ["image_path", "poni_path"],
                },
            },
            {
                "name": "refine_waxs_anisotropic",
                "description": "Run structure-free Pawley/Le Bail full-pattern refinement with Stephens cubic anisotropic microstrain and size broadening.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "curve_path": {"type": "string"},
                        "a_init": {"type": "number", "default": 3.8917},
                        "d_init_nm": {"type": "number", "default": 12.0},
                        "anisotropic": {"type": "boolean", "default": True},
                        "wavelength_A": {"type": "number"},
                    },
                    "required": ["curve_path"],
                },
            },
            {
                "name": "run_saxs_mcmc",
                "description": "Sample posterior credible intervals for a 1D SAXS model using Goodman-Weare affine-invariant MCMC.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "curve_path": {"type": "string"},
                        "model_name": {"type": "string", "default": "sphere"},
                        "n_walkers": {"type": "integer", "default": 16},
                        "n_steps": {"type": "integer", "default": 160},
                        "burn_in": {"type": "integer", "default": 50},
                    },
                    "required": ["curve_path"],
                },
            },
            {
                "name": "generate_experiment_report",
                "description": "Generate a self-contained HTML5, LaTeX booktabs, or Markdown report from session metrics and ProvenanceDB.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "output_path": {"type": "string"},
                        "format": {"type": "string", "default": "html"},
                        "title": {"type": "string", "default": "SynXS 2.1 Experiment Report"},
                        "sample_name": {"type": "string", "default": "Sample"},
                        "summary_metrics": {"type": "object"},
                    },
                    "required": ["output_path"],
                },
            },
            {
                "name": "run_scale_space_mcr",
                "description": "Run scale-space (shift + Fourier broadening) differentiable MCR-ODE blind separation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "curve_paths": {"type": "array", "items": {"type": "string"}},
                        "n_components": {"type": "integer", "default": 2},
                        "enable_broadening": {"type": "boolean", "default": True},
                        "kinetic_network": {"type": "string"},
                        "hard_kinetics": {"type": "boolean", "default": False},
                    },
                    "required": ["curve_paths"],
                },
            },
            {
                "name": "decouple_harmonic_stress",
                "description": "Jointly decompose multi-ring azimuthal Bragg peak positions into m=0 isotropic strain, m=1 sample wobble, and m=2 XEC-anisotropic biaxial stress.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "image_path": {"type": "string"},
                        "poni_path": {"type": "string"},
                        "mask_path": {"type": "string"},
                        "frame_index": {"type": "integer", "default": 0},
                        "ring_targets": {"type": "array", "items": {"type": "number"}},
                    },
                    "required": ["image_path", "poni_path", "ring_targets"],
                },
            },
            {
                "name": "gpu_batch_integrate",
                "description": "Run CUDA sparse-CSR batched azimuthal integration matching pyFAI with optional GPU radial zinger filtering.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "image_paths": {"type": "array", "items": {"type": "string"}},
                        "poni_path": {"type": "string"},
                        "mask_path": {"type": "string"},
                        "npt": {"type": "integer", "default": 260},
                        "backend": {"type": "string", "enum": ["auto", "cuda", "igpu", "cpu"], "default": "auto"},
                        "enable_gpu_zinger": {"type": "boolean", "default": True},
                    },
                    "required": ["image_paths", "poni_path"],
                },
            },
            {
                "name": "run_dual_scale_mcr",
                "description": "Run dual-scale (linear-q Scherrer size + log-q microstrain) amorphous+crystalline blind unmixing with per-frame baseline.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "curve_paths": {"type": "array", "items": {"type": "string"}},
                        "n_cryst_components": {"type": "integer", "default": 1},
                        "include_amorphous_halo": {"type": "boolean", "default": True},
                    },
                    "required": ["curve_paths"],
                },
            },
            {
                "name": "gpu_invram_physics_stream",
                "description": "Execute zero-copy GPU in-VRAM 2D->SAXS Guinier/Porod or 2D->WAXS multi-ring harmonic stress + Herman f_H streaming inversion.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "image_paths": {"type": "array", "items": {"type": "string"}},
                        "poni_path": {"type": "string"},
                        "mask_path": {"type": "string"},
                        "mode": {"type": "string", "enum": ["saxs", "waxs-stress"], "default": "saxs"},
                        "ring_targets": {"type": "array", "items": {"type": "number"}},
                    },
                    "required": ["image_paths", "poni_path"],
                },
            },
            {
                "name": "probe_hardware_backends",
                "description": "Probe available compute tiers: CUDA dGPU, OpenCL unified-memory iGPU, Intel XPU, Apple MPS, and Numba SIMD CPU.",
                "inputSchema": {"type": "object", "properties": {}},
            },
        ]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        if name not in self._handlers:
            raise KeyError(f"Unknown SynXS2 tool '{name}'. Available: {sorted(self._handlers.keys())}")
        result = self._handlers[name](dict(arguments or {}))
        return _json_safe(result)

    # ---------- Tool Handlers ----------
    def _tool_audit_recipe(self, args: dict[str, Any]) -> dict[str, Any]:
        return audit_recipe(args["recipe"])

    def _tool_inspect_hdf5(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"path": args["path"], "datasets": list_hdf5_datasets(args["path"])}

    def _tool_reduce_frame(self, args: dict[str, Any]) -> dict[str, Any]:
        audit = audit_recipe({
            "task": "quantitative_saxs",
            "poni_path": args["poni_path"],
            "clip_negative": args.get("clip_negative", False),
            "error_model": "poisson",
        })
        if not audit["passed"]:
            return {"status": "blocked_by_guardrail", "audit": audit}
        img, meta = read_2d_image(args["image_path"], frame_index=int(args.get("frame_index", 0)))
        ai = load_geometry(args["poni_path"])
        mask = load_mask(args.get("mask_path")) if args.get("mask_path") else None
        cfg = ReductionConfig(
            poni_path=args["poni_path"],
            mask_path=args.get("mask_path"),
            npt=int(args.get("npt", 500)),
            clip_negative=bool(args.get("clip_negative", False)),
        )
        if args.get("dynamic_zinger_mask", False):
            dres = apply_dynamic_zinger_mask(img, ai, cfg, static_mask=mask, source_name=meta["source_name"])
            res = dres.result_clean
            n_out = dres.n_outlier_pixels
        else:
            res = integrate_frame(img, ai, cfg, mask=mask, source_name=meta["source_name"])
            n_out = 0
        if args.get("prop_geom_cov", False):
            gres = propagate_geometry_covariance(ai, img.shape, res.q, GeometryUncertainty(), mask=mask, unit=cfg.unit)
            res.sigma_q = gres.sigma_q_tot
        if args.get("output_dat"):
            export_dat(args["output_dat"], res.q, res.intensity, res.sigma_i, res.sigma_q, res.metadata)
        return {
            "status": "ok",
            "source_name": meta["source_name"],
            "n_bins": int(res.q.size),
            "q_min": float(res.q.min()),
            "q_max": float(res.q.max()),
            "mask_status": res.metadata["mask_status"],
            "dynamic_outliers_masked": n_out,
            "audit_score": audit["score"],
            "output_dat": args.get("output_dat"),
        }

    def _tool_calibrate_resolution(self, args: dict[str, Any]) -> dict[str, Any]:
        q, I, si, _, _ = read_1d_curve(args["curve_path"])
        cal = calibrate_empirical_resolution(
            q, I, args["calibrant_q_list"], sigma_i=si, half_window=float(args.get("half_window", 0.12))
        )
        return {
            "u": cal.u,
            "v": cal.v,
            "w": cal.w,
            "mean_eta": cal.mean_eta,
            "n_peaks_used": int(cal.peaks_q.size),
            "peaks_q": cal.peaks_q,
            "peaks_fwhm": cal.peaks_fwhm,
            "peaks_r2": cal.peaks_r2,
        }

    def _tool_bayesian_bg(self, args: dict[str, Any]) -> dict[str, Any]:
        q, Is, ss, _, _ = read_1d_curve(args["sample_path"])
        qb, Ib, sb, _, _ = read_1d_curve(args["solvent_path"])
        res = SelfCalibratingBayesianBG().fit_subtract(
            q, Is, ss, np.interp(q, qb, Ib), np.interp(q, qb, sb) if sb is not None else None
        )
        if args.get("output_dat"):
            export_dat(args["output_dat"], res.q, res.I_net, res.sigma_net, metadata={"alpha_solv": float(res.alpha_solv[0]), "clip_negative": False})
        return {
            "alpha_solv": float(res.alpha_solv[0]),
            "sigma_alpha_solv": float(res.sigma_alpha_solv[0]),
            "device": res.device,
            "output_dat": args.get("output_dat"),
        }

    def _tool_frame_qc(self, args: dict[str, Any]) -> dict[str, Any]:
        paths = args["curve_paths"]
        curves = [read_1d_curve(p) for p in paths]
        q0 = curves[0][0]
        Y = np.vstack([np.interp(q0, c[0], c[1]) for c in curves])
        names = [os.path.basename(p) for p in paths]
        rep = FrameQualityController().analyze(q0, Y, frame_names=names)
        return rep.to_dict()

    def _tool_fit_saxs_model(self, args: dict[str, Any]) -> dict[str, Any]:
        q, I, si, _, _ = read_1d_curve(args["curve_path"])
        mname = args.get("model_name", "auto_guinier")
        if mname == "auto_guinier":
            return auto_guinier(q, I, si).to_dict()
        res = SAXSModelFitter(mname).fit(q, I, si, initial=args.get("initial"))
        return res.to_dict()

    def _tool_warped_mcr(self, args: dict[str, Any]) -> dict[str, Any]:
        paths = args["curve_paths"]
        curves = [read_1d_curve(p) for p in paths]
        q0 = curves[0][0]
        Y = np.vstack([np.interp(q0, c[0], c[1]) for c in curves])
        eng = WarpedDifferentiableMCR(
            n_components=int(args.get("n_components", 2)),
            kinetic_model=args.get("kinetic_model"),
        )
        res = eng.fit(q0, Y)
        return {
            "r2": res.r2,
            "chi2_red": res.chi2_red,
            "device": res.device,
            "concentrations_C": res.concentrations_C,
            "strain_eps": res.strain_eps,
            "kinetic_params": res.kinetic_params,
        }

    def _tool_coupled(self, args: dict[str, Any]) -> dict[str, Any]:
        qs, Is, ss, _, _ = read_1d_curve(args["saxs_path"])
        qw, Iw, sw, _, _ = read_1d_curve(args["waxs_path"])
        res = coupled_saxs_waxs_refinement(
            qs, Is, qw, Iw, saxs_sigma=ss, waxs_sigma=sw, n_cryst_peaks=int(args.get("n_cryst_peaks", 2))
        )
        return {
            "L_long_period": res["L_long_period"],
            "L_c": res["L_c"],
            "L_a": res["L_a"],
            "phi_c_saxs": res["phi_c_saxs"],
            "Xc_waxs": res["Xc_waxs"],
            "Xc_waxs_err": res["Xc_waxs_err"],
            "phi_stacks": res["phi_stacks"],
            "phi_stacks_err": res["phi_stacks_err"],
            "babinet_status": res["babinet_status"],
            "consistency_holds": res["consistency_holds"],
        }

    def _tool_query_db(self, args: dict[str, Any]) -> dict[str, Any]:
        if self._db is None:
            return {"status": "no_db_configured", "runs": []}
        return {
            "stats": self._db.stats(),
            "runs": self._db.list_runs(task=args.get("task"), limit=int(args.get("limit", 20))),
        }

    def _tool_fit_2d_stress(self, args: dict[str, Any]) -> dict[str, Any]:
        img, _ = read_2d_image(args["image_path"], frame_index=int(args.get("frame_index", 0)))
        ai = load_geometry(args["poni_path"])
        mask = load_mask(args["mask_path"]) if args.get("mask_path") else None
        qt = float(args["q_target"])
        cake = integrate_cake_2d(img, ai, npt_rad=240, npt_azim=180, mask=mask, radial_range=(max(0.1, qt - 0.3), qt + 0.3))
        res = fit_2d_ring_strain_ellipse(cake, q_target=qt, q0_ref=args.get("q0_ref"))
        return res.to_dict()

    def _tool_giwaxs_remap(self, args: dict[str, Any]) -> dict[str, Any]:
        img, _ = read_2d_image(args["image_path"], frame_index=int(args.get("frame_index", 0)))
        ai = load_geometry(args["poni_path"])
        mask = load_mask(args["mask_path"]) if args.get("mask_path") else None
        n_b = int(args.get("n_bins", 180))
        rmap = remap_to_qr_qz(img, ai, alpha_i_deg=float(args.get("alpha_i_deg", 0.15)), mask=mask, n_qr=n_b, n_qz=n_b)
        out = rmap.to_dict()
        if args.get("pole_q") is not None:
            pf = extract_pole_figure_cut(rmap, q_center=float(args["pole_q"]))
            out["pole_hermans_fH"] = float(pf["hermans_fH"])
        return out

    def _tool_waxs_refine(self, args: dict[str, Any]) -> dict[str, Any]:
        x, y, s, _, _ = read_1d_curve(args["curve_path"])
        wl = args.get("wavelength_A")
        q = (4.0 * np.pi / float(wl)) * np.sin(np.radians(x) / 2.0) if (wl and float(np.max(x)) > 12.0) else x
        ref = PawleyProfileRefiner(anisotropic=bool(args.get("anisotropic", True)))
        res = ref.refine(q, y, s, a_init=float(args.get("a_init", 3.8917)), d_init_nm=float(args.get("d_init_nm", 12.0)))
        return res.to_dict()

    def _tool_saxs_mcmc(self, args: dict[str, Any]) -> dict[str, Any]:
        q, I, s, _, _ = read_1d_curve(args["curve_path"])
        fitter = SAXSModelFitter(args.get("model_name", "sphere"))
        fit0 = fitter.fit(q, I, s)
        pnames = list(fit0.params.keys())
        p0 = np.array([fit0.params[k] for k in pnames], dtype=np.float64)
        sig = s if s is not None else np.full_like(I, max(float(np.std(I)) * 0.02, 1e-6))
        bounds = [(max(v * 0.2, 1e-12) if v > 0 else v - max(abs(v), 1.0), v * 2.5 if v > 0 else v + max(abs(v), 1.0)) for v in p0]

        def _lp(theta: np.ndarray) -> float:
            kw = {nm: float(theta[i]) for i, nm in enumerate(pnames)}
            try:
                ym = fitter.model_fn(q, **kw)
                return -0.5 * float(np.sum(((ym - I) / sig) ** 2))
            except Exception:
                return -np.inf

        res = run_affine_invariant_mcmc(
            _lp, p0, pnames, bounds=bounds,
            n_walkers=int(args.get("n_walkers", 16)),
            n_steps=int(args.get("n_steps", 160)),
            burn_in=int(args.get("burn_in", 50)),
        )
        return res.to_dict()

    def _tool_generate_report(self, args: dict[str, Any]) -> dict[str, Any]:
        fmt = str(args.get("format", "html")).lower()
        out_p = args["output_path"]
        data = ExperimentReportData(
            title=args.get("title", "SynXS 2.1 Experiment Report"),
            sample_name=args.get("sample_name", "Sample"),
            summary_metrics=args.get("summary_metrics") or {},
        )
        rb = ReportBuilder(data, provenance_db=self._db)
        if fmt == "html":
            rb.write_html(out_p)
        elif fmt == "tex":
            rb.write_latex(out_p)
        else:
            rb.write_markdown(out_p)
        return {"status": "ok", "output_path": out_p, "format": fmt}

    def _tool_scale_space_mcr(self, args: dict[str, Any]) -> dict[str, Any]:
        curves = [read_1d_curve(p) for p in args["curve_paths"]]
        q0 = curves[0][0]
        Y = np.vstack([np.interp(q0, c[0], c[1]) for c in curves])
        eng = ScaleSpaceWarpedMCR(
            n_components=int(args.get("n_components", 2)),
            enable_broadening=bool(args.get("enable_broadening", True)),
            kinetic_network=args.get("kinetic_network"),
            hard_kinetics=bool(args.get("hard_kinetics", False)),
        )
        return eng.fit(q0, Y).to_dict()

    def _tool_harmonic_stress(self, args: dict[str, Any]) -> dict[str, Any]:
        img, _ = read_2d_image(args["image_path"], frame_index=int(args.get("frame_index", 0)))
        ai = load_geometry(args["poni_path"])
        mask = load_mask(args["mask_path"]) if args.get("mask_path") else None
        targets = [float(x) for x in args["ring_targets"]]
        cake = integrate_cake_2d(
            img, ai, npt_rad=320, npt_azim=180, mask=mask,
            radial_range=(max(0.1, min(targets) - 0.3), max(targets) + 0.3),
        )
        res = decouple_harmonic_wobble_and_stress(
            cake, ring_targets=targets, dist_m=float(ai.dist), wavelength_A=float(ai.wavelength) * 1e10
        )
        return res.to_dict()

    def _tool_gpu_batch_integrate(self, args: dict[str, Any]) -> dict[str, Any]:
        paths = args["image_paths"]
        imgs = np.stack([read_2d_image(p)[0] for p in paths], axis=0)
        ai = load_geometry(args["poni_path"])
        mask = load_mask(args["mask_path"]) if args.get("mask_path") else None
        integ = AdaptiveCSRIntegrator(
            ai, imgs.shape[1:], backend=str(args.get("backend", "auto")), mode="1d",
            npt=int(args.get("npt", 260)), static_mask=mask,
        )
        bres = integ.integrate_batch(imgs, enable_gpu_zinger=bool(args.get("enable_gpu_zinger", True)))
        return {
            "status": "ok",
            "backend": integ.backend_name,
            "device": bres.device,
            "n_frames": bres.n_frames,
            "n_bins": int(bres.q.size),
            "total_zingers": int(np.sum(bres.n_zingers)),
        }

    def _tool_probe_hardware(self, _args: dict[str, Any]) -> dict[str, Any]:
        return probe_hardware_tiers()

    def _tool_dual_scale_mcr(self, args: dict[str, Any]) -> dict[str, Any]:
        curves = [read_1d_curve(p) for p in args["curve_paths"]]
        q0 = curves[0][0]
        Y = np.vstack([np.interp(q0, c[0], c[1]) for c in curves])
        eng = DualScalePhysicalMCR(
            n_cryst_components=int(args.get("n_cryst_components", 1)),
            include_amorphous_halo=bool(args.get("include_amorphous_halo", True)),
        )
        return eng.fit(q0, Y).to_dict()

    def _tool_gpu_invram_stream(self, args: dict[str, Any]) -> dict[str, Any]:
        paths = args["image_paths"]
        imgs = np.stack([read_2d_image(p)[0] for p in paths], axis=0)
        ai = load_geometry(args["poni_path"])
        mask = load_mask(args["mask_path"]) if args.get("mask_path") else None
        mode = str(args.get("mode", "saxs"))
        if mode == "saxs":
            csr1d = TorchCSRIntegrator(ai, imgs.shape[1:], npt=260, static_mask=mask)
            return GPUInVRAMPhysicsStreamer(csr_1d=csr1d).stream_saxs_batch(imgs).to_dict()
        targets = [float(x) for x in args["ring_targets"]]
        rr = (max(0.1, min(targets) - 0.3), max(targets) + 0.3)
        c2d = TorchCake2DIntegrator(ai, imgs.shape[1:], npt_rad=320, npt_azim=180, radial_range=rr, static_mask=mask)
        return GPUInVRAMPhysicsStreamer(cake_2d=c2d).stream_waxs_2d_stress_batch(imgs, ring_targets=targets).to_dict()

    def _tool_fit_2d_stress(self, args: dict[str, Any]) -> dict[str, Any]:
        img, _ = read_2d_image(args["image_path"], frame_index=int(args.get("frame_index", 0)))
        ai = load_geometry(args["poni_path"])
        mask = load_mask(args["mask_path"]) if args.get("mask_path") else None
        qt = float(args["q_target"])
        cake = integrate_cake_2d(img, ai, npt_rad=240, npt_azim=180, mask=mask, radial_range=(max(0.1, qt - 0.3), qt + 0.3))
        res = fit_2d_ring_strain_ellipse(cake, q_target=qt, q0_ref=args.get("q0_ref"))
        return res.to_dict()

    def _tool_giwaxs_remap(self, args: dict[str, Any]) -> dict[str, Any]:
        img, _ = read_2d_image(args["image_path"], frame_index=int(args.get("frame_index", 0)))
        ai = load_geometry(args["poni_path"])
        mask = load_mask(args["mask_path"]) if args.get("mask_path") else None
        n_b = int(args.get("n_bins", 180))
        rmap = remap_to_qr_qz(img, ai, alpha_i_deg=float(args.get("alpha_i_deg", 0.15)), mask=mask, n_qr=n_b, n_qz=n_b)
        out = rmap.to_dict()
        if args.get("pole_q") is not None:
            pf = extract_pole_figure_cut(rmap, q_center=float(args["pole_q"]))
            out["pole_hermans_fH"] = float(pf["hermans_fH"])
        return out

    def _tool_waxs_refine(self, args: dict[str, Any]) -> dict[str, Any]:
        x, y, s, _, _ = read_1d_curve(args["curve_path"])
        wl = args.get("wavelength_A")
        q = (4.0 * np.pi / float(wl)) * np.sin(np.radians(x) / 2.0) if (wl and float(np.max(x)) > 12.0) else x
        ref = PawleyProfileRefiner(anisotropic=bool(args.get("anisotropic", True)))
        res = ref.refine(q, y, s, a_init=float(args.get("a_init", 3.8917)), d_init_nm=float(args.get("d_init_nm", 12.0)))
        return res.to_dict()

    def _tool_saxs_mcmc(self, args: dict[str, Any]) -> dict[str, Any]:
        q, I, s, _, _ = read_1d_curve(args["curve_path"])
        fitter = SAXSModelFitter(args.get("model_name", "sphere"))
        fit0 = fitter.fit(q, I, s)
        pnames = list(fit0.params.keys())
        p0 = np.array([fit0.params[k] for k in pnames], dtype=np.float64)
        sig = s if s is not None else np.full_like(I, max(float(np.std(I)) * 0.02, 1e-6))
        bounds = [(max(v * 0.2, 1e-12) if v > 0 else v - max(abs(v), 1.0), v * 2.5 if v > 0 else v + max(abs(v), 1.0)) for v in p0]

        def _lp(theta: np.ndarray) -> float:
            kw = {nm: float(theta[i]) for i, nm in enumerate(pnames)}
            try:
                ym = fitter.model_fn(q, **kw)
                return -0.5 * float(np.sum(((ym - I) / sig) ** 2))
            except Exception:
                return -np.inf

        res = run_affine_invariant_mcmc(
            _lp, p0, pnames, bounds=bounds,
            n_walkers=int(args.get("n_walkers", 16)),
            n_steps=int(args.get("n_steps", 160)),
            burn_in=int(args.get("burn_in", 50)),
        )
        return res.to_dict()

    def _tool_generate_report(self, args: dict[str, Any]) -> dict[str, Any]:
        fmt = str(args.get("format", "html")).lower()
        out_p = args["output_path"]
        data = ExperimentReportData(
            title=args.get("title", "SynXS 2.1 Experiment Report"),
            sample_name=args.get("sample_name", "Sample"),
            summary_metrics=args.get("summary_metrics") or {},
        )
        rb = ReportBuilder(data, provenance_db=self._db)
        if fmt == "html":
            rb.write_html(out_p)
        elif fmt == "tex":
            rb.write_latex(out_p)
        else:
            rb.write_markdown(out_p)
        return {"status": "ok", "output_path": out_p, "format": fmt}


class MCPStdioServer:
    """Minimal Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, api: SynXSAgentAPI | None = None) -> None:
        self.api = api or SynXSAgentAPI()

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Process a single JSON-RPC 2.0 request dict and return response dict."""
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        try:
            if method == "initialize":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": self.PROTOCOL_VERSION,
                        "serverInfo": {"name": "synxs2-mcp", "version": __version__},
                        "capabilities": {"tools": {}},
                    },
                }
            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": self.api.tool_definitions()},
                }
            if method == "tools/call":
                name = params["name"]
                args = params.get("arguments") or {}
                out = self.api.call_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                        "structuredContent": out,
                        "isError": False,
                    },
                }
            if method == "notifications/initialized":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def serve_stdio(self) -> None:
        """Run line-delimited JSON-RPC 2.0 loop on stdin/stdout."""
        for line in sys.stdin:
            s = line.strip()
            if not s:
                continue
            try:
                req = json.loads(s)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            else:
                resp = self.handle_request(req)
            if req_id := resp.get("id") if isinstance(resp, dict) else None:
                _ = req_id
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
