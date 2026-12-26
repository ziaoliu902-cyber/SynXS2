# -*- coding: utf-8 -*-
"""
Declarative Physics-Audited Workflow DAG Runner (`WorkflowRunner`).

Executes machine-readable JSON recipes end-to-end across all SynXS 2.1 engines:
    audit -> reduce (optional dynamic zinger mask & Engine 2 sigma_q)
          -> bayesian_bg (Engine 1)
          -> frame_qc (Hybrid Physics + PyTorch Autoencoder)
          -> saxs_modeling / warped_mcr (Engine 4) / coupled (Engine 3)
          -> fair_export (.dat / NXcanSAS / sasCIF / Python script)
          -> provenance_db (SQLite lineage logging)

Aborts automatically if the Pauw (2017) physics guardrail check reports hard errors
unless `allow_override=True` is explicitly supplied.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import numpy as np

from ..background import FrameQualityController, SelfCalibratingBayesianBG
from ..coupled import coupled_saxs_waxs_refinement
from ..io import (
    ProvenanceDB,
    export_dat,
    export_nxcansas,
    export_nxcansas_stack,
    export_reproducible_script,
    export_sascif,
    load_geometry,
    load_mask,
    read_1d_curve,
    read_2d_image,
    read_2d_stack,
)
from ..reduction import (
    GeometryUncertainty,
    ReductionConfig,
    apply_dynamic_zinger_mask,
    integrate_frame,
    propagate_geometry_covariance,
)
from ..saxs_models import SAXSModelFitter, auto_guinier, bayesian_indirect_fourier_transform
from ..unmixing import WarpedDifferentiableMCR
from .physics_audit import audit_recipe


class WorkflowRunner:
    """Declarative JSON recipe executor with mandatory physics guardrail gate."""

    def __init__(self, provenance_db: ProvenanceDB | None = None) -> None:
        self.db = provenance_db

    def run(self, recipe: dict[str, Any], allow_override: bool = False) -> dict[str, Any]:
        """Run a declarative SynXS 2.1 workflow recipe and return structured results."""
        started = datetime.now(timezone.utc).isoformat()
        audit = audit_recipe(recipe)
        if not audit["passed"] and not allow_override:
            return {
                "status": "blocked_by_guardrail",
                "started_utc": started,
                "audit": audit,
                "steps": [],
            }

        steps_log: list[dict[str, Any]] = []
        out_prefix = recipe.get("output_prefix")
        primary_res = None
        series_q = None
        series_I = None
        series_sig = None

        # Step 1: Reduction (single frame or stack)
        if recipe.get("image_path") and recipe.get("poni_path"):
            ai = load_geometry(recipe["poni_path"])
            mask = load_mask(recipe.get("mask_path")) if recipe.get("mask_path") else None
            cfg = ReductionConfig(
                poni_path=recipe["poni_path"],
                mask_path=recipe.get("mask_path"),
                npt=int(recipe.get("npt", 500)),
                unit=recipe.get("unit", "q_A^-1"),
                radial_range=tuple(recipe["radial_range"]) if recipe.get("radial_range") else None,
                polarization_factor=recipe.get("polarization_factor", 0.95),
                correct_solid_angle=bool(recipe.get("correct_solid_angle", True)),
                error_model=recipe.get("error_model", "poisson"),
                monitor_counts=float(recipe.get("monitor_counts", 1.0)),
                transmission=float(recipe.get("transmission", 1.0)),
                exposure_time=float(recipe.get("exposure_time", 1.0)),
                thickness=float(recipe.get("thickness", 1.0)),
                absolute_scale=float(recipe.get("absolute_scale", 1.0)),
                clip_negative=bool(recipe.get("clip_negative", False)),
                strict_mask=bool(recipe.get("strict_mask", False)),
            )

            img_path = recipe["image_path"]
            if recipe.get("stack_mode", False):
                frames, names, _ = read_2d_stack(img_path, indices=recipe.get("frame_indices"))
                curves, sigs = [], []
                total_outliers = 0
                for arr, nm in zip(frames, names):
                    if recipe.get("dynamic_zinger_mask", False):
                        dres = apply_dynamic_zinger_mask(
                            arr, ai, cfg, static_mask=mask, source_name=nm,
                            sigma_thresh=float(recipe.get("dynamic_sigma_thresh", 5.5)),
                        )
                        r = dres.result_clean
                        total_outliers += dres.n_outlier_pixels
                    else:
                        r = integrate_frame(arr, ai, cfg, mask=mask, source_name=nm)
                    curves.append(r.intensity)
                    sigs.append(r.sigma_i if r.sigma_i is not None else np.zeros_like(r.intensity))
                    primary_res = r
                series_q = primary_res.q
                series_I = np.vstack(curves)
                series_sig = np.vstack(sigs)
                steps_log.append({
                    "step": "reduce_stack",
                    "n_frames": len(frames),
                    "mask_status": primary_res.metadata["mask_status"],
                    "dynamic_outliers": total_outliers,
                })
            else:
                arr, meta = read_2d_image(
                    img_path,
                    dataset_path=recipe.get("dataset_path"),
                    frame_index=int(recipe.get("frame_index", 0)),
                )
                if recipe.get("dynamic_zinger_mask", False):
                    dres = apply_dynamic_zinger_mask(
                        arr, ai, cfg, static_mask=mask, source_name=meta["source_name"],
                        sigma_thresh=float(recipe.get("dynamic_sigma_thresh", 5.5)),
                    )
                    primary_res = dres.result_clean
                    n_out = dres.n_outlier_pixels
                else:
                    primary_res = integrate_frame(arr, ai, cfg, mask=mask, source_name=meta["source_name"])
                    n_out = 0
                if recipe.get("prop_geom_cov", False):
                    gres = propagate_geometry_covariance(
                        ai, arr.shape, primary_res.q, GeometryUncertainty(), mask=mask, unit=cfg.unit
                    )
                    primary_res.sigma_q = gres.sigma_q_tot
                    primary_res.metadata["geometry_cov_propagated"] = True
                series_q = primary_res.q
                series_I = primary_res.intensity[None, :]
                series_sig = (primary_res.sigma_i[None, :] if primary_res.sigma_i is not None else None)
                steps_log.append({
                    "step": "reduce_frame",
                    "source": meta["source_name"],
                    "mask_status": primary_res.metadata["mask_status"],
                    "dynamic_outliers": n_out,
                    "sigma_q_propagated": bool(primary_res.sigma_q is not None),
                })

        # Step 2: Optional 1D curve input
        if primary_res is None and recipe.get("curve_1d_path"):
            q, I, si, sq, hdr = read_1d_curve(recipe["curve_1d_path"])
            from ..reduction import ReductionResult
            primary_res = ReductionResult(q=q, intensity=I, sigma_i=si, sigma_q=sq, metadata=hdr)
            series_q, series_I = q, I[None, :]
            series_sig = si[None, :] if si is not None else None
            steps_log.append({"step": "load_1d", "path": recipe["curve_1d_path"], "n_bins": int(q.size)})

        # Step 3: Optional Engine 1 Bayesian BG
        if recipe.get("bayesian_bg_enabled", False) and recipe.get("solvent_curve_path") and series_q is not None:
            qb, Ib, sb, _, _ = read_1d_curve(recipe["solvent_curve_path"])
            Ib_i = np.interp(series_q, qb, Ib)
            sb_i = np.interp(series_q, qb, sb) if sb is not None else None
            eng_bg = SelfCalibratingBayesianBG(
                high_q_range=tuple(recipe["high_q_range"]) if recipe.get("high_q_range") else None,
                device=recipe.get("device", "auto"),
            )
            bg_res = eng_bg.fit_subtract(series_q, series_I, series_sig, Ib_i, sb_i)
            series_I = bg_res.I_net if bg_res.I_net.ndim == 2 else bg_res.I_net[None, :]
            series_sig = bg_res.sigma_net if bg_res.sigma_net.ndim == 2 else bg_res.sigma_net[None, :]
            if primary_res is not None:
                primary_res.intensity = series_I[0]
                primary_res.sigma_i = series_sig[0]
                primary_res.metadata["bayesian_bg_alpha"] = float(bg_res.alpha_solv[0])
                primary_res.metadata["bayesian_bg_sigma_alpha"] = float(bg_res.sigma_alpha_solv[0])
            steps_log.append({
                "step": "bayesian_bg",
                "alpha_mean": float(np.mean(bg_res.alpha_solv)),
                "alpha_std": float(np.std(bg_res.alpha_solv)),
            })

        # Step 4: Optional Frame QC
        if recipe.get("run_frame_qc", False) and series_I is not None and series_I.shape[0] >= 4:
            qc = FrameQualityController(device=recipe.get("device", "auto")).analyze(series_q, series_I, series_sig)
            steps_log.append({
                "step": "frame_qc",
                "n_total": qc.n_total,
                "n_flagged": qc.n_flagged,
                "tag_counts": qc.tag_counts,
            })

        # Step 5: Optional SAXS Modeling
        if recipe.get("run_auto_guinier", False) and primary_res is not None:
            g = auto_guinier(primary_res.q, primary_res.intensity, primary_res.sigma_i)
            steps_log.append({"step": "auto_guinier", **g.to_dict()})

        if recipe.get("run_bift", False) and primary_res is not None:
            b = bayesian_indirect_fourier_transform(primary_res.q, primary_res.intensity, primary_res.sigma_i)
            steps_log.append({"step": "bift", **b.to_dict()})

        if recipe.get("saxs_model_name") and primary_res is not None:
            fitter = SAXSModelFitter(recipe["saxs_model_name"])
            mres = fitter.fit(
                primary_res.q,
                primary_res.intensity,
                primary_res.sigma_i,
                initial=recipe.get("saxs_model_initial"),
                bounds=recipe.get("saxs_model_bounds"),
            )
            steps_log.append({"step": "saxs_model_fit", **mres.to_dict()})

        # Step 6: Optional Engine 4 Warped MCR
        if recipe.get("run_warped_mcr", False) and series_I is not None and series_I.shape[0] >= 2:
            eng_m = WarpedDifferentiableMCR(
                n_components=int(recipe.get("n_components", 2)),
                kinetic_model=recipe.get("kinetic_model"),
                device=recipe.get("device", "auto"),
            )
            wres = eng_m.fit(series_q, series_I, series_sig)
            steps_log.append({
                "step": "warped_mcr",
                "r2": wres.r2,
                "chi2_red": wres.chi2_red,
                "device": wres.device,
                "kinetic_params": {k: float(v) for k, v in (wres.kinetic_params or {}).items() if isinstance(v, (int, float))},
            })

        # Step 7: Optional Engine 3 Coupled SAXS-WAXS
        if recipe.get("coupled_saxs_path") and recipe.get("coupled_waxs_path"):
            qs, Is, ss, _, _ = read_1d_curve(recipe["coupled_saxs_path"])
            qw, Iw, sw, _, _ = read_1d_curve(recipe["coupled_waxs_path"])
            cres = coupled_saxs_waxs_refinement(qs, Is, qw, Iw, saxs_sigma=ss, waxs_sigma=sw)
            steps_log.append({
                "step": "coupled_saxs_waxs",
                "L_long_period": cres["L_long_period"],
                "Xc_waxs": cres["Xc_waxs"],
                "phi_c_saxs": cres["phi_c_saxs"],
                "phi_stacks": cres["phi_stacks"],
                "babinet_status": cres["babinet_status"],
            })

        # Step 8: Optional FAIR exports
        artifacts: list[tuple[str, str]] = []
        if out_prefix and primary_res is not None:
            formats = recipe.get("export_formats", ["dat"])
            if "dat" in formats:
                p = export_dat(out_prefix + ".dat", primary_res.q, primary_res.intensity, primary_res.sigma_i, primary_res.sigma_q, primary_res.metadata)
                artifacts.append(("dat", p))
            if "nxcansas" in formats:
                if series_I is not None and series_I.shape[0] > 1:
                    p = export_nxcansas_stack(out_prefix + "_stack.h5", series_q, series_I, series_sig, metadata=primary_res.metadata)
                else:
                    p = export_nxcansas(out_prefix + ".h5", primary_res.q, primary_res.intensity, primary_res.sigma_i, primary_res.sigma_q, primary_res.metadata)
                artifacts.append(("nxcansas", p))
            if "sascif" in formats:
                p = export_sascif(out_prefix + ".sascif", primary_res.q, primary_res.intensity, primary_res.sigma_i, primary_res.sigma_q, primary_res.metadata)
                artifacts.append(("sascif", p))
            if "script" in formats:
                p = export_reproducible_script(out_prefix + "_reproduce.py", recipe)
                artifacts.append(("python_script", p))

        # Step 9: Optional SQLite ProvenanceDB recording
        run_id = None
        if self.db is not None:
            run_id = self.db.record_run(
                task=str(recipe.get("task", "workflow_dag")),
                params=recipe,
                summary={"steps": steps_log, "n_artifacts": len(artifacts)},
                source_path=recipe.get("image_path") or recipe.get("curve_1d_path"),
                poni_path=recipe.get("poni_path"),
                mask_status=primary_res.metadata.get("mask_status") if primary_res else None,
                clip_negative=bool(recipe.get("clip_negative", False)),
                guardrail_report=audit,
            )
            for atype, apath in artifacts:
                self.db.record_artifact(run_id, atype, apath)

        return {
            "status": "completed",
            "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "audit": audit,
            "steps": steps_log,
            "artifacts": [{"type": t, "path": p} for t, p in artifacts],
        }
