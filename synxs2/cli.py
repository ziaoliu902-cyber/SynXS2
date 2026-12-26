# -*- coding: utf-8 -*-
"""Unified command-line interface for SynXS 2.1 (`synxs2`)."""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("PYFAI_OPENCL", "False")

import numpy as np

from . import __version__
from .agent_api import MCPStdioServer, SynXSAgentAPI
from .background import FrameQualityController, SelfCalibratingBayesianBG
from .coupled import coupled_saxs_waxs_refinement
from .guardrails import WorkflowRunner, audit_recipe
from .io import (
    ProvenanceDB,
    export_dat,
    export_nxcansas,
    export_reproducible_script,
    export_sascif,
    load_geometry,
    load_mask,
    read_1d_curve,
    read_2d_image,
)
from .plugins import GLOBAL_PLUGIN_REGISTRY
from .reciprocal import (
    decouple_harmonic_wobble_and_stress,
    extract_pole_figure_cut,
    fit_2d_ring_strain_ellipse,
    remap_to_qr_qz,
)
from .reduction import (
    GeometryUncertainty,
    ReductionConfig,
    TorchCake2DIntegrator,
    TorchCSRIntegrator,
    apply_dynamic_zinger_mask,
    compute_hermans_orientation,
    decompose_azimuthal_harmonics,
    integrate_cake_2d,
    integrate_frame,
    probe_hardware_tiers,
    propagate_geometry_covariance,
)
from .reporting import ExperimentReportData, ReportBuilder
from .saxs_models import (
    SAXSModelFitter,
    auto_guinier,
    bayesian_indirect_fourier_transform,
    run_affine_invariant_mcmc,
)
from .streaming import (
    GPUInVRAMPhysicsStreamer,
    LiveStreamConfig,
    run_folder_stream_replay,
    run_gpu_batch_stream_replay,
)
from .unmixing import DualScalePhysicalMCR, ScaleSpaceWarpedMCR, WarpedDifferentiableMCR
from .waxs_models import PawleyProfileRefiner


def _cmd_reduce(args: argparse.Namespace) -> int:
    img, meta = read_2d_image(args.input, dataset_path=args.dataset, frame_index=args.frame)
    ai = load_geometry(args.poni)
    mask = load_mask(args.mask) if args.mask else None
    cfg = ReductionConfig(
        poni_path=args.poni,
        mask_path=args.mask,
        npt=args.npt,
        unit=args.unit,
        polarization_factor=args.polarization,
        correct_solid_angle=not args.no_solid_angle,
        monitor_counts=args.monitor,
        transmission=args.transmission,
        exposure_time=args.exposure,
        thickness=args.thickness,
        absolute_scale=args.abs_scale,
        clip_negative=args.clip_negative,
        strict_mask=args.strict_mask,
    )
    if args.dynamic_zinger:
        dres = apply_dynamic_zinger_mask(img, ai, cfg, static_mask=mask, source_name=meta["source_name"])
        res = dres.result_clean
    else:
        res = integrate_frame(img, ai, cfg, mask=mask, source_name=meta["source_name"])
    if args.prop_geom_cov:
        g_res = propagate_geometry_covariance(ai, img.shape, res.q, GeometryUncertainty(), mask=mask, unit=args.unit)
        res.sigma_q = g_res.sigma_q_tot
        res.metadata["geometry_cov_propagated"] = True

    export_dat(args.output + ".dat", res.q, res.intensity, res.sigma_i, res.sigma_q, res.metadata)
    if args.nxcansas:
        export_nxcansas(args.output + ".h5", res.q, res.intensity, res.sigma_i, res.sigma_q, res.metadata)
    if args.sascif:
        export_sascif(args.output + ".sascif", res.q, res.intensity, res.sigma_i, res.sigma_q, res.metadata)
    if args.export_script:
        recipe = {
            "image_path": args.input,
            "dataset_path": args.dataset,
            "frame_index": args.frame,
            "poni_path": args.poni,
            "mask_path": args.mask,
            "npt": args.npt,
            "unit": args.unit,
            "polarization_factor": args.polarization,
            "correct_solid_angle": not args.no_solid_angle,
            "monitor_counts": args.monitor,
            "transmission": args.transmission,
            "exposure_time": args.exposure,
            "thickness": args.thickness,
            "absolute_scale": args.abs_scale,
            "clip_negative": args.clip_negative,
            "strict_mask": args.strict_mask,
            "output_prefix": args.output,
        }
        export_reproducible_script(args.output + "_reproduce.py", recipe)
    print(f"Reduced {meta['source_name']} -> {args.output}.dat (mask_status={res.metadata['mask_status']})")
    return 0


def _cmd_bg(args: argparse.Namespace) -> int:
    q, I_raw, sig_raw, _, _ = read_1d_curve(args.sample)
    qb, I_solv, sig_solv, _, _ = read_1d_curve(args.solvent)
    eng = SelfCalibratingBayesianBG(device=args.device)
    res = eng.fit_subtract(q, I_raw, sig_raw, np.interp(q, qb, I_solv), np.interp(q, qb, sig_solv) if sig_solv is not None else None)
    export_dat(args.output, res.q, res.I_net, res.sigma_net, metadata={"alpha_solv": float(res.alpha_solv[0]), "clip_negative": False})
    print(f"Bayesian BG: alpha_solv={res.alpha_solv[0]:.4f} +/- {res.sigma_alpha_solv[0]:.4f} -> {args.output}")
    return 0


def _cmd_unmix(args: argparse.Namespace) -> int:
    curves = [read_1d_curve(p) for p in args.inputs]
    q = curves[0][0]
    Y = np.vstack([np.interp(q, c[0], c[1]) for c in curves])
    sig = np.vstack([np.interp(q, c[0], c[2]) for c in curves]) if all(c[2] is not None for c in curves) else None
    eng = WarpedDifferentiableMCR(n_components=args.components, kinetic_model=args.kinetics, device=args.device)
    res = eng.fit(q, Y, sig)
    out = {
        "r2": res.r2,
        "chi2_red": res.chi2_red,
        "device": res.device,
        "concentrations_C": res.concentrations_C.tolist(),
        "strain_eps": res.strain_eps.tolist(),
    }
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Warped MCR complete (device={res.device}, R2={res.r2:.5f}) -> {args.output}")
    return 0


def _cmd_coupled(args: argparse.Namespace) -> int:
    qs, Is, ss, _, _ = read_1d_curve(args.saxs)
    qw, Iw, sw, _, _ = read_1d_curve(args.waxs)
    res = coupled_saxs_waxs_refinement(qs, Is, qw, Iw, saxs_sigma=ss, waxs_sigma=sw, n_cryst_peaks=args.peaks)
    summary = {k: res[k] for k in ("L_long_period", "L_c", "L_a", "phi_c_saxs", "Xc_waxs", "Xc_waxs_err", "phi_stacks", "phi_stacks_err", "babinet_status", "consistency_holds", "within_tolerance", "combined_sigma", "phi_c_err")}
    print(json.dumps(summary, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    with open(args.recipe, "r", encoding="utf-8") as fh:
        report = audit_recipe(json.load(fh))
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


def _cmd_workflow(args: argparse.Namespace) -> int:
    with open(args.recipe, "r", encoding="utf-8") as fh:
        recipe = json.load(fh)
    db = ProvenanceDB(args.db) if args.db else None
    out = WorkflowRunner(provenance_db=db).run(recipe, allow_override=args.override)
    print(json.dumps(out, indent=2, default=str))
    return 0 if out["status"] == "completed" else 1


def _cmd_saxs_fit(args: argparse.Namespace) -> int:
    q, I, si, _, _ = read_1d_curve(args.input)
    if args.model == "auto_guinier":
        print(json.dumps(auto_guinier(q, I, si).to_dict(), indent=2))
    elif args.model == "bift":
        print(json.dumps(bayesian_indirect_fourier_transform(q, I, si).to_dict(), indent=2))
    else:
        print(json.dumps(SAXSModelFitter(args.model).fit(q, I, si).to_dict(), indent=2))
    return 0


def _cmd_qc(args: argparse.Namespace) -> int:
    curves = [read_1d_curve(p) for p in args.inputs]
    q0 = curves[0][0]
    Y = np.vstack([np.interp(q0, c[0], c[1]) for c in curves])
    names = [os.path.basename(p) for p in args.inputs]
    rep = FrameQualityController(device=args.device).analyze(q0, Y, frame_names=names)
    if args.output:
        rep.export_json(args.output)
    print(json.dumps({"n_total": rep.n_total, "n_flagged": rep.n_flagged, "tag_counts": rep.tag_counts}, indent=2))
    return 0


def _cmd_anisotropy(args: argparse.Namespace) -> int:
    img, _ = read_2d_image(args.input, frame_index=args.frame)
    ai = load_geometry(args.poni)
    mask = load_mask(args.mask) if args.mask else None
    cake = integrate_cake_2d(img, ai, npt_rad=args.npt_rad, npt_azim=args.npt_azim, mask=mask)
    aniso = decompose_azimuthal_harmonics(cake)
    out = {
        "global_anisotropy_index": aniso.global_anisotropy_index,
        "global_chi0_deg": aniso.global_chi0_deg,
        "is_anisotropic": aniso.is_anisotropic,
    }
    if args.q_min is not None and args.q_max is not None:
        h = compute_hermans_orientation(cake, (args.q_min, args.q_max))
        out["herman_f"] = h.herman_f
        out["herman_f_err"] = h.herman_f_err
    print(json.dumps(out, indent=2))
    return 0


def _cmd_provenance(args: argparse.Namespace) -> int:
    with ProvenanceDB(args.db) as db:
        if args.export:
            db.export_manifest_json(args.export)
            print(f"Exported manifest -> {args.export}")
        else:
            print(json.dumps({"stats": db.stats(), "recent_runs": db.list_runs(limit=args.limit)}, indent=2, default=str))
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    api = SynXSAgentAPI(provenance_db_path=args.db)
    MCPStdioServer(api).serve_stdio()
    return 0


def _cmd_stream_replay(args: argparse.Namespace) -> int:
    ai = load_geometry(args.poni)
    mask = load_mask(args.mask) if args.mask else None
    cfg = LiveStreamConfig(npt=args.npt, n_workers=args.workers, enable_zinger_filter=not args.no_zinger)
    rep = run_folder_stream_replay(args.folder, ai, static_mask=mask, config=cfg, max_frames=args.max_frames)
    out = rep.to_dict()
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_stress_2d(args: argparse.Namespace) -> int:
    img, _ = read_2d_image(args.input, frame_index=args.frame)
    ai = load_geometry(args.poni)
    mask = load_mask(args.mask) if args.mask else None
    rr = (max(0.1, args.q_target - 0.3), args.q_target + 0.3)
    cake = integrate_cake_2d(img, ai, npt_rad=args.npt_rad, npt_azim=args.npt_azim, mask=mask, radial_range=rr)
    res = fit_2d_ring_strain_ellipse(
        cake, q_target=args.q_target, q0_ref=args.q0_ref, youngs_modulus_gpa=args.E_gpa, poisson_ratio=args.nu
    )
    out = res.to_dict()
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_giwaxs_remap(args: argparse.Namespace) -> int:
    img, _ = read_2d_image(args.input, frame_index=args.frame)
    ai = load_geometry(args.poni)
    mask = load_mask(args.mask) if args.mask else None
    rmap = remap_to_qr_qz(img, ai, alpha_i_deg=args.alpha_i, mask=mask, n_qr=args.n_bins, n_qz=args.n_bins)
    out = rmap.to_dict()
    if args.pole_q is not None:
        pf = extract_pole_figure_cut(rmap, q_center=args.pole_q)
        out["pole_hermans_fH"] = round(float(pf["hermans_fH"]), 4)
    if args.output:
        np.savez_compressed(args.output, qr=rmap.qr, qz=rmap.qz, intensity=rmap.intensity, missing_wedge=rmap.missing_wedge_mask)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_waxs_refine(args: argparse.Namespace) -> int:
    x, y, s, _, _ = read_1d_curve(args.input)
    if float(np.max(x)) > 12.0 and args.wavelength is not None:
        q = (4.0 * np.pi / float(args.wavelength)) * np.sin(np.radians(x) / 2.0)
    else:
        q = x
    ref = PawleyProfileRefiner(lattice_system=args.system, centering=args.centering, anisotropic=not args.isotropic)
    res = ref.refine(q, y, s, a_init=args.a_init, d_init_nm=args.d_init)
    out = res.to_dict()
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_saxs_mcmc(args: argparse.Namespace) -> int:
    q, I, s, _, _ = read_1d_curve(args.input)
    fitter = SAXSModelFitter(args.model)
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

    mres = run_affine_invariant_mcmc(_lp, p0, pnames, bounds=bounds, n_walkers=args.walkers, n_steps=args.steps, burn_in=args.burn_in)
    out = mres.to_dict()
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    db = ProvenanceDB(args.db) if args.db else None
    data = ExperimentReportData(title=args.title, sample_name=args.sample, beamline=args.beamline)
    rb = ReportBuilder(data, provenance_db=db)
    if args.format == "html":
        rb.write_html(args.output)
    elif args.format == "tex":
        rb.write_latex(args.output)
    else:
        rb.write_markdown(args.output)
    if db is not None:
        db.close()
    print(f"Report written -> {args.output}")
    return 0


def _cmd_plugins(args: argparse.Namespace) -> int:
    if args.load:
        GLOBAL_PLUGIN_REGISTRY.load_plugin_file(args.load)
    print(json.dumps(GLOBAL_PLUGIN_REGISTRY.list_plugins(kind=args.kind), indent=2))
    return 0


def _cmd_unmix_scalespace(args: argparse.Namespace) -> int:
    curves = [read_1d_curve(p) for p in args.inputs]
    q = curves[0][0]
    Y = np.vstack([np.interp(q, c[0], c[1]) for c in curves])
    sig = np.vstack([np.interp(q, c[0], c[2]) for c in curves]) if all(c[2] is not None for c in curves) else None
    eng = ScaleSpaceWarpedMCR(
        n_components=args.components,
        enable_broadening=not args.no_broadening,
        kinetic_network=args.network,
        hard_kinetics=args.hard_kinetics,
        device=args.device,
    )
    res = eng.fit(q, Y, sig)
    out = res.to_dict()
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_stress_harmonic(args: argparse.Namespace) -> int:
    img, _ = read_2d_image(args.input, frame_index=args.frame)
    ai = load_geometry(args.poni)
    mask = load_mask(args.mask) if args.mask else None
    targets = [float(x) for x in args.rings]
    qmin = max(0.1, min(targets) - 0.3)
    qmax = max(targets) + 0.3
    cake = integrate_cake_2d(img, ai, npt_rad=args.npt_rad, npt_azim=args.npt_azim, mask=mask, radial_range=(qmin, qmax))
    res = decouple_harmonic_wobble_and_stress(
        cake,
        ring_targets=targets,
        dist_m=float(ai.dist),
        wavelength_A=float(ai.wavelength) * 1e10,
        youngs_modulus_gpa=args.E_gpa,
        poisson_ratio=args.nu,
        zener_anisotropy=args.zener,
    )
    out = res.to_dict()
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_gpu_stream_bench(args: argparse.Namespace) -> int:
    ai = load_geometry(args.poni)
    mask = load_mask(args.mask) if args.mask else None
    rep = run_gpu_batch_stream_replay(
        args.folder, ai, static_mask=mask, npt=args.npt, batch_size=args.batch_size,
        io_workers=args.io_workers, max_frames=args.max_frames, device=args.device,
        enable_gpu_zinger=not args.no_zinger, backend=args.backend,
    )
    out = {k: v for k, v in rep.items() if k not in ("q", "global_mean")}
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_hardware_probe(args: argparse.Namespace) -> int:
    out = probe_hardware_tiers()
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_unmix_dualscale(args: argparse.Namespace) -> int:
    curves = [read_1d_curve(p) for p in args.inputs]
    q = curves[0][0]
    Y = np.vstack([np.interp(q, c[0], c[1]) for c in curves])
    sig = np.vstack([np.interp(q, c[0], c[2]) if c[2] is not None else np.full_like(q, np.nan) for c in curves])
    if not np.all(np.isfinite(sig)):
        sig = None
    eng = DualScalePhysicalMCR(
        n_cryst_components=args.cryst_components,
        include_amorphous_halo=not args.no_halo,
        device=args.device,
    )
    res = eng.fit(q, Y, sig)
    out = res.to_dict()
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_gpu_invram_stream(args: argparse.Namespace) -> int:
    import glob as _glob
    ai = load_geometry(args.poni)
    mask = load_mask(args.mask) if args.mask else None
    if args.input:
        img0, meta0 = read_2d_image(args.input, frame_index=0)
        n_f = int(meta0.get("n_frames", 1))
        imgs = np.stack([read_2d_image(args.input, frame_index=i)[0] for i in range(n_f)], axis=0)
    elif args.folder:
        files = sorted(_glob.glob(os.path.join(args.folder, "*.tif")) + _glob.glob(os.path.join(args.folder, "*.tiff")) + _glob.glob(os.path.join(args.folder, "*.cbf")))
        files = files[: args.batch_size]
        imgs = np.stack([read_2d_image(fp)[0] for fp in files], axis=0)
    else:
        raise ValueError("Provide either --input or --folder.")
    if args.mode == "saxs":
        csr1d = TorchCSRIntegrator(ai, imgs.shape[1:], npt=args.npt, static_mask=mask, device=args.device)
        out = GPUInVRAMPhysicsStreamer(csr_1d=csr1d).stream_saxs_batch(imgs).to_dict()
    else:
        if not args.rings:
            raise ValueError("--rings is required for --mode waxs-stress.")
        targets = [float(x) for x in args.rings]
        rr = (max(0.1, min(targets) - 0.3), max(targets) + 0.3)
        c2d = TorchCake2DIntegrator(ai, imgs.shape[1:], npt_rad=args.npt_rad, npt_azim=args.npt_azim, radial_range=rr, static_mask=mask, device=args.device)
        out = GPUInVRAMPhysicsStreamer(cake_2d=c2d).stream_waxs_2d_stress_batch(imgs, ring_targets=targets).to_dict()
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from .gui import launch_gui
    launch_gui(provenance_db_path=args.db, lang=args.lang)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="synxs2", description=f"SynXS {__version__} SAXS/WAXS Platform")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("reduce", help="Pauw (2017) 2D->1D reduction")
    pr.add_argument("--input", required=True)
    pr.add_argument("--dataset", default=None)
    pr.add_argument("--frame", type=int, default=0)
    pr.add_argument("--poni", required=True)
    pr.add_argument("--mask", default=None)
    pr.add_argument("--npt", type=int, default=1000)
    pr.add_argument("--unit", default="q_A^-1")
    pr.add_argument("--polarization", type=float, default=0.95)
    pr.add_argument("--no-solid-angle", action="store_true")
    pr.add_argument("--monitor", type=float, default=1.0)
    pr.add_argument("--transmission", type=float, default=1.0)
    pr.add_argument("--exposure", type=float, default=1.0)
    pr.add_argument("--thickness", type=float, default=1.0)
    pr.add_argument("--abs-scale", type=float, default=1.0)
    pr.add_argument("--clip-negative", action="store_true")
    pr.add_argument("--strict-mask", action="store_true")
    pr.add_argument("--dynamic-zinger", action="store_true")
    pr.add_argument("--prop-geom-cov", action="store_true")
    pr.add_argument("--nxcansas", action="store_true")
    pr.add_argument("--sascif", action="store_true")
    pr.add_argument("--export-script", action="store_true")
    pr.add_argument("--output", required=True)
    pr.set_defaults(func=_cmd_reduce)

    pb = sub.add_parser("bg-calibrate", help="Engine 1: Bayesian self-calibrating background")
    pb.add_argument("--sample", required=True)
    pb.add_argument("--solvent", required=True)
    pb.add_argument("--device", default="auto")
    pb.add_argument("--output", required=True)
    pb.set_defaults(func=_cmd_bg)

    pu = sub.add_parser("unmix", help="Engine 4: Warped differentiable phase unmixing")
    pu.add_argument("--inputs", nargs="+", required=True)
    pu.add_argument("--components", type=int, default=2)
    pu.add_argument("--kinetics", default=None, choices=[None, "first_order", "avrami"])
    pu.add_argument("--device", default="auto")
    pu.add_argument("--output", required=True)
    pu.set_defaults(func=_cmd_unmix)

    pc = sub.add_parser("coupled", help="Engine 3: Coupled SAXS-WAXS co-refinement")
    pc.add_argument("--saxs", required=True)
    pc.add_argument("--waxs", required=True)
    pc.add_argument("--peaks", type=int, default=2)
    pc.add_argument("--output", default=None)
    pc.set_defaults(func=_cmd_coupled)

    pa = sub.add_parser("audit", help="Physics guardrail audit for JSON recipe")
    pa.add_argument("--recipe", required=True)
    pa.set_defaults(func=_cmd_audit)

    pw = sub.add_parser("workflow", help="Execute declarative JSON workflow DAG")
    pw.add_argument("--recipe", required=True)
    pw.add_argument("--db", default=None)
    pw.add_argument("--override", action="store_true")
    pw.set_defaults(func=_cmd_workflow)

    ps = sub.add_parser("saxs-fit", help="Auto-Guinier / BIFT / SAXS form-factor fitting")
    ps.add_argument("--input", required=True)
    ps.add_argument("--model", default="auto_guinier")
    ps.set_defaults(func=_cmd_saxs_fit)

    pq = sub.add_parser("qc", help="Hybrid Physics + Autoencoder Frame QC")
    pq.add_argument("--inputs", nargs="+", required=True)
    pq.add_argument("--device", default="auto")
    pq.add_argument("--output", default=None)
    pq.set_defaults(func=_cmd_qc)

    pan = sub.add_parser("anisotropy", help="2D polar cake & Herman orientation")
    pan.add_argument("--input", required=True)
    pan.add_argument("--poni", required=True)
    pan.add_argument("--mask", default=None)
    pan.add_argument("--frame", type=int, default=0)
    pan.add_argument("--npt-rad", type=int, default=300)
    pan.add_argument("--npt-azim", type=int, default=180)
    pan.add_argument("--q-min", type=float, default=None)
    pan.add_argument("--q-max", type=float, default=None)
    pan.set_defaults(func=_cmd_anisotropy)

    pdb = sub.add_parser("provenance", help="Query or export SQLite ProvenanceDB")
    pdb.add_argument("--db", default="synxs2_provenance.db")
    pdb.add_argument("--limit", type=int, default=20)
    pdb.add_argument("--export", default=None)
    pdb.set_defaults(func=_cmd_provenance)

    pm = sub.add_parser("mcp-serve", help="Run AI-ready MCP JSON-RPC 2.0 stdio server")
    pm.add_argument("--db", default=None)
    pm.set_defaults(func=_cmd_mcp)

    p_sr = sub.add_parser("stream-replay", help="Replay detector folder through online streaming pipeline")
    p_sr.add_argument("--folder", required=True)
    p_sr.add_argument("--poni", required=True)
    p_sr.add_argument("--mask", default=None)
    p_sr.add_argument("--npt", type=int, default=260)
    p_sr.add_argument("--workers", type=int, default=2)
    p_sr.add_argument("--max-frames", type=int, default=None)
    p_sr.add_argument("--no-zinger", action="store_true")
    p_sr.add_argument("--output", default=None)
    p_sr.set_defaults(func=_cmd_stream_replay)

    p_st = sub.add_parser("stress-2d", help="Fit 2D Debye-Scherrer ring ellipticity & biaxial stress")
    p_st.add_argument("--input", required=True)
    p_st.add_argument("--poni", required=True)
    p_st.add_argument("--mask", default=None)
    p_st.add_argument("--frame", type=int, default=0)
    p_st.add_argument("--q-target", type=float, required=True)
    p_st.add_argument("--q0-ref", type=float, default=None)
    p_st.add_argument("--npt-rad", type=int, default=260)
    p_st.add_argument("--npt-azim", type=int, default=180)
    p_st.add_argument("--E-gpa", type=float, default=121.0)
    p_st.add_argument("--nu", type=float, default=0.39)
    p_st.add_argument("--output", default=None)
    p_st.set_defaults(func=_cmd_stress_2d)

    p_gw = sub.add_parser("giwaxs-remap", help="Remap 2D image to GIWAXS (qr, qz) reciprocal space")
    p_gw.add_argument("--input", required=True)
    p_gw.add_argument("--poni", required=True)
    p_gw.add_argument("--mask", default=None)
    p_gw.add_argument("--frame", type=int, default=0)
    p_gw.add_argument("--alpha-i", type=float, default=0.15)
    p_gw.add_argument("--n-bins", type=int, default=200)
    p_gw.add_argument("--pole-q", type=float, default=None)
    p_gw.add_argument("--output", default=None)
    p_gw.set_defaults(func=_cmd_giwaxs_remap)

    p_wr = sub.add_parser("waxs-refine", help="Anisotropic WAXS Pawley/Le Bail profile refinement")
    p_wr.add_argument("--input", required=True)
    p_wr.add_argument("--system", default="cubic")
    p_wr.add_argument("--centering", default="F")
    p_wr.add_argument("--a-init", type=float, default=3.8917)
    p_wr.add_argument("--d-init", type=float, default=12.0)
    p_wr.add_argument("--wavelength", type=float, default=None)
    p_wr.add_argument("--isotropic", action="store_true")
    p_wr.add_argument("--output", default=None)
    p_wr.set_defaults(func=_cmd_waxs_refine)

    p_mc = sub.add_parser("saxs-mcmc", help="Goodman-Weare affine-invariant MCMC posterior for SAXS model")
    p_mc.add_argument("--input", required=True)
    p_mc.add_argument("--model", default="sphere")
    p_mc.add_argument("--walkers", type=int, default=16)
    p_mc.add_argument("--steps", type=int, default=200)
    p_mc.add_argument("--burn-in", type=int, default=60)
    p_mc.add_argument("--output", default=None)
    p_mc.set_defaults(func=_cmd_saxs_mcmc)

    p_rp = sub.add_parser("report", help="Generate self-contained HTML, LaTeX, or Markdown report")
    p_rp.add_argument("--output", required=True)
    p_rp.add_argument("--format", default="html", choices=["html", "tex", "md"])
    p_rp.add_argument("--title", default="SynXS 2.1 Experiment Report")
    p_rp.add_argument("--sample", default="Sample")
    p_rp.add_argument("--beamline", default="Synchrotron Beamline")
    p_rp.add_argument("--db", default=None)
    p_rp.set_defaults(func=_cmd_report)

    p_pl = sub.add_parser("plugins", help="List or dynamically load SynXS 2.1 plugins")
    p_pl.add_argument("--kind", default=None)
    p_pl.add_argument("--load", default=None)
    p_pl.set_defaults(func=_cmd_plugins)

    p_us = sub.add_parser("unmix-scalespace", help="Scale-space (shift + broadening) differentiable MCR-ODE unmixing")
    p_us.add_argument("--inputs", nargs="+", required=True)
    p_us.add_argument("--components", type=int, default=2)
    p_us.add_argument("--no-broadening", action="store_true")
    p_us.add_argument("--network", default=None, choices=[None, "sequential_ABC", "reversible_ABC", "parallel_ABC"])
    p_us.add_argument("--hard-kinetics", action="store_true")
    p_us.add_argument("--device", default="auto")
    p_us.add_argument("--output", default=None)
    p_us.set_defaults(func=_cmd_unmix_scalespace)

    p_sh = sub.add_parser("stress-harmonic", help="Multi-ring m=0,1,2 harmonic sample-wobble vs stress decoupling")
    p_sh.add_argument("--input", required=True)
    p_sh.add_argument("--poni", required=True)
    p_sh.add_argument("--mask", default=None)
    p_sh.add_argument("--frame", type=int, default=0)
    p_sh.add_argument("--rings", nargs="+", required=True)
    p_sh.add_argument("--npt-rad", type=int, default=320)
    p_sh.add_argument("--npt-azim", type=int, default=180)
    p_sh.add_argument("--E-gpa", type=float, default=121.0)
    p_sh.add_argument("--nu", type=float, default=0.39)
    p_sh.add_argument("--zener", type=float, default=2.8)
    p_sh.add_argument("--output", default=None)
    p_sh.set_defaults(func=_cmd_stress_harmonic)

    p_gs = sub.add_parser("gpu-stream-bench", help="Benchmark CUDA sparse-CSR kHz azimuthal integrator on a folder")
    p_gs.add_argument("--folder", required=True)
    p_gs.add_argument("--poni", required=True)
    p_gs.add_argument("--mask", default=None)
    p_gs.add_argument("--npt", type=int, default=260)
    p_gs.add_argument("--batch-size", type=int, default=128)
    p_gs.add_argument("--io-workers", type=int, default=8)
    p_gs.add_argument("--max-frames", type=int, default=None)
    p_gs.add_argument("--no-zinger", action="store_true")
    p_gs.add_argument("--device", default="auto")
    p_gs.add_argument("--backend", default="auto", choices=["auto", "cuda", "igpu", "cpu"])
    p_gs.add_argument("--output", default=None)
    p_gs.set_defaults(func=_cmd_gpu_stream_bench)

    p_hw = sub.add_parser("hardware-probe", help="Probe CUDA dGPU, OpenCL unified-memory iGPU, Apple MPS, Intel XPU & Numba SIMD")
    p_hw.add_argument("--output", default=None)
    p_hw.set_defaults(func=_cmd_hardware_probe)

    p_ds = sub.add_parser("unmix-dualscale", help="Dual-scale (size + microstrain) amorphous+crystalline blind MCR")
    p_ds.add_argument("--inputs", nargs="+", required=True)
    p_ds.add_argument("--cryst-components", type=int, default=1)
    p_ds.add_argument("--no-halo", action="store_true")
    p_ds.add_argument("--device", default="auto")
    p_ds.add_argument("--output", default=None)
    p_ds.set_defaults(func=_cmd_unmix_dualscale)

    p_iv = sub.add_parser("gpu-invram-stream", help="Zero-copy in-VRAM 2D->SAXS Guinier or 2D->WAXS stress streaming")
    p_iv.add_argument("--input", default=None)
    p_iv.add_argument("--folder", default=None)
    p_iv.add_argument("--poni", required=True)
    p_iv.add_argument("--mask", default=None)
    p_iv.add_argument("--mode", default="saxs", choices=["saxs", "waxs-stress"])
    p_iv.add_argument("--rings", nargs="+", default=None)
    p_iv.add_argument("--npt", type=int, default=260)
    p_iv.add_argument("--npt-rad", type=int, default=320)
    p_iv.add_argument("--npt-azim", type=int, default=180)
    p_iv.add_argument("--batch-size", type=int, default=64)
    p_iv.add_argument("--device", default="auto")
    p_iv.add_argument("--output", default=None)
    p_iv.set_defaults(func=_cmd_gpu_invram_stream)

    pg = sub.add_parser("gui", help="Launch SynXS 2.1 modular desktop GUI")
    pg.add_argument("--db", default="synxs2_provenance.db")
    pg.add_argument("--lang", default="en", choices=["en", "zh"], help="GUI display language (en or zh)")
    pg.set_defaults(func=_cmd_gui)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
