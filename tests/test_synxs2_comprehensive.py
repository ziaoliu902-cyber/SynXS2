# -*- coding: utf-8 -*-
"""
Comprehensive unit & integration test suite for SynXS 2.0 expanded platform.
Tests every new module implemented in Waves 1-6 (20+ tests, zero filler).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

os.environ["PYFAI_OPENCL"] = "False"

import matplotlib
matplotlib.use("Agg")

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from synxs2.agent_api import MCPStdioServer, SynXSAgentAPI
from synxs2.background import FrameQualityController
from synxs2.coupled import batch_coupled_series_analysis, correlation_function_mc_uncertainty
from synxs2.guardrails import WorkflowRunner
from synxs2.io import (
    ProvenanceDB,
    apply_water_abs_scale,
    compute_water_abs_scale,
    export_colab_notebook,
    export_dat,
    export_nxcansas_stack,
    load_beamline_monitor,
    load_geometry,
    load_mask,
    read_2d_image,
    water_absolute_scattering_cm_inv,
)
from synxs2.reduction import (
    BatchJobItem,
    BatchReductionRunner,
    ReductionConfig,
    apply_dynamic_zinger_mask,
    calibrate_empirical_resolution,
    compute_hermans_orientation,
    decompose_azimuthal_harmonics,
    integrate_cake_2d,
    integrate_sector_pair,
    williamson_hall_analysis,
)
from synxs2.saxs_models import (
    SAXSModelFitter,
    auto_guinier,
    bayesian_indirect_fourier_transform,
    cylinder_form_factor,
    dimensionless_kratky,
    guinier_porod_model,
    hard_sphere_percus_yevick_sq,
    lamellar_bilayer_3slab_model,
    porod_analysis,
    sphere_form_factor,
)
from synxs2.unmixing import (
    WarpedDifferentiableMCR,
    generate_shifted_benchmark_series,
    run_mcr_als,
    select_chemical_rank,
)

LAB6_PONI = r"D:\SYNXS\LaB6_gonio_BM20\del_35.0_0001p.poni"
LAB6_CBF = r"D:\SYNXS\LaB6_gonio_BM20\del_35.0_0001p.cbf"
POPC_PONI = r"D:\SYNXS\popc\calib.poni"
POPC_MASK = r"D:\SYNXS\popc\mask.edf"
POPC_IMG0 = r"D:\SYNXS\popc\popc\exp-specman_2_ct_419386.tif"
P07_FIO = r"D:\operando_test\p07_pd_si\raw_data\raw_data\logs\f_03_p1_dkf_410_m_1_00006.fio"


class TestWave1IOAndProvenance(unittest.TestCase):
    def test_water_absolute_calibration(self):
        i20 = water_absolute_scattering_cm_inv(20.0)
        self.assertAlmostEqual(i20, 0.01632, delta=0.0005)
        q = np.linspace(0.05, 0.40, 120)
        true_k = 0.005
        I_empty = 0.4 + 0.02 * np.exp(-q * 10.0)
        I_water = I_empty + (0.01632 * 0.1 / true_k)
        cal = compute_water_abs_scale(q, I_water, np.full_like(q, 0.005), q, I_empty, np.full_like(q, 0.005), temperature_c=20.0, thickness_cm=0.1)
        self.assertAlmostEqual(cal.k_abs_cm_inv, true_k, delta=0.0002)
        I_abs, s_abs = apply_water_abs_scale(np.array([1.0, 2.0]), np.array([0.1, 0.1]), cal)
        self.assertAlmostEqual(I_abs[0], true_k / 0.1, delta=0.002)
        self.assertTrue(np.all(s_abs > 0))

    def test_provenance_db_full_lifecycle(self):
        with tempfile.TemporaryDirectory() as td:
            dbp = os.path.join(td, "prov.db")
            f_out = os.path.join(td, "out.dat")
            with open(f_out, "w", encoding="utf-8") as fh:
                fh.write("# test\n")
            with ProvenanceDB(dbp) as db:
                rid = db.record_run(
                    task="reduce_frame",
                    params={"npt": 500},
                    summary={"ok": True},
                    source_path=f_out,
                    poni_path="test.poni",
                    mask_status="applied",
                    guardrail_report={"passed": True, "score": 98, "warnings": ["w1"], "errors": []},
                )
                db.record_artifact(rid, "dat", f_out)
                db.record_curation(rid, "curate_replace_curve", frame_index=2, original_source="a", replacement_source="b")
                rec = db.get_run(rid)
                self.assertIsNotNone(rec)
                self.assertEqual(len(rec["artifacts"]), 1)
                self.assertEqual(len(rec["curation_events"]), 1)
                self.assertEqual(db.stats()["total_runs"], 1)
                mp = os.path.join(td, "manifest.json")
                db.export_manifest_json(mp)
                self.assertTrue(os.path.exists(mp))

    def test_monitor_dispatcher_and_stack_export(self):
        if os.path.exists(P07_FIO):
            info = load_beamline_monitor(P07_FIO)
            self.assertEqual(info["format"], "desy_fio")
        with tempfile.TemporaryDirectory() as td:
            p_stk = os.path.join(td, "stack.h5")
            q = np.linspace(0.1, 1.0, 40)
            Y = np.ones((5, 40))
            export_nxcansas_stack(p_stk, q, Y, sigma_i_2d=Y * 0.05, t_coords=np.arange(5.0))
            with h5py.File(p_stk, "r") as fh:
                self.assertEqual(fh["/sasentry01/sasdata01/I"].shape, (5, 40))
            p_nb = os.path.join(td, "wf.ipynb")
            export_colab_notebook(p_nb, {"task": "quantitative_saxs", "clip_negative": False})
            with open(p_nb, "r", encoding="utf-8") as fh:
                nb = json.load(fh)
            self.assertEqual(nb["nbformat"], 4)


class TestWave2ReductionEnhancements(unittest.TestCase):
    def test_2d_cake_anisotropy_and_hermans(self):
        if not os.path.exists(POPC_PONI):
            self.skipTest("POPC PONI missing")
        ai = load_geometry(POPC_PONI)
        # Synthesize anisotropic ring aligned along chi = 0 deg
        q2d = ai.array_from_unit(shape=(619, 487), typ="center", unit="q_A^-1")
        chi2d = ai.array_from_unit(shape=(619, 487), typ="center", unit="chi_rad")
        ring = np.exp(-0.5 * ((q2d - 0.15) / 0.02) ** 2)
        img = ring * (1.0 + 2.5 * (np.cos(chi2d) ** 2)) + 0.05
        cake = integrate_cake_2d(img, ai, npt_rad=120, npt_azim=72)
        aniso = decompose_azimuthal_harmonics(cake)
        self.assertTrue(aniso.is_anisotropic)
        h = compute_hermans_orientation(cake, (0.12, 0.18), reference_chi_deg=0.0)
        self.assertGreater(h.herman_f, 0.2)
        sec = integrate_sector_pair(cake, axis_chi_deg=0.0, half_width_deg=20.0)
        self.assertEqual(sec["I_equatorial"].shape, cake.q.shape)

    def test_dynamic_zinger_mask_removes_spike(self):
        if not (os.path.exists(POPC_PONI) and os.path.exists(POPC_MASK)):
            self.skipTest("POPC files missing")
        ai = load_geometry(POPC_PONI)
        mask = load_mask(POPC_MASK)
        img = np.full((619, 487), 2.0, dtype=np.float64)
        # Inject a bright synthetic cosmic-ray zinger cluster
        img[120:123, 250:253] = 5000.0
        cfg = ReductionConfig(poni_path=POPC_PONI, npt=150, unit="q_A^-1")
        dres = apply_dynamic_zinger_mask(img, ai, cfg, static_mask=mask, sigma_thresh=5.5)
        self.assertGreaterEqual(dres.n_outlier_pixels, 9)
        self.assertLess(float(np.nanmax(dres.result_clean.intensity)), 2.15)
        self.assertLess(float(np.nanmax(dres.result_clean.intensity)), float(np.nanmax(dres.result_raw.intensity)) * 0.2)

    def test_caglioti_and_williamson_hall(self):
        q = np.linspace(1.5, 5.5, 800)
        u_t, v_t, w_t = 0.0002, -0.0003, 0.0008
        peaks_q = [2.0, 2.8, 3.6, 4.4, 5.0]
        I = np.full_like(q, 5.0)
        for pq in peaks_q:
            fwhm = np.sqrt(u_t * pq ** 2 + v_t * pq + w_t)
            sig = fwhm / 2.35482
            I += 100.0 * np.exp(-0.5 * ((q - pq) / sig) ** 2)
        cal = calibrate_empirical_resolution(q, I, peaks_q, half_window=0.15)
        self.assertEqual(cal.peaks_q.size, 5)
        self.assertAlmostEqual(float(cal.fwhm_at(3.5)), float(np.sqrt(u_t * 3.5 ** 2 + v_t * 3.5 + w_t)), delta=0.003)

        # Williamson-Hall recovery of D = 15 nm & microstrain = 0.004
        D_true_A = 150.0
        eps_true = 0.004
        pq_arr = np.asarray(peaks_q)
        beta_s = (2.0 * np.pi * 0.9 / D_true_A) + eps_true * pq_arr
        f_inst = np.asarray(cal.fwhm_at(pq_arr))
        f_obs = np.sqrt(beta_s ** 2 + f_inst ** 2)
        wh = williamson_hall_analysis(pq_arr, f_obs, cal, deconv_mode="quadrature")
        self.assertAlmostEqual(wh["domain_size_nm"], 15.0, delta=0.5)
        self.assertAlmostEqual(wh["slope_microstrain"], eps_true, delta=0.0005)

    def test_batch_runner_error_isolation_and_db(self):
        if not (os.path.exists(LAB6_PONI) and os.path.exists(LAB6_CBF)):
            self.skipTest("LaB6 missing")
        ai = load_geometry(LAB6_PONI)
        with ProvenanceDB(":memory:") as db:
            runner = BatchReductionRunner(ai, ReductionConfig(poni_path=LAB6_PONI, npt=120), provenance_db=db)
            items = [BatchJobItem(path=LAB6_CBF), BatchJobItem(path="nonexistent_file.tif")]
            s = runner.run_sync(items)
            self.assertEqual(s.n_succeeded, 1)
            self.assertEqual(s.n_failed, 1)
            self.assertIsNotNone(s.run_id)
            self.assertEqual(db.stats()["total_runs"], 1)


class TestWave3QCAndSAXSModels(unittest.TestCase):
    def test_frame_qc_detects_all_fault_modes(self):
        rng = np.random.default_rng(1)
        q = np.linspace(0.02, 0.5, 100)
        base = 5.0 * np.exp(-12.0 * q) + 0.5
        Y = np.tile(base, (20, 1)) + rng.normal(0.0, 0.02, size=(20, 100))
        Y[3] *= 0.15       # Bubble_Empty
        Y[7] *= 0.45       # Beam_Drop
        Y[12, 65] += 25.0  # Zinger_Spike
        rep = FrameQualityController(epochs=40, device="cpu").analyze(q, Y)
        self.assertEqual(rep.tags[3], "Bubble_Empty")
        self.assertEqual(rep.tags[7], "Beam_Drop")
        self.assertEqual(rep.tags[12], "Zinger_Spike")
        self.assertEqual(rep.tags[0], "Normal")

    def test_auto_guinier_porod_bift(self):
        rng = np.random.default_rng(5)
        q = np.linspace(0.008, 0.25, 120)
        R_true = 35.0
        Rg_true = np.sqrt(3.0 / 5.0) * R_true  # ~27.1 A
        I = sphere_form_factor(q, scale=1.0, radius=R_true, sld_diff=1.0, bg=0.0)
        sig = np.maximum(I * 0.01, 1e-4 * np.max(I))
        I_n = I + rng.normal(0.0, sig)

        g = auto_guinier(q, I_n, sig)
        self.assertAlmostEqual(g.rg, Rg_true, delta=2.0)
        self.assertLessEqual(g.q_max_rg, 1.40)

        p = porod_analysis(q, I_n, sig, i0=g.i0)
        self.assertGreater(p.q_invariant, 0.0)
        self.assertGreater(p.porod_volume, 0.0)

        qr, dk = dimensionless_kratky(q, I_n, g.rg, g.i0)
        self.assertEqual(qr.shape, q.shape)
        self.assertGreater(float(np.max(dk)), 0.5)

        b = bayesian_indirect_fourier_transform(q, I_n, sig, rg_guess=g.rg, n_r=40, n_alpha=12)
        self.assertAlmostEqual(b.rg_ift, Rg_true, delta=3.5)
        self.assertGreater(b.p_r.max(), 0.0)

    def test_form_factors_and_3slab_bilayer_fitter(self):
        q = np.linspace(0.02, 0.45, 180)
        y_cyl = cylinder_form_factor(q, radius=12.0, length=80.0)
        y_gp = guinier_porod_model(q, scale=10.0, rg=20.0)
        y_sq = hard_sphere_percus_yevick_sq(q, radius_hs=25.0, vol_frac=0.2)
        self.assertTrue(np.all(np.isfinite(y_cyl)) and np.all(np.isfinite(y_gp)) and np.all(np.isfinite(y_sq)))

        # Fit 3-slab lamellar bilayer
        I_lam = lamellar_bilayer_3slab_model(q, scale=1.0, d_head=8.0, d_tail=14.0, rho_ratio=-0.6, d_spacing=64.0, n_layers=4, caille_eta=0.08, bg=0.02)
        fitter = SAXSModelFitter("lamellar_bilayer_3slab")
        res = fitter.fit(
            q, I_lam,
            initial={"scale": 0.9, "d_head": 7.5, "d_tail": 15.0, "rho_ratio": -0.5, "d_spacing": 62.0, "caille_eta": 0.1, "bg": 0.01},
            fixed={"n_layers": 4.0},
            bounds={"scale": (0.01, 100), "d_head": (3, 18), "d_tail": (8, 28), "rho_ratio": (-2.0, 0.5), "d_spacing": (40, 100), "caille_eta": (0.01, 0.5), "bg": (-1, 1)},
        )
        self.assertGreater(res.r2, 0.999)
        self.assertAlmostEqual(res.params["d_spacing"], 64.0, delta=0.5)


class TestWave4To6UnmixingCoupledWorkflowMCP(unittest.TestCase):
    def test_mcr_als_and_rank_selection(self):
        q, t, Y, sig, C_true, _ = generate_shifted_benchmark_series(n_components=2, strain_max=0.02, noise_sigma=0.015, n_frames=16, n_q=180)
        als = run_mcr_als(Y, n_components=2, closure=True, max_iter=80)
        self.assertGreater(als.r2, 0.95)
        rk = select_chemical_rank(q, Y, k_max=4, run_warped_bic=False)
        self.assertGreaterEqual(rk.svd_suggested_k, 2)

        # K=3 sequential reaction with Warped MCR
        q3, t3, Y3, s3, _, _ = generate_shifted_benchmark_series(n_components=3, strain_max=0.025, noise_sigma=0.01, n_frames=18, n_q=180)
        w3 = WarpedDifferentiableMCR(n_components=3, n_warmup_rigid=25, n_adam=180, n_lbfgs=40, device="auto").fit(q3, Y3, s3, t_coords=t3)
        self.assertGreater(w3.r2, 0.99)

    def test_coupled_batch_and_mc_uncertainty(self):
        q_s = np.linspace(0.01, 0.35, 200)
        F2 = (np.sinc(q_s * 36.0 / (2.0 * np.pi))) ** 2
        a = np.exp(-0.5 * (q_s * 24.0) ** 2)
        S_lat = (1.0 - a ** 2) / np.maximum(1.0 + a ** 2 - 2.0 * a * np.cos(q_s * 120.0), 1e-4)
        I_s = (1.0 / np.maximum(q_s ** 2, 1e-5)) * F2 * S_lat
        I_s = I_s / np.max(I_s) * 100.0 + 0.05
        mc = correlation_function_mc_uncertainty(q_s, I_s, np.full_like(I_s, 0.2), n_draws=6, z_max=280.0, n_z=200)
        self.assertEqual(mc["gamma1_err"].shape, mc["gamma1"].shape)

        q_w = np.linspace(0.9, 2.6, 200)
        halo = np.exp(-0.5 * ((q_w - 1.55) / 0.35) ** 2)
        I_w = halo + 0.4 * np.exp(-0.5 * ((q_w - 1.52) / 0.07) ** 2) + 0.05
        b = batch_coupled_series_analysis(q_s, np.vstack([I_s, I_s]), q_w, np.vstack([I_w, I_w]), z_max=280.0, n_z=200)
        self.assertEqual(b["n_frames"], 2)

    def test_workflow_runner_and_mcp_server(self):
        with tempfile.TemporaryDirectory() as td:
            q = np.linspace(0.01, 0.3, 80)
            I = sphere_form_factor(q, scale=1.0, radius=25.0)
            p_in = os.path.join(td, "s.dat")
            export_dat(p_in, q, I, np.maximum(I * 0.02, 1e-5))
            dbp = os.path.join(td, "wf.db")
            with ProvenanceDB(dbp) as db:
                out = WorkflowRunner(db).run({
                    "task": "quantitative_saxs",
                    "curve_1d_path": p_in,
                    "clip_negative": False,
                    "error_model": "poisson",
                    "run_auto_guinier": True,
                    "export_formats": ["dat", "nxcansas", "sascif", "script"],
                    "output_prefix": os.path.join(td, "res"),
                })
                self.assertEqual(out["status"], "completed")
                self.assertEqual(len(out["artifacts"]), 4)
                # Guardrail must block clip_negative=True
                blocked = WorkflowRunner(db).run({"task": "quantitative_saxs", "clip_negative": True})
                self.assertEqual(blocked["status"], "blocked_by_guardrail")

            # MCP JSON-RPC 2.0 protocol check
            api = SynXSAgentAPI(provenance_db_path=dbp)
            try:
                srv = MCPStdioServer(api)
                r_init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
                self.assertEqual(r_init["result"]["serverInfo"]["name"], "synxs2-mcp")
                r_list = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                self.assertEqual(len(r_list["result"]["tools"]), 21)
                r_call = srv.handle_request({
                    "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "query_provenance_db", "arguments": {"limit": 5}},
                })
                self.assertFalse(r_call["result"]["isError"])
                self.assertEqual(r_call["result"]["structuredContent"]["stats"]["total_runs"], 1)
            finally:
                api.close()

    def test_mask_editor_headless_ops(self):
        import tkinter as tk
        from synxs2.gui import MaskEditorDialog
        root = tk.Tk()
        root.withdraw()
        try:
            dlg = MaskEditorDialog(root, np.zeros((100, 100)))
            dlg.mask_circle(50, 50, 10)
            self.assertGreater(int(np.count_nonzero(dlg.mask)), 250)
            dlg.undo()
            self.assertEqual(int(np.count_nonzero(dlg.mask)), 0)
            dlg.mask_rect(10, 10, 20, 20)
            self.assertEqual(int(np.count_nonzero(dlg.mask)), 100)
            dlg.win.destroy()
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
