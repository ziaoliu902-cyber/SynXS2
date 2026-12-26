# -*- coding: utf-8 -*-
"""
Comprehensive unittest suite for SynXS 2.0:
- Real HDF5 loading (DESY P07) & monitor parsers (SSRF BL19U2 .Iochamber, DESY .fio)
- All 5 mandatory Referee 2 fixes + FAIR exporters (NXcanSAS, sasCIF, Python script)
- Physics guardrail validator
- Engine 1: Self-Calibrating Bayesian Background Subtraction
- Engine 2: PONI 6-Parameter Geometry-Covariance Propagation & Desmearing
- Engine 3: Cross-Scale Coupled SAXS-WAXS Co-Refinement
- Engine 4: Strain/Swelling-Decoupled Differentiable Phase Unmixing & Kinetics
- Headless GUI instantiation smoke test
"""

from __future__ import annotations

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

from synxs2.background import SelfCalibratingBayesianBG
from synxs2.coupled import (
    compute_saxs_correlation_function,
    coupled_saxs_waxs_refinement,
    deconvolve_waxs_crystallinity,
    stitch_saxs_waxs,
)
from synxs2.guardrails import audit_recipe
from synxs2.io import (
    export_dat,
    export_nxcansas,
    export_reproducible_script,
    export_sascif,
    list_hdf5_datasets,
    load_calibrant_cif,
    load_geometry,
    load_mask,
    parse_bl19u2_iochamber,
    parse_desy_fio,
    read_1d_curve,
    read_2d_image,
)
from synxs2.reduction import (
    GeometryUncertainty,
    ReductionConfig,
    ReductionResult,
    curate_replace_curve,
    desmear_forward_convolved,
    fit_resolution_aware_peak,
    integrate_frame,
    propagate_geometry_covariance,
)
from synxs2.unmixing import WarpedDifferentiableMCR, compare_standard_nmf_mcr


P07_H5 = r"D:\operando_test\p07_pd_si\raw_data\raw_data\Pilatus\f_03_p1_dkf_410_m_1_00006\f_03_p1_dkf_410_m_1_00006_00001.h5"
P07_PONI = r"D:\operando_test\p07_pd_si\calibration\calibration\CeO2_PyFAI_calibration.poni"
P07_MASK = r"D:\operando_test\p07_pd_si\calibration\calibration\mask_exp.edf"
P07_FIO = r"D:\operando_test\p07_pd_si\raw_data\raw_data\logs\f_03_p1_dkf_410_m_1_00006.fio"
BL19U2_IO = r"D:\SYNXS\AgB_5.Iochamber"
LAB6_PONI = r"D:\SYNXS\LaB6_gonio_BM20\del_35.0_0001p.poni"
LAB6_CBF = r"D:\SYNXS\LaB6_gonio_BM20\del_35.0_0001p.cbf"
LAB6_CIF = r"D:\SynXS_Revision\04_Scripts\LaB6.cif"


class TestIOAndRefereeFixes(unittest.TestCase):
    def test_hdf5_and_monitors(self):
        if os.path.exists(P07_H5):
            dsets = list_hdf5_datasets(P07_H5)
            self.assertGreaterEqual(len(dsets), 1)
            img, meta = read_2d_image(P07_H5, frame_index=2)
            self.assertEqual(img.shape, (1679, 1475))
            self.assertEqual(meta["format"], "hdf5")
            self.assertEqual(meta["frame_index"], 2)
            self.assertEqual(meta["n_frames"], 13)
        if os.path.exists(P07_FIO):
            fio = parse_desy_fio(P07_FIO)
            self.assertAlmostEqual(fio["energy_ev"], 73354.0, places=1)
            self.assertEqual(fio["n_rows"], 13)
            self.assertIn("IPETRA", fio["short_columns"])
        if os.path.exists(BL19U2_IO):
            io = parse_bl19u2_iochamber(BL19U2_IO)
            self.assertEqual(io["beamline"], "BL19U2")
            self.assertEqual(io["n_open"], 3)
            self.assertGreater(io["i0_mean"], 1e-8)

    def test_reject_cif_as_geometry_but_allow_calibrant(self):
        with self.assertRaises(ValueError):
            load_geometry(LAB6_CIF)
        cif_path = LAB6_CIF
        tmp_ctx = None
        try:
            if not (os.path.exists(cif_path) and os.access(cif_path, os.R_OK)):
                tmp_ctx = tempfile.TemporaryDirectory()
                cif_path = os.path.join(tmp_ctx.name, "LaB6.cif")
                with open(cif_path, "w", encoding="utf-8") as fh:
                    fh.write(
                        "data_LaB6\n"
                        "_cell_length_a 4.1569\n"
                        "_cell_length_b 4.1569\n"
                        "_cell_length_c 4.1569\n"
                        "_cell_angle_alpha 90\n"
                        "_cell_angle_beta 90\n"
                        "_cell_angle_gamma 90\n"
                        "_symmetry_space_group_name_H-M 'P m -3 m'\n"
                    )
            refs = load_calibrant_cif(cif_path)
            self.assertGreater(len(refs), 10)
            # LaB6 (100) ~ 1.5115 A^-1
            self.assertAlmostEqual(refs[0][0], 1.5115, delta=0.005)
            self.assertEqual(refs[0][2], "100")
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    def test_pauw_fixes_negative_preservation_and_mask_mismatch(self):
        if not (os.path.exists(LAB6_PONI) and os.path.exists(LAB6_CBF)):
            self.skipTest("LaB6 dataset missing")
        ai = load_geometry(LAB6_PONI)
        img, meta = read_2d_image(LAB6_CBF)
        # Create mismatched mask deliberately
        bad_mask = np.zeros((10, 10), dtype=bool)
        cfg = ReductionConfig(
            poni_path=LAB6_PONI,
            npt=300,
            unit="q_A^-1",
            monitor_counts=2.0,
            transmission=0.5,
            exposure_time=10.0,
            thickness=0.1,
            bg_q=np.linspace(0.5, 6.0, 50),
            bg_intensity=np.full(50, 50.0),  # guarantees negative values after subtraction
            bg_scale=1.0,
        )
        res = integrate_frame(img, ai, cfg, mask=bad_mask, source_name=meta["source_name"])
        self.assertEqual(res.metadata["mask_status"], "shape_mismatch_not_applied")
        self.assertFalse(res.metadata["clip_negative"])
        self.assertTrue(np.any(res.intensity[np.isfinite(res.intensity)] < 0.0))

        # strict_mask=True must raise
        cfg_strict = ReductionConfig(poni_path=LAB6_PONI, npt=300, strict_mask=True)
        with self.assertRaises(ValueError):
            integrate_frame(img, ai, cfg_strict, mask=bad_mask, source_name=meta["source_name"])

    def test_auditable_curation_and_fair_exports(self):
        q1 = np.linspace(0.1, 2.0, 100)
        q2 = np.linspace(0.3, 1.8, 80)  # shorter grid -> forces OOR handling
        t = ReductionResult(q=q1, intensity=np.ones_like(q1), sigma_i=np.full_like(q1, 0.1), metadata={"source_name": "orig.cbf"})
        r = ReductionResult(q=q2, intensity=np.full_like(q2, 2.5), sigma_i=np.full_like(q2, 0.2), metadata={"source_name": "rep.cbf"})
        curated = curate_replace_curve(t, r, out_of_range="nan", reason="beam_drop")
        self.assertTrue(np.isnan(curated.intensity[0]))
        self.assertTrue(np.isnan(curated.intensity[-1]))
        self.assertAlmostEqual(curated.intensity[50], 2.5, places=6)
        hist = curated.metadata["curation_history"][0]
        self.assertTrue(hist["interpolated"])
        self.assertEqual(hist["out_of_range_policy"], "nan")
        self.assertEqual(hist["replacement_source"], "rep.cbf")

        with tempfile.TemporaryDirectory() as td:
            p_dat = os.path.join(td, "test.dat")
            p_h5 = os.path.join(td, "test.h5")
            p_cif = os.path.join(td, "test.sascif")
            p_py = os.path.join(td, "repro.py")
            export_dat(p_dat, q1, curated.intensity, curated.sigma_i, np.full_like(q1, 0.01), curated.metadata)
            export_nxcansas(p_h5, q1, curated.intensity, curated.sigma_i, np.full_like(q1, 0.01), curated.metadata)
            export_sascif(p_cif, q1, curated.intensity, curated.sigma_i, np.full_like(q1, 0.01), curated.metadata)
            export_reproducible_script(p_py, {"image_path": "a.h5", "poni_path": "b.poni", "clip_negative": False})

            q_r, I_r, si_r, sq_r, hdr = read_1d_curve(p_dat)
            self.assertEqual(len(q_r), len(q1))
            self.assertIsNotNone(sq_r)
            self.assertIn("curation_history", hdr)

            with h5py.File(p_h5, "r") as fh:
                self.assertIn("/sasentry01/sasdata01/Q", fh)
                self.assertIn("/sasentry01/sasdata01/Idev", fh)
                self.assertIn("/sasentry01/sasdata01/Qdev", fh)
                self.assertEqual(fh["/sasentry01/definition"][()].decode("utf-8"), "NXcanSAS")

            with open(p_cif, "r", encoding="utf-8") as fh:
                txt = fh.read()
            self.assertIn("_sas_scan_intensity.momentum_transfer", txt)
            self.assertIn("_sas_scan_intensity.momentum_transfer_su", txt)
            self.assertIn("SynXS", txt)
            self.assertTrue(os.path.exists(p_py))

    def test_physics_guardrail(self):
        bad = audit_recipe({"task": "quantitative_saxs", "clip_negative": True, "poni_path": "x.cif", "polarization_factor": 2.0})
        self.assertFalse(bad["passed"])
        self.assertGreaterEqual(len(bad["errors"]), 3)
        good = audit_recipe({"task": "quantitative_saxs", "clip_negative": False, "poni_path": "x.poni", "polarization_factor": 0.95, "transmission": 0.8, "error_model": "poisson"})
        self.assertTrue(good["passed"])
        self.assertGreaterEqual(good["score"], 95)


class TestFourEngines(unittest.TestCase):
    def test_engine1_bayesian_bg_recovery(self):
        rng = np.random.default_rng(7)
        q = np.linspace(0.02, 0.60, 200)
        I_solv = 1.0 + 0.35 * np.exp(-0.5 * ((q - 0.50) / 0.12) ** 2)
        I_samp = 2.5 * np.exp(-((q / 0.08) ** 2)) + 0.8 * np.exp(-0.5 * ((q - 0.10) / 0.015) ** 2)
        T = 20
        t = np.arange(T, dtype=np.float64)
        alpha_true = 1.0 + 0.14 * np.sin(t / 5.0) - 0.004 * t
        sig = np.full((T, q.size), 0.012)
        Y = I_samp[None, :] + alpha_true[:, None] * I_solv[None, :] + rng.normal(0.0, 0.012, size=(T, q.size))

        eng = SelfCalibratingBayesianBG(high_q_range=(0.35, 0.59), gp_lengthscale=4.0, device="cpu")
        res = eng.fit_subtract(q, Y, sig, I_solv)
        mape = float(np.mean(np.abs(res.alpha_solv - alpha_true) / alpha_true)) * 100.0
        self.assertLess(mape, 1.5, f"Bayesian BG MAPE too high: {mape:.2f}%")
        # Check unbiased zero-mean high-q residual (no clipping!)
        hq_mean = float(np.mean(res.I_net[:, res.high_q_mask]))
        self.assertLess(abs(hq_mean), 0.02)

    def test_engine2_geometry_covariance_and_desmearing(self):
        if not (os.path.exists(LAB6_PONI) and os.path.exists(LAB6_CBF)):
            self.skipTest("LaB6 dataset missing")
        ai = load_geometry(LAB6_PONI)
        img, _ = read_2d_image(LAB6_CBF)
        q_bins = np.linspace(2.0, 2.7, 60)
        unc = GeometryUncertainty(sigma_dist=5e-4, sigma_poni1=5e-5, sigma_poni2=5e-5, sigma_rot1=1e-3, sigma_rot2=1e-3, sigma_wavelength_rel=1e-4)
        gres = propagate_geometry_covariance(ai, img.shape, q_bins, unc, unit="q_A^-1")
        self.assertTrue(np.all(gres.sigma_q_tot > 0))
        self.assertTrue(np.allclose(np.sum(gres.resolution_matrix_R, axis=1), 1.0, atol=1e-6))

        # Synthetic peak broadening recovery
        q_p = np.linspace(1.8, 2.2, 160)
        sig_sample_true = 0.015
        sig_res = 0.020
        sig_obs = np.sqrt(sig_sample_true ** 2 + sig_res ** 2)
        I_obs = 5.0 * np.exp(-0.5 * ((q_p - 2.0) / sig_obs) ** 2) + 0.1
        fit = fit_resolution_aware_peak(q_p, I_obs, np.full_like(q_p, 0.01), sig_res)
        self.assertAlmostEqual(fit["sigma_sample"], sig_sample_true, delta=0.001)
        # Test forward-convolved desmearing
        diff = q_p[:, None] - q_p[None, :]
        R = np.exp(-0.5 * (diff / sig_res) ** 2)
        R /= R.sum(axis=1, keepdims=True)
        I_true = 5.0 * np.exp(-0.5 * ((q_p - 2.0) / sig_sample_true) ** 2) + 0.1
        I_smeared = R @ I_true
        dm = desmear_forward_convolved(q_p, I_smeared, np.full_like(q_p, 0.01), R, reg_lambda=1e-2, device="cpu")
        self.assertLess(dm["chi2_red"], 1.0)

    def test_engine3_coupled_saxs_waxs(self):
        # Synthetic semicrystalline polymer: L=120 A, L_c=36 A (phi_c=0.30), Xc=0.21 -> phi_stacks=0.70
        L_true, phi_true, xc_true = 120.0, 0.30, 0.21
        q_s = np.linspace(0.01, 0.35, 300)
        # Analytical 1D lamellar stack model (form factor * paracrystalline structure factor)
        d_c = L_true * phi_true
        F2 = (np.sinc(q_s * d_c / (2.0 * np.pi))) ** 2
        g_disp = 0.20 * L_true
        qL = q_s * L_true
        a = np.exp(-0.5 * (q_s * g_disp) ** 2)
        S_lat = (1.0 - a ** 2) / np.maximum(1.0 + a ** 2 - 2.0 * a * np.cos(qL), 1e-4)
        I_s = (1.0 / np.maximum(q_s ** 2, 1e-5)) * F2 * S_lat
        I_s = I_s / np.max(I_s) * 100.0 + 0.05

        q_w = np.linspace(0.9, 2.6, 300)
        halo = 1.0 * np.exp(-0.5 * ((q_w - 1.55) / 0.35) ** 2)
        # Set peak amplitudes so total crystalline area / (amorphous + crystalline) ≈ xc_true
        area_h = 1.0 * 0.35 * np.sqrt(2.0 * np.pi)
        area_c_target = area_h * xc_true / (1.0 - xc_true)
        sig_p = 0.035
        amp_p = (0.5 * area_c_target) / (sig_p * np.sqrt(2.0 * np.pi))
        I_w = halo + amp_p * np.exp(-0.5 * ((q_w - 1.52) / sig_p) ** 2) + amp_p * np.exp(-0.5 * ((q_w - 1.85) / sig_p) ** 2) + 0.05

        res = coupled_saxs_waxs_refinement(q_s, I_s, q_w, I_w, n_cryst_peaks=2, z_max=300.0, n_z=300)
        self.assertAlmostEqual(res["Xc_waxs"], xc_true, delta=0.03)
        self.assertAlmostEqual(res["L_long_period"], L_true, delta=15.0)
        self.assertTrue(res["consistency_holds"])
        self.assertIn("raw_phi_stacks", res)
        self.assertEqual(res["sigma_tol"], 2.0)
        self.assertTrue(0.0 < res["phi_stacks"] <= 1.01)

    def test_engine4_warped_mcr_beats_nmf_and_recovers_kinetics(self):
        rng = np.random.default_rng(42)
        q = np.linspace(1.0, 3.0, 260)
        T = 20
        t = np.linspace(0.0, 40.0, T)
        k_true = 0.06
        c1 = 0.85 * (1.0 - np.exp(-k_true * t))
        c0 = 1.0 - c1
        eps = 0.02 * (t / t[-1])  # 2% progressive lattice expansion!

        def s0(qv):
            return 1.2 * np.exp(-0.5 * ((qv - 1.70) / 0.32) ** 2) + 0.05

        def s1(qv):
            return 2.6 * np.exp(-0.5 * ((qv - 1.50) / 0.04) ** 2) + 2.0 * np.exp(-0.5 * ((qv - 2.15) / 0.045) ** 2) + 0.05

        Y = np.vstack([c0[i] * s0(q) + c1[i] * s1(q * (1.0 + eps[i])) for i in range(T)])
        Y += rng.normal(0.0, 0.015, size=Y.shape)
        sig = np.full_like(Y, 0.015)

        nmf = compare_standard_nmf_mcr(Y, n_components=2)
        eng = WarpedDifferentiableMCR(n_components=2, kinetic_model="first_order", device="auto")
        res = eng.fit(q, Y, sig, t_coords=t)

        self.assertGreater(res.r2, nmf["r2"])
        self.assertGreater(res.r2, 0.999)
        self.assertAlmostEqual(res.kinetic_params["k"], k_true, delta=0.004)
        c1_mae = float(np.mean(np.abs(res.concentrations_C[:, 1] - c1)))
        self.assertLess(c1_mae, 0.08, f"c1 MAE too high: {c1_mae:.4f}")
        pop_mask = c1 >= 0.15
        ref_idx = int(np.where(pop_mask)[0][0])
        eps_al = res.strain_eps[:, 1] - res.strain_eps[ref_idx, 1] + eps[ref_idx]
        strain_mae_pct = float(np.mean(np.abs(eps_al[pop_mask] - eps[pop_mask]))) * 100.0
        self.assertLess(strain_mae_pct, 0.15, f"strain MAE too high: {strain_mae_pct:.4f}%")

    def test_gui_headless_smoke(self):
        import tkinter as tk
        from synxs2.gui import SynXS2App
        root = tk.Tk()
        root.withdraw()
        try:
            app = SynXS2App(root)
            self.assertEqual(len(app.notebook.tabs()), 8)
        finally:
            root.destroy()

    def test_gui_bilingual_live_switch(self):
        import tkinter as tk
        from synxs2.gui import SynXS2App
        root = tk.Tk()
        root.withdraw()
        try:
            app = SynXS2App(root, lang="en")
            tab0_en = app.notebook.tab(app.notebook.tabs()[0], "text")
            self.assertEqual(tab0_en, "1. Pauw Reduction & Batch")
            n_zh = app.set_language("zh")
            self.assertGreater(n_zh, 80)
            self.assertEqual(app.lang, "zh")
            self.assertEqual(app.notebook.tab(app.notebook.tabs()[0], "text"), "1. 物理还原与批处理")
            self.assertIn("物理可审计", root.title())
            app.toggle_language()
            self.assertEqual(app.lang, "en")
            self.assertEqual(app.notebook.tab(app.notebook.tabs()[0], "text"), tab0_en)
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
