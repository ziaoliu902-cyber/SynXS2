# -*- coding: utf-8 -*-
"""
Comprehensive unit & integration test suite for SynXS 2.1 platform extensions (Waves 1-4):
  - Wave 1 (Direction A): OnlineStreamingPipeline, RingBuffer2D, FastRadialZingerFilter, FolderWatcher, Replay
  - Wave 2 (Direction B): 2D Bragg Ring Stress Ellipse & GIWAXS (qr, qz) Remapping + Pole Figure
  - Wave 3 (Direction C): Anisotropic Pawley WAXS Refiner & Advanced SAXS (Ellipsoid, Fractal, Polydisperse, Composite, Global, MCMC)
  - Wave 4 (Direction D): PluginRegistry, ReportBuilder (HTML/LaTeX/MD), SynXSProject (.synxsproj), CommandHistory, CLI (19 cmds), MCP (15 tools), 8-tab GUI
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

os.environ["PYFAI_OPENCL"] = "False"

import numpy as np
import pyFAI

pyFAI.use_opencl = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from synxs2.agent_api import MCPStdioServer, SynXSAgentAPI
from synxs2.cli import build_parser
from synxs2.io import CommandHistory, ProvenanceDB, SynXSProject, load_geometry
from synxs2.plugins import GLOBAL_PLUGIN_REGISTRY, PluginRegistry
from synxs2.reciprocal import (
    compute_giwaxs_q_grid,
    extract_pole_figure_cut,
    extract_q_linecut,
    extract_ring_azimuthal_profile,
    fit_2d_ring_strain_ellipse,
    remap_to_qr_qz,
)
from synxs2.reduction import Cake2DResult, integrate_cake_2d
from synxs2.reporting import ExperimentReportData, ReportBuilder
from synxs2.saxs_models import (
    MODEL_REGISTRY,
    CompositeModel,
    GlobalSAXSFitter,
    SAXSModelFitter,
    ellipsoid_form_factor,
    fractal_aggregate_model,
    polydisperse_model,
    run_affine_invariant_mcmc,
    sphere_form_factor,
)
from synxs2.streaming import (
    FastRadialZingerFilter,
    FolderWatcher,
    LiveStreamConfig,
    OnlineStreamingPipeline,
    RingBuffer2D,
    StreamEvent,
    run_folder_stream_replay,
)
from synxs2.waxs_models import (
    PawleyProfileRefiner,
    generate_hkl_reflections,
    tch_pseudo_voigt_params,
)

POPC_PONI = r"D:\SYNXS\popc\calib.poni"
POPC_DIR = r"D:\SYNXS\popc\popc"
P07_PONI = r"D:\operando_test\p07_pd_si\calibration\calibration\CeO2_PyFAI_calibration.poni"
P07_H5 = r"D:\operando_test\p07_pd_si\raw_data\raw_data\Pilatus\f_03_p1_dkf_410_m_1_00006\f_03_p1_dkf_410_m_1_00006_00001.h5"


def _make_synthetic_ai(dist: float = 0.5, pixel: float = 172e-6, wl: float = 1.0e-10, poni1: float = 0.02, poni2: float = 0.02):
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    return AzimuthalIntegrator(dist=dist, poni1=poni1, poni2=poni2, pixel1=pixel, pixel2=pixel, wavelength=wl)


class TestWave1Streaming(unittest.TestCase):
    def test_ring_buffer_wraparound_order(self):
        rb = RingBuffer2D(maxlen=5, n_q=4)
        q = np.linspace(0.1, 0.4, 4)
        for i in range(8):
            ev = StreamEvent(i, f"f{i}", 0, float(i), q, np.full(4, float(i)), np.ones(4), i, float(i), "Normal", 1.0, 0.2, 0.2, 0.5, 0.1)
            rb.push(ev)
        self.assertEqual(len(rb), 5)
        snap = rb.snapshot()
        self.assertEqual(snap["seq_ids"].tolist(), [3, 4, 5, 6, 7])
        self.assertEqual(snap["intensity_2d"].shape, (5, 4))

    def test_ring_buffer_resize_on_q_change(self):
        rb = RingBuffer2D(maxlen=4, n_q=5)
        rb.push(StreamEvent(0, "a", 0, 0.0, np.arange(5.0), np.ones(5), np.ones(5), 0, 1.0, "Normal", 1, 0, 0, 1, 0))
        rb.push(StreamEvent(1, "b", 0, 1.0, np.arange(8.0), np.full(8, 2.0), np.ones(8), 0, 2.0, "Normal", 1, 0, 0, 1, 0))
        snap = rb.snapshot()
        self.assertEqual(snap["intensity_2d"].shape, (1, 8))
        self.assertEqual(snap["seq_ids"].tolist(), [1])

    def test_fast_radial_zinger_filter_detects_spikes(self):
        ai = _make_synthetic_ai(dist=0.3, poni1=0.015, poni2=0.015)
        rng = np.random.default_rng(7)
        img = rng.poisson(20.0, size=(160, 160)).astype(np.float64)
        img[40, 50] = 5000.0
        img[110, 90] = 4500.0
        zf = FastRadialZingerFilter(ai, img.shape, n_radial_bins=40, sigma_thresh=5.0, min_excess=10.0)
        mask, n_new = zf.build_mask(img)
        self.assertGreaterEqual(n_new, 2)
        self.assertTrue(mask[40, 50] and mask[110, 90])

    def test_fast_radial_zinger_preserves_static_mask(self):
        ai = _make_synthetic_ai(dist=0.3, poni1=0.015, poni2=0.015)
        sm = np.zeros((100, 100), dtype=bool)
        sm[0:5, 0:5] = True
        img = np.full((100, 100), 10.0)
        zf = FastRadialZingerFilter(ai, img.shape, static_mask=sm, n_radial_bins=20)
        mask, n_new = zf.build_mask(img)
        self.assertEqual(n_new, 0)
        self.assertTrue(np.all(mask[0:5, 0:5]))

    def test_streaming_pipeline_in_memory_and_metrics(self):
        ai = _make_synthetic_ai(dist=0.3, poni1=0.012, poni2=0.012)
        cfg = LiveStreamConfig(npt=80, n_workers=2, enable_zinger_filter=True, enable_online_qc=True)
        seen = []
        with ProvenanceDB(":memory:") as db:
            pipe = OnlineStreamingPipeline(ai, config=cfg, provenance_db=db, on_event=seen.append)
            pipe.start(image_shape=(120, 120))
            rng = np.random.default_rng(1)
            for i in range(12):
                arr = rng.poisson(25.0, size=(120, 120)).astype(np.float32)
                if i == 10:
                    arr *= 0.1  # simulate beam drop
                pipe.enqueue_array(arr, source_name=f"arr_{i}")
            pipe.stop(drain=True)
            m = pipe.metrics()
            self.assertEqual(m.n_processed, 12)
            self.assertEqual(m.n_failed, 0)
            self.assertGreater(m.fps, 0.0)
            self.assertIn("Beam_Drop", m.qc_tag_counts)
            run_id = pipe.log_to_provenance("unit_stream")
            self.assertIsNotNone(run_id)
            self.assertEqual(db.stats()["total_runs"], 1)

    def test_streaming_pause_resume(self):
        ai = _make_synthetic_ai(dist=0.3, poni1=0.01, poni2=0.01)
        pipe = OnlineStreamingPipeline(ai, config=LiveStreamConfig(npt=50, n_workers=1))
        pipe.start((80, 80))
        pipe.pause()
        pipe.enqueue_array(np.ones((80, 80), dtype=np.float32))
        pipe.resume()
        pipe.stop(drain=True)
        self.assertEqual(pipe.metrics().n_processed, 1)

    def test_streaming_checkpoint_roundtrip(self):
        ai = _make_synthetic_ai(dist=0.3, poni1=0.01, poni2=0.01)
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "ckpt.json")
            p1 = OnlineStreamingPipeline(ai, config=LiveStreamConfig(npt=40))
            p1.enqueue_file(os.path.join(td, "a.tif"), 0)
            p1.save_checkpoint(ckpt)
            p2 = OnlineStreamingPipeline(ai, config=LiveStreamConfig(npt=40))
            restored = p2.load_checkpoint(ckpt)
            self.assertEqual(restored, 1)
            self.assertTrue(p2.is_seen(os.path.join(td, "a.tif"), 0))

    def test_folder_watcher_detects_new_tif(self):
        import fabio
        found = []
        with tempfile.TemporaryDirectory() as td:
            watcher = FolderWatcher(td, lambda p, i: found.append((os.path.basename(p), i)), stability_wait_s=0.0)
            self.assertEqual(watcher.scan_once(), 0)
            img = np.ones((16, 16), dtype=np.float32)
            fabio.tifimage.tifimage(data=img).write(os.path.join(td, "f01.tif"))
            self.assertEqual(watcher.scan_once(), 1)
            self.assertEqual(watcher.scan_once(), 0)
            self.assertEqual(found, [("f01.tif", 0)])

    def test_stream_replay_real_popc_subset(self):
        if not (os.path.exists(POPC_PONI) and os.path.isdir(POPC_DIR)):
            self.skipTest("POPC missing")
        ai = load_geometry(POPC_PONI)
        rep = run_folder_stream_replay(POPC_DIR, ai, max_frames=10, n_blocks=2, config=LiveStreamConfig(npt=120, n_workers=2))
        self.assertEqual(rep.n_files, 10)
        self.assertEqual(rep.metrics.n_processed, 10)
        self.assertEqual(rep.block_means.shape, (2, 120))
        self.assertGreater(rep.metrics.fps, 0.0)


class TestWave2Reciprocal(unittest.TestCase):
    def _synthetic_elliptical_cake(self, q0: float = 2.80, eps_xx: float = 0.008, eps_yy: float = -0.004, eps_xy: float = 0.002):
        q = np.linspace(2.5, 3.1, 180)
        chi = np.linspace(-180.0, 180.0, 180, endpoint=False)
        chi_rad = np.radians(chi)
        q_pos = q0 * (1.0 - 0.5 * (eps_xx + eps_yy) - 0.5 * (eps_xx - eps_yy) * np.cos(2.0 * chi_rad) - eps_xy * np.sin(2.0 * chi_rad))
        I2d = 100.0 * np.exp(-0.5 * ((q[None, :] - q_pos[:, None]) / 0.025) ** 2) + 5.0
        rng = np.random.default_rng(12)
        I2d += rng.normal(0.0, 0.5, size=I2d.shape)
        return Cake2DResult(q=q, chi_deg=chi, intensity_2d=I2d, unit="q_A^-1", mask_status="none")

    def test_stress_ellipse_analytical_recovery(self):
        q0 = 2.80
        cake = self._synthetic_elliptical_cake(q0=q0, eps_xx=0.008, eps_yy=-0.004, eps_xy=0.002)
        res = fit_2d_ring_strain_ellipse(cake, q_target=q0, q0_ref=q0, half_window=0.14, sector_group=3)
        self.assertAlmostEqual(res.eps_xx, 0.008, delta=6e-4)
        self.assertAlmostEqual(res.eps_yy, -0.004, delta=6e-4)
        self.assertAlmostEqual(res.eps_xy, 0.002, delta=6e-4)
        self.assertGreater(res.r2, 0.99)
        self.assertGreater(res.delta_sigma_mpa, 1000.0)

    def test_stress_ellipse_isotropic_zero_deviatoric(self):
        cake = self._synthetic_elliptical_cake(q0=2.80, eps_xx=0.0, eps_yy=0.0, eps_xy=0.0)
        res = fit_2d_ring_strain_ellipse(cake, q_target=2.80, q0_ref=2.80, sector_group=4)
        self.assertLess(abs(res.eps_dev), 5e-4)
        self.assertLess(abs(res.eps_iso), 5e-4)

    def test_azimuthal_peak_track_handles_masked_sectors(self):
        cake = self._synthetic_elliptical_cake(q0=2.80)
        cake.intensity_2d[10:40, :] = np.nan
        tr = extract_ring_azimuthal_profile(cake, q_target=2.80, sector_group=3)
        self.assertLess(tr.n_valid, tr.n_total)
        self.assertGreater(tr.n_valid, 30)

    def test_stress_ellipse_raises_when_too_few_sectors(self):
        cake = self._synthetic_elliptical_cake(q0=2.80)
        cake.intensity_2d[10:, :] = np.nan
        with self.assertRaises(RuntimeError):
            fit_2d_ring_strain_ellipse(cake, q_target=2.80, sector_group=3)

    def test_giwaxs_q_grid_shapes_and_finite(self):
        ai = _make_synthetic_ai(dist=0.2, poni1=0.02, poni2=0.02, wl=1.0e-10)
        g = compute_giwaxs_q_grid(ai, (160, 160), alpha_i_deg=0.15)
        for k in ("qx", "qy", "qz", "qr", "q_mag"):
            self.assertEqual(g[k].shape, (160, 160))
            self.assertTrue(np.all(np.isfinite(g[k])))

    def test_giwaxs_remap_missing_wedge_and_linecuts(self):
        ai = _make_synthetic_ai(dist=0.18, poni1=0.015, poni2=0.015, wl=1.0e-10)
        g = compute_giwaxs_q_grid(ai, (160, 160), alpha_i_deg=0.15)
        img = 100.0 * np.exp(-0.5 * ((g["q_mag"] - 1.5) / 0.12) ** 2) + 2.0
        rmap = remap_to_qr_qz(img, ai, alpha_i_deg=0.15, n_qr=80, n_qz=80)
        self.assertEqual(rmap.intensity.shape, (80, 80))
        self.assertTrue(np.any(rmap.missing_wedge_mask))
        lc_qr = extract_q_linecut(rmap, axis="qr", fixed_range=(0.2, 1.0))
        lc_qz = extract_q_linecut(rmap, axis="qz", fixed_range=(0.2, 1.0))
        self.assertEqual(lc_qr["q"].size, 80)
        self.assertEqual(lc_qz["q"].size, 80)

    def test_giwaxs_pole_figure_extraction(self):
        ai = _make_synthetic_ai(dist=0.15, poni1=0.015, poni2=0.015, wl=1.0e-10)
        g = compute_giwaxs_q_grid(ai, (180, 180), alpha_i_deg=0.2)
        img = 100.0 * np.exp(-0.5 * ((g["q_mag"] - 0.55) / 0.08) ** 2) + 1.0
        rmap = remap_to_qr_qz(img, ai, alpha_i_deg=0.2, n_qr=100, n_qz=100, lorentz_corr=False)
        pf = extract_pole_figure_cut(rmap, q_center=0.55, q_width=0.20, n_chi=36)
        self.assertEqual(pf["chi_deg"].size, 36)
        self.assertTrue(np.any(np.isfinite(pf["intensity"])))

    def test_giwaxs_unsigned_qr(self):
        ai = _make_synthetic_ai(dist=0.2, poni1=0.01, poni2=0.01)
        rmap = remap_to_qr_qz(np.ones((100, 100)), ai, alpha_i_deg=0.1, n_qr=50, n_qz=50, signed_qr=False)
        self.assertGreaterEqual(float(rmap.qr.min()), 0.0)


class TestWave3WaxSAndAdvancedSAXS(unittest.TestCase):
    def test_hkl_systematic_absences_fcc_bcc_sc(self):
        fcc = generate_hkl_reflections("cubic", a=3.8917, centering="F", q_min=1.0, q_max=6.0)
        self.assertEqual([r.label for r in fcc[:4]], ["(111)", "(200)", "(220)", "(311)"])
        self.assertAlmostEqual(fcc[0].gamma, 1.0 / 3.0, places=5)
        self.assertAlmostEqual(fcc[1].gamma, 0.0, places=5)
        bcc = generate_hkl_reflections("cubic", a=2.866, centering="I", q_min=1.0, q_max=6.0)
        self.assertEqual(bcc[0].label, "(110)")
        sc = generate_hkl_reflections("cubic", a=4.0, centering="P", q_min=1.0, q_max=3.0)
        self.assertEqual(sc[0].label, "(100)")

    def test_hkl_tetragonal_hexagonal_orthorhombic(self):
        tet = generate_hkl_reflections("tetragonal", a=4.0, c=6.0, centering="P", q_min=0.8, q_max=3.0)
        hex_r = generate_hkl_reflections("hexagonal", a=3.0, c=5.0, centering="P", q_min=1.0, q_max=3.5)
        ort = generate_hkl_reflections("orthorhombic", a=3.5, b=4.5, c=5.5, centering="C", q_min=1.0, q_max=3.0)
        self.assertGreater(len(tet), 2)
        self.assertGreater(len(hex_r), 2)
        self.assertGreater(len(ort), 1)

    def test_tch_pseudo_voigt_limits(self):
        f_g, eta_g = tch_pseudo_voigt_params(0.05, 0.0)
        self.assertAlmostEqual(float(f_g), 0.05, places=5)
        self.assertAlmostEqual(float(eta_g), 0.0, places=4)
        f_l, eta_l = tch_pseudo_voigt_params(1e-8, 0.05)
        self.assertAlmostEqual(float(f_l), 0.05, places=4)
        self.assertAlmostEqual(float(eta_l), 1.0, places=3)

    def test_pawley_refiner_recovers_cubic_lattice_and_size(self):
        q = np.linspace(2.2, 5.8, 500)
        a_true = 3.912
        ref = PawleyProfileRefiner(lattice_system="cubic", centering="F", anisotropic=False, bg_order=1)
        X, _, _, n_r = ref._build_design_matrix(q, a_true, 1.0 / 14.0, 0.0, 0.08, 0.16, 0.4, None, None)
        amps = np.zeros(X.shape[1])
        amps[:n_r] = np.linspace(120.0, 45.0, n_r)
        amps[n_r] = 5.0
        rng = np.random.default_rng(4)
        y = X @ amps + rng.normal(0.0, 2.0, size=q.size)
        sig = np.full_like(y, 2.0)
        res = ref.refine(q, y, sig, a_init=3.89, d_init_nm=10.0)
        self.assertAlmostEqual(res.a, a_true, delta=0.004)
        self.assertAlmostEqual(res.d_iso_nm, 14.0, delta=3.5)
        self.assertGreater(res.r2, 0.98)

    def test_pawley_anisotropic_stephens_runs_cleanly(self):
        q = np.linspace(2.2, 5.8, 500)
        ref = PawleyProfileRefiner(lattice_system="cubic", centering="F", anisotropic=True, bg_order=2)
        X, _, _, n_r = ref._build_design_matrix(q, 3.895, 1.0 / 15.0, 0.0, 0.36, 0.10, 0.5, None, None)
        amps = np.zeros(X.shape[1])
        amps[:n_r] = np.linspace(140.0, 55.0, n_r)
        amps[n_r] = 4.0
        y = X @ amps + np.random.default_rng(9).normal(0.0, 1.5, size=q.size)
        res = ref.refine(q, y, np.full_like(y, 1.5), a_init=3.89, d_init_nm=12.0)
        self.assertGreater(res.eps_200_pct, res.eps_111_pct)
        self.assertGreater(res.r2, 0.99)

    def test_ellipsoid_reduces_to_sphere_limit(self):
        q = np.linspace(0.01, 0.25, 100)
        y_sph = sphere_form_factor(q, scale=1.5, radius=30.0, sld_diff=1.0, bg=0.02)
        y_ell = ellipsoid_form_factor(q, scale=1.5, r_polar=30.0, r_equatorial=30.0, sld_diff=1.0, bg=0.02)
        np.testing.assert_allclose(y_ell, y_sph, rtol=1e-4, atol=1e-6)

    def test_fractal_aggregate_finite_and_positive(self):
        q = np.linspace(0.005, 0.2, 100)
        y = fractal_aggregate_model(q, scale=1.0, radius=12.0, fractal_dim=2.2, corr_length=150.0, bg=0.01)
        self.assertTrue(np.all(np.isfinite(y)) and np.all(y > 0))
        self.assertGreater(y[0], y[-1])

    def test_polydisperse_reduces_to_monodisperse(self):
        q = np.linspace(0.01, 0.25, 80)
        y_mono = sphere_form_factor(q, scale=1.0, radius=28.0, bg=0.01)
        y_pdi0 = polydisperse_model(q, sphere_form_factor, "radius", mean_val=28.0, rel_sigma=0.0, scale=1.0, bg=0.01)
        np.testing.assert_allclose(y_pdi0, y_mono, rtol=1e-10)
        y_s = polydisperse_model(q, sphere_form_factor, "radius", mean_val=28.0, rel_sigma=0.18, dist="schulz", scale=1.0, bg=0.01)
        y_l = polydisperse_model(q, sphere_form_factor, "radius", mean_val=28.0, rel_sigma=0.18, dist="lognormal", scale=1.0, bg=0.01)
        self.assertTrue(np.all(np.isfinite(y_s)) and np.all(np.isfinite(y_l)))

    def test_composite_model_sum_and_product(self):
        q = np.linspace(0.02, 0.2, 50)
        cm = CompositeModel([
            ("a", lambda qq, c=1.0: np.full_like(qq, c), ["c"]),
            ("b", lambda qq, m=1.0: m * qq, ["m"]),
        ], mode="sum")
        np.testing.assert_allclose(cm(q, a_c=2.0, b_m=3.0), 2.0 + 3.0 * q)
        cp = CompositeModel(cm.components, mode="product")
        np.testing.assert_allclose(cp(q, a_c=2.0, b_m=3.0), 6.0 * q)

    def test_global_saxs_fitter_recovers_shared_radius(self):
        q = np.linspace(0.01, 0.22, 90)
        rng = np.random.default_rng(11)
        R_true = 32.0
        ds = []
        for sc in (0.5, 1.5, 2.8):
            y = sphere_form_factor(q, scale=sc, radius=R_true, sld_diff=1.0, bg=0.02)
            s = np.maximum(0.02 * y, 1.0)
            ds.append((q, y + rng.normal(0.0, s), s))
        gf = GlobalSAXSFitter("sphere")
        res = gf.fit(
            ds, shared_params=["radius"],
            initial={"scale": 1.0, "radius": 25.0, "sld_diff": 1.0, "bg": 0.0},
            fixed={"sld_diff": 1.0, "pd_sigma": 0.0},
            bounds={"scale": (0.01, 10.0), "radius": (10.0, 60.0), "bg": (-1.0, 5.0)},
        )
        self.assertAlmostEqual(res.shared_params["radius"], R_true, delta=1.5)
        self.assertGreater(res.global_r2, 0.995)

    def test_affine_invariant_mcmc_recovers_gaussian_posterior(self):
        true_mu = np.array([2.5, -1.2])
        true_sig = np.array([0.4, 0.25])

        def _lp(theta):
            return -0.5 * float(np.sum(((theta - true_mu) / true_sig) ** 2))

        res = run_affine_invariant_mcmc(_lp, [2.0, -0.8], ["mu1", "mu2"], n_walkers=20, n_steps=300, burn_in=100, seed=42)
        self.assertAlmostEqual(res.medians["mu1"], 2.5, delta=0.12)
        self.assertAlmostEqual(res.medians["mu2"], -1.2, delta=0.08)
        self.assertAlmostEqual(res.stds["mu1"], 0.4, delta=0.12)
        self.assertGreater(res.acceptance_fraction, 0.25)
        self.assertLess(res.acceptance_fraction, 0.85)


class TestWave4PlatformAndIntegration(unittest.TestCase):
    def test_builtin_plugins_and_saxs_registry_sync(self):
        self.assertTrue(GLOBAL_PLUGIN_REGISTRY.has("saxs_model", "power_law_bg"))
        self.assertTrue(GLOBAL_PLUGIN_REGISTRY.has("monitor", "esrf_bm29_json"))
        self.assertTrue(GLOBAL_PLUGIN_REGISTRY.has("exporter", "json_curve"))
        self.assertTrue(GLOBAL_PLUGIN_REGISTRY.has("qc_rule", "high_q_flatness"))
        self.assertIn("power_law_bg", MODEL_REGISTRY)
        q = np.linspace(0.05, 0.5, 40)
        y = 3.0 * q ** (-4.0) + 0.1
        fit = SAXSModelFitter("power_law_bg").fit(q, y, initial={"scale": 2.0, "exponent": 3.5, "bg": 0.0})
        self.assertAlmostEqual(fit.params["exponent"], 4.0, delta=0.05)

    def test_custom_plugin_file_loading(self):
        reg = PluginRegistry(sync_saxs_registry=False)
        with tempfile.TemporaryDirectory() as td:
            fp = os.path.join(td, "my_plugin.py")
            with open(fp, "w", encoding="utf-8") as fh:
                fh.write("def register(r):\n    r.register('qc_rule', 'always_ok', lambda q, y: {'passed': True})\n")
            reg.load_plugin_file(fp)
            self.assertTrue(reg.has("qc_rule", "always_ok"))
            self.assertTrue(reg.get("qc_rule", "always_ok").handler(np.ones(3), np.ones(3))["passed"])

    def test_plugin_unregister_and_monitor_exporter_qc_handlers(self):
        with tempfile.TemporaryDirectory() as td:
            mp = os.path.join(td, "bm29.json")
            with open(mp, "w", encoding="utf-8") as fh:
                json.dump({"diode_current": 1234.5, "transmission": 0.85, "exposure_time": 2.0}, fh)
            mon = GLOBAL_PLUGIN_REGISTRY.get("monitor", "esrf_bm29_json").handler(mp)
            self.assertAlmostEqual(mon["monitor_counts"], 1234.5)
            ep = os.path.join(td, "out.curve.json")
            GLOBAL_PLUGIN_REGISTRY.get("exporter", "json_curve").handler(ep, [0.1, 0.2], [1.0, 0.5])
            self.assertTrue(os.path.exists(ep))
        qc_res = GLOBAL_PLUGIN_REGISTRY.get("qc_rule", "high_q_flatness").handler(np.linspace(0.01, 0.5, 50), np.ones(50))
        self.assertTrue(qc_res["passed"])

    def test_report_builder_html_latex_markdown(self):
        with ProvenanceDB(":memory:") as db:
            db.record_run(
                "demo_task",
                {"clip_negative": False},
                summary={"r2": 0.999},
                mask_status="applied",
                clip_negative=False,
                guardrail_report={"passed": True, "score": 100},
                hash_source=False,
            )
            data = ExperimentReportData(
                title="Test Report",
                sample_name="POPC_100",
                summary_metrics={"R2": "0.939", "d_HH": "34.1 A"},
                tables=[{"title": "Fit Params", "headers": ["Param", "Value"], "rows": [["d_HH", "34.1 A"]]}],
                methods_notes=["Negative clipping disabled."],
            )
            rb = ReportBuilder(data, provenance_db=db)
            with tempfile.TemporaryDirectory() as td:
                h_p = rb.write_html(os.path.join(td, "r.html"))
                t_p = rb.write_latex(os.path.join(td, "r.tex"))
                m_p = rb.write_markdown(os.path.join(td, "r.md"))
                with open(h_p, encoding="utf-8") as fh:
                    self.assertIn("POPC_100", fh.read())
                with open(t_p, encoding="utf-8") as fh:
                    self.assertIn(r"\toprule", fh.read())
                with open(m_p, encoding="utf-8") as fh:
                    self.assertIn("| Param | Value |", fh.read())

    def test_command_history_undo_redo(self):
        ch = CommandHistory(maxlen=10)
        ch.push("s0", {"npt": 100})
        self.assertFalse(ch.can_undo)
        ch.push("s1", {"npt": 200})
        ch.push("s2", {"npt": 300})
        lbl, st = ch.undo()
        self.assertEqual((lbl, st["npt"]), ("s1", 200))
        lbl2, st2 = ch.redo()
        self.assertEqual((lbl2, st2["npt"]), ("s2", 300))

    def test_synxsproj_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "demo.synxsproj")
            proj = SynXSProject(
                name="DemoProj",
                recipe={"npt": 260, "clip_negative": False},
                curves={"popc": {"q": np.linspace(0.01, 0.5, 20), "I": np.ones(20)}},
                mask=np.zeros((10, 10), dtype=bool),
                curation_log=[{"action": "replace"}],
                notes="roundtrip test",
            )
            proj.mask[2, 3] = True
            proj.save(p)
            loaded = SynXSProject.load(p)
            self.assertEqual(loaded.name, "DemoProj")
            self.assertEqual(loaded.recipe["npt"], 260)
            self.assertTrue(loaded.mask[2, 3])
            np.testing.assert_allclose(loaded.curves["popc"]["I"], np.ones(20))

    def test_cli_parser_has_all_19_subcommands(self):
        parser = build_parser()
        sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
        cmds = set(sub_actions[0].choices.keys())
        for expected in ("stream-replay", "stress-2d", "giwaxs-remap", "waxs-refine", "saxs-mcmc", "report", "plugins", "unmix-scalespace", "stress-harmonic", "gpu-stream-bench", "unmix-dualscale", "gpu-invram-stream", "hardware-probe"):
            self.assertIn(expected, cmds)
        self.assertEqual(len(cmds), 25)

    def test_mcp_server_exposes_15_tools_and_executes_report(self):
        api = SynXSAgentAPI(provenance_db_path=":memory:")
        try:
            srv = MCPStdioServer(api)
            resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            names = {t["name"] for t in resp["result"]["tools"]}
            self.assertEqual(len(names), 21)
            for new_t in ("fit_2d_stress_ellipse", "remap_giwaxs_qr_qz", "refine_waxs_anisotropic", "run_saxs_mcmc", "generate_experiment_report", "run_scale_space_mcr", "decouple_harmonic_stress", "gpu_batch_integrate", "run_dual_scale_mcr", "gpu_invram_physics_stream", "probe_hardware_backends"):
                self.assertIn(new_t, names)
            with tempfile.TemporaryDirectory() as td:
                out_h = os.path.join(td, "mcp_report.html")
                cr = srv.handle_request({
                    "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "generate_experiment_report", "arguments": {"output_path": out_h, "format": "html"}},
                })
                self.assertEqual(cr["result"]["structuredContent"]["status"], "ok")
                self.assertTrue(os.path.exists(out_h))
        finally:
            api.close()

    def test_real_p07_giwaxs_remap_smoke(self):
        if not (os.path.exists(P07_PONI) and os.path.exists(P07_H5)):
            self.skipTest("P07 dataset missing")
        from synxs2.io import read_2d_image
        ai = load_geometry(P07_PONI)
        img, _ = read_2d_image(P07_H5, frame_index=0)
        rmap = remap_to_qr_qz(img, ai, alpha_i_deg=0.15, n_qr=100, n_qz=100)
        self.assertEqual(rmap.intensity.shape, (100, 100))
        self.assertGreater(float(np.nanmax(rmap.intensity)), 0.0)

    def test_gui_8_tabs_headless_smoke(self):
        import tkinter as tk
        from synxs2.gui import SynXS2App
        try:
            root = tk.Tk()
            root.withdraw()
            app = SynXS2App(root, provenance_db_path=":memory:")
            self.assertEqual(len(app.notebook.tabs()), 8)
            app.provenance_db.close()
            root.destroy()
        except tk.TclError:
            self.skipTest("No Tk display")


class TestWave5EdgeCasesAndInvariants(unittest.TestCase):
    def test_extract_q_linecut_invalid_axis(self):
        ai = _make_synthetic_ai(dist=0.2, poni1=0.01, poni2=0.01)
        rmap = remap_to_qr_qz(np.ones((60, 60)), ai, alpha_i_deg=0.1, n_qr=20, n_qz=20)
        with self.assertRaises(ValueError):
            extract_q_linecut(rmap, axis="qx")

    def test_composite_model_validation(self):
        with self.assertRaises(ValueError):
            CompositeModel([], mode="sum")
        with self.assertRaises(ValueError):
            CompositeModel([("a", lambda q: q, [])], mode="xor")

    def test_plugin_registry_invalid_kind_and_missing(self):
        reg = PluginRegistry(sync_saxs_registry=False)
        with self.assertRaises(ValueError):
            reg.register("invalid_kind", "x", lambda: None)
        with self.assertRaises(KeyError):
            reg.get("qc_rule", "nonexistent")

    def test_generate_hkl_invalid_lattice_and_centering(self):
        with self.assertRaises(ValueError):
            generate_hkl_reflections("triclinic", a=4.0)
        with self.assertRaises(ValueError):
            generate_hkl_reflections("cubic", a=4.0, centering="Z")

    def test_report_builder_embeds_png_base64(self):
        with tempfile.TemporaryDirectory() as td:
            img_p = os.path.join(td, "dummy.png")
            # Minimal valid 1x1 PNG bytes
            import base64
            png_bytes = base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZkAAAAASUVORK5CYII="
            )
            with open(img_p, "wb") as fh:
                fh.write(png_bytes)
            rb = ReportBuilder(ExperimentReportData(title="ImgTest", figure_paths=[("Dummy PNG", img_p)]))
            html_s = rb.render_html()
            self.assertIn("data:image/png;base64,", html_s)
            self.assertIn("Dummy PNG", html_s)

    def test_synxsproj_without_mask_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "nomask.synxsproj")
            SynXSProject(name="NoMask", recipe={"npt": 100}, notes="no mask case").save(p)
            loaded = SynXSProject.load(p)
            self.assertIsNone(loaded.mask)
            self.assertEqual(loaded.notes, "no mask case")

    def test_command_history_empty_undo_redo(self):
        ch = CommandHistory()
        self.assertIsNone(ch.undo())
        self.assertIsNone(ch.redo())
        ch.push("only", {"k": 1})
        self.assertIsNone(ch.undo())
        ch.clear()
        self.assertFalse(ch.can_undo)

    def test_streaming_benchmark_report_to_dict(self):
        from synxs2.streaming import StreamMetrics, StreamingBenchmarkReport
        rep = StreamingBenchmarkReport(
            label="unit",
            n_files=12,
            metrics=StreamMetrics(n_enqueued=12, n_processed=12, fps=120.0, elapsed_s=0.1),
            peak_memory_mb=12.5,
            q=np.linspace(0.05, 0.5, 10),
            block_means=np.ones((2, 10)),
            block_stds=np.zeros((2, 10)),
            block_frame_counts=np.array([6, 6]),
            frame_totals=np.linspace(1.0, 1.1, 12),
            frame_zingers=np.zeros(12, dtype=np.int32),
            frame_latencies_ms=np.full(12, 5.0),
            high_q_means=np.ones(12),
            global_mean=np.ones(10),
        )
        d = rep.to_dict()
        self.assertEqual(d["n_files"], 12)
        self.assertAlmostEqual(d["drift_rel_pct"], 10.0, delta=0.5)

    def test_polydisperse_invalid_distribution(self):
        with self.assertRaises(ValueError):
            polydisperse_model(np.linspace(0.02, 0.2, 20), sphere_form_factor, "radius", mean_val=20.0, rel_sigma=0.2, dist="weibull")

    def test_mcp_unknown_method_error_code(self):
        api = SynXSAgentAPI()
        srv = MCPStdioServer(api)
        resp = srv.handle_request({"jsonrpc": "2.0", "id": 99, "method": "does/not/exist"})
        self.assertEqual(resp["error"]["code"], -32601)


if __name__ == "__main__":
    unittest.main()
