import unittest
from types import SimpleNamespace
import numpy as np
from synxs2.reduction.pauw_pipeline import ReductionConfig, ReductionResult, integrate_frame, curate_replace_curve


class RevisionTests(unittest.TestCase):
    def test_hidden_values_do_not_change_input(self):
        from benchmarks.run_realdata_groundtruth import prepare_holdout
        q = np.arange(6.)
        y = np.array([q**2, q+2])
        mask = y % 3 != 0
        a = prepare_holdout(q, y, mask)
        y[~mask] = np.nan
        b = prepare_holdout(q, y, mask)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(b).all())

    def test_midpoint(self):
        a = ReductionResult(np.array([.5]), np.array([0.]))
        b = ReductionResult(np.arange(2.), np.ones(2), np.ones(2))
        self.assertAlmostEqual(curate_replace_curve(a,b).sigma_i[0], np.sqrt(.5))

    def test_normalization_and_background(self):
        res = SimpleNamespace(radial=[.5], intensity=[20.], sigma=[2.])
        ai = SimpleNamespace(detector="test", dist=1, wavelength=1e-10, integrate1d=lambda *args, **kw: res)
        cfg = ReductionConfig(monitor_counts=2, monitor_counts_err=.2,
                              bg_q=[0,1], bg_intensity=[2,2], bg_sigma=[1,1])
        out = integrate_frame(np.ones((2,2)), ai, cfg)
        self.assertAlmostEqual(out.sigma_i[0], np.sqrt(2.5))

    def test_q_only_uncertainty_roundtrip(self):
        import tempfile
        from pathlib import Path
        from synxs2.io import export_dat, read_1d_curve
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp)/"test.dat")
            export_dat(path, np.arange(3.), np.ones(3), sigma_q=np.full(3, .02))
            _, _, si, sq, _ = read_1d_curve(path)
            self.assertIsNone(si)
            np.testing.assert_allclose(sq, .02)

    def test_temporal_mask_no_leak(self):
        from synxs2.unmixing.dual_scale_mcr import DualScalePhysicalMCR
        q = np.linspace(1,4,80)
        y = np.array([2+np.exp(-((q-2-i*.01)/.08)**2) for i in range(6)])
        m = np.ones_like(y,dtype=bool)
        m[2:4,22:33] = False
        model = DualScalePhysicalMCR(n_cryst_components=1,device="cpu",n_adam=3,
            n_warmup_rigid=1,n_lbfgs=0,pad_bins=8)
        a = model.fit(q,y,observed_mask=m)
        y[~m] = np.nan
        b = model.fit(q,y,observed_mask=m)
        np.testing.assert_allclose(a.I_recon_q,b.I_recon_q)
        self.assertTrue(np.isnan(a.I_obs_q[~m]).all())

    def test_reference_before_elastic_weighting(self):
        from unittest.mock import patch
        from synxs2.reciprocal import harmonic_stress as h
        angles = np.arange(0,360,6)
        chi = np.deg2rad(angles)
        hkls = [(1,1,1),(2,0,0)]
        targets = [2.8,3.2]
        tracks = []
        for q,hkl in zip(targets,hkls):
            u = h.cubic_xec_factor(hkl,2.8)
            y = q-q*((u*.002+q*.0003)*np.cos(2*chi)+(-u*.001+.0002)*np.sin(2*chi))
            tracks.append(SimpleNamespace(chi_deg=angles,n_valid=len(y),q_peak=y,
                                          q_peak_err=np.full_like(y,.0001)))
        refs = ([2.,4.],[[.0006,.0002],[.0012,.0002]],np.array([np.eye(2)*1e-8]*2))
        with patch.object(h,"extract_ring_azimuthal_profile",side_effect=tracks):
            fit = h.decouple_harmonic_wobble_and_stress(None,ring_targets=targets,
                hkl_list=hkls,ring_reference=refs,dist_m=.5,wavelength_A=.17)
        np.testing.assert_allclose([fit.e2c,fit.e2s],[.002,-.001],atol=1e-9)
        self.assertGreater(fit.delta_sigma_purified_err_mpa,1)
        with self.assertRaises(ValueError):
            h.reference_weights([2,4],[1.9])
