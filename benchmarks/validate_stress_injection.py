"""Check stress recovery against known synthetic stress with independent peak generation.

This tests the numerical implementation, not absolute experimental stress accuracy.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from synxs2.reduction import Cake2DResult
from synxs2.reciprocal import decouple_harmonic_wobble_and_stress

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    q=np.linspace(2.5,3.55,420)
    chi=np.linspace(-180,180,180,endpoint=False)
    a=np.radians(chi)
    E,nu=121.,.39
    wl=.168746
    rng=np.random.default_rng(18)
    rows=[]
    for stress in (0.,50.,100.,200.):
        eps=stress*(1+nu)/(2*E*1000)
        signal=np.zeros((len(a),len(q)))+5
        for center,amp,width in ((2.796,120,.022),(3.229,80,.024)):
            geom=np.cos(2*np.arcsin(center*wl/(4*np.pi)))**3
            peak=center+geom*(.008*np.cos(a)-.006*np.sin(a))-center*eps*np.cos(2*(a-np.radians(27)))
            signal+=amp*np.exp(-.5*((q[None,:]-peak[:,None])/width)**2)
        signal+=rng.normal(0,.4,signal.shape)
        cake=Cake2DResult(q=q,chi_deg=chi,intensity_2d=signal,unit="q_A^-1",mask_status="none")
        fit_options = dict(ring_targets=[2.796,3.229],
            hkl_list=[(1,1,1),(2,0,0)],wavelength_A=wl,dist_m=.5,
            youngs_modulus_gpa=E,poisson_ratio=nu,zener_anisotropy=1.,sector_group=3)
        fit = decouple_harmonic_wobble_and_stress(cake, **fit_options)
        if stress == 0:
            constant = decouple_harmonic_wobble_and_stress(
                cake, **fit_options, calibrant_e2=(0., 0.),
                calibrant_covariance=np.eye(2) * 1e-10,
            ).to_dict()["stress_reference"]
            assert constant == {"mode": "constant_harmonic", "e2": [0., 0.],
                                "covariance_supplied": True}
            ring_q = [2.6, 3.4]
            interpolated = decouple_harmonic_wobble_and_stress(
                cake, **fit_options, ring_reference=(
                    np.array(ring_q), np.zeros((2, 2)),
                    np.repeat((np.eye(2) * 1e-10)[None], 2, axis=0),
                ),
            ).to_dict()["stress_reference"]
            assert interpolated == {"mode": "ring_interpolation", "q_Ainv": ring_q}
        payload = fit.to_dict()
        assert payload["stress_quantity"] == "apparent_differential_stress"
        assert payload["stress_reference"] == {"mode": "none"}
        assert payload["delta_sigma_purified_mpa"] == round(fit.delta_sigma_purified_mpa, 2)
        assert abs(stress - fit.delta_sigma_purified_mpa) < 0.5
        rows.append(dict(true_mpa=stress,recovered_mpa=fit.delta_sigma_purified_mpa,
                         error_mpa=fit.delta_sigma_purified_mpa-stress,r2=fit.r2_harmonic_m12))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(rows,indent=2),encoding="utf8")
    print(rows)
if __name__=="__main__": main()
