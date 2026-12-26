import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from synxs2.io import load_geometry,load_mask,read_2d_image
from synxs2.reduction.gpu_csr_integrator import TorchCSRIntegrator
from synxs2.reduction.hardware_backends import ZeroCopyOpenCLIntegrator

def main(root):
    ai=load_geometry(str(root/'calib.poni'))
    mask=load_mask(str(root/'mask.edf'))
    files=sorted((root/'popc').glob('*.tif'))[:128]
    start=time.perf_counter()
    x=np.stack([read_2d_image(str(p))[0] for p in files])
    results={'read_s':time.perf_counter()-start,'frames':len(x)}
    mask = np.logical_or(mask, np.any(x < 0,axis=0))
    results["excluded_negative_locations"] = int(np.any(x < 0,axis=0).sum())
    def reference():
        r=[ai.integrate1d(im,260,unit='q_A^-1',mask=mask,method=('bbox','csr','cython'),
            polarization_factor=.95,correctSolidAngle=True,error_model='poisson') for im in x]
        return np.stack([v.intensity for v in r]), np.stack([v.sigma for v in r])
    def measure(fn,key):
        fn()
        times=[]
        for _ in range(3):
            t=time.perf_counter()
            y=fn()
            times.append(time.perf_counter()-t)
        results[key]={'fps':len(x)/np.median(times),'seconds':times}
        return y
    ref=measure(reference,'pyFAI')
    for device in ['cuda','igpu','cpu']:
        obj=(ZeroCopyOpenCLIntegrator(ai,x.shape[1:],mode='1d',npt=260,static_mask=mask,device_preference=device)
             if device=='igpu' else TorchCSRIntegrator(ai,x.shape[1:],static_mask=mask,device=device))
        def run():
            r=obj.integrate_batch(x,enable_gpu_zinger=False)
            return r.intensity,r.sigma_i
        out=measure(run,device)
        if device == 'cpu':
            def cpu_single():
                rows = [obj.integrate_batch(frame[None], enable_gpu_zinger=False) for frame in x]
                return tuple(np.concatenate([getattr(row, name) for row in rows])
                             for name in ('intensity', 'sigma_i'))
            single = measure(cpu_single, 'synxs_cpu_single')
            for a, b in zip(single, out):
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
        if device == 'cuda':
            sparse = obj.integrate_batch(x[:16], enable_gpu_zinger=True)
            dense = obj.integrate_batch(x[:16], enable_gpu_zinger=True, force_dense_den=True)
            np.testing.assert_array_equal(sparse.n_zingers, dense.n_zingers)
            results['dynamic_mask_check'] = {'zingers': int(sparse.n_zingers.sum())}
            assert results['dynamic_mask_check']['zingers'] > 0
            for name in ('intensity', 'sigma_i'):
                a, b = getattr(sparse, name), getattr(dense, name)
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)
                results['dynamic_mask_check'][name + '_max_abs'] = float(np.max(np.abs(a-b)))
        for name,a,b in zip(['I','sigma'],out,ref):
            results[device][name+'_relative_l2']=float(np.linalg.norm(a-b)/np.linalg.norm(b))
            results[device][name+'_max_abs']=float(np.max(abs(a-b)))
        first=x[:1].astype(float)
        before=obj.integrate_batch(first,enable_gpu_zinger=False).intensity.copy()
        bad=first.copy()
        bad[:,100:110,100:110]=np.nan
        obj.integrate_batch(bad,enable_gpu_zinger=True)
        after=obj.integrate_batch(first,enable_gpu_zinger=False).intensity
        np.testing.assert_allclose(after,before,rtol=1e-6,atol=1e-6)
    print(json.dumps(results,indent=2))
    Path(__file__).with_name('results').joinpath('matched_paired.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    main(Path(sys.argv[1] if len(sys.argv)>1 else 'D:/SYNXS/popc'))
