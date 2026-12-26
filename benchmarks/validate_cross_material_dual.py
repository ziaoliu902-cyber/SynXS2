"""Cross-material masked validation on the public APS MgZrCl6 reaction series.

Requires the separately acquired APS archive; reference patterns are used only
for post-fit matching. No absolute size or microstrain ground truth is implied.
"""
import argparse, json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.optimize import linear_sum_assignment
from synxs2.unmixing import DualScalePhysicalMCR

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--device",default="cpu")
    args=ap.parse_args()
    torch.set_num_threads(2)
    source=args.data/"CLR-1-15B-0_saved_iq_df.csv"
    q0=np.loadtxt(source,delimiter=",",max_rows=1)
    raw=np.loadtxt(source,delimiter=",",skiprows=1)
    q=np.linspace(.80,3.60,480)
    frames=np.linspace(0,len(raw)-1,36,dtype=int)
    raw_q=np.vstack([np.interp(q,q0,raw[i]) for i in frames])
    def remove_background(a):
        return np.maximum(np.vstack([y-gaussian_filter1d(minimum_filter1d(y,size=35),sigma=8)
                                      for y in a]),1e-6)
    Y=remove_background(raw_q)  # scoring target only
    def score(y,p,m):
        return float(1-np.sum((y[m]-p[m])**2)/max(np.sum((y[m]-y[m].mean())**2),1e-12))
    rows=[]
    for seed in (2025,2026):
        rng=np.random.default_rng(seed)
        test=np.zeros_like(Y,dtype=bool)
        for i in range(len(Y)):
            for b in rng.choice(30,6,replace=False): test[i,16*b:16*b+16]=True
        train=~test
        raw_filled=np.vstack([np.interp(q,q[m],y[m]) for y,m in zip(raw_q,train)])
        processed=remove_background(raw_filled)
        filled=np.vstack([np.interp(q,q[m],y[m]) for y,m in zip(processed,train)])
        noise=max(float(processed[train].std())*.01,1e-3)
        fit=DualScalePhysicalMCR(n_cryst_components=3,include_amorphous_halo=False,
            include_baseline=True,max_strain=.04,max_size_bins=20,max_microstrain_bins=10,
            n_warmup_rigid=40,n_adam=350,n_lbfgs=60,device=args.device).fit(
            q,filled,sigma_series=np.where(train,noise,noise*1e12),observed_mask=train)
        rng=np.random.default_rng(42)
        C=rng.uniform(.1,1,(len(Y),3)); S=rng.uniform(.1,1,(3,len(q)))*filled.mean()
        for _ in range(400):
            P=C@S+1e-12
            S *= (C.T@(train*filled))/(C.T@(train*P)+1e-12)
            P=C@S+1e-12
            C *= ((train*filled)@S.T)/((train*P)@S.T+1e-12)
        refs=[]
        for fn in ("lambda_0p25Angs_ICSD_ZrCl4_CollCode26049.xy",
                   "lambda_0p25Angs_MgZrCl6_2421152.xy",
                   "lambda_0p25Angs_MgCl2_ICSD_R-3mH_RT_CollCode86439.xy"):
            a=np.loadtxt(args.data/fn)
            qr=4*np.pi/.25*np.sin(np.radians(a[:,0])/2)
            refs.append(gaussian_filter1d(np.interp(q,qr,a[:,1],left=0,right=0),1.5))
        refs=np.asarray(refs)
        specs=fit.crystalline_S_q
        sim=(specs@refs.T)/np.maximum(np.linalg.norm(specs,axis=1)[:,None]*np.linalg.norm(refs,axis=1)[None,:],1e-12)
        rr,cc=linear_sum_assignment(-sim)
        rows.append(dict(seed=seed,dual_holdout_r2=score(Y,fit.I_recon_q,test),
            nmf_holdout_r2=score(Y,C@S,test),reference_cosines={str(c):float(sim[r,c]) for r,c in zip(rr,cc)}))
        print(rows[-1],flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(frames=frames.tolist(),q_range=[.8,3.6],n_q=480,
        note="Reference cosine uses unshifted simulated patterns. No size or microstrain truth.",results=rows),indent=2))
if __name__=="__main__": main()
