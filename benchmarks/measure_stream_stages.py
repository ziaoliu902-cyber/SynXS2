"""Measure isolated read, host-view, H2D and CUDA compute latency on real TIFFs.

Stages are serialized. The sum is not an overlapped end-to-end time.
"""
import argparse, json, time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from synxs2.io import load_geometry, load_mask
from synxs2.reduction import TorchCSRIntegrator
from synxs2.streaming.replay_bench import _probe_raw_tiff_strip, run_gpu_batch_stream_replay

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True,help="Directory with calib.poni, mask.edf and popc/")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--stages-only",action="store_true")
    args=ap.parse_args()
    folder=args.root/"popc"
    files=sorted(folder.glob("*.tif"))[:1024]
    if len(files)<256: raise SystemExit("At least 256 frames required")
    ai=load_geometry(str(args.root/"calib.poni"))
    mask=load_mask(str(args.root/"mask.edf"))
    import random
    rows=[]
    if not args.stages_only:
        for rep in range(3):
            sizes=[64,128,256]
            random.Random(71+rep).shuffle(sizes)
            for bs in sizes:
                for f in files: f.read_bytes()
                r=run_gpu_batch_stream_replay(str(folder),ai,static_mask=mask,backend="cuda",
                    max_frames=len(files),batch_size=bs,io_workers=8,use_pinned_double_buffer=False,measure_extras=False)
                rows.append(dict(rep=rep,batch=bs,fps=r["end_to_end_fps"],seconds=r["total_elapsed_s"],
                                 zingers=r["total_zingers_masked"],cache="pre-read; residency unverified"))
    meta=_probe_raw_tiff_strip(str(files[0]))
    if meta is None: raise RuntimeError("Raw TIFF required")
    size,offset,_,(h,w),dtype=meta
    obj=TorchCSRIntegrator(ai,(h,w),npt=260,polarization_factor=.95,static_mask=mask,device="cuda")
    stage=[]
    for rep in range(5):
        t=time.perf_counter()
        a=np.empty((64,h,w),dtype=dtype)
        allocation=time.perf_counter()-t
        t=time.perf_counter()
        for i,f in enumerate(files[:64]):
            if f.stat().st_size!=size: raise RuntimeError("TIFF layout changed")
            with f.open("rb") as stream:
                stream.seek(offset)
                if stream.readinto(a[i].data)!=a[i].nbytes: raise IOError(f)
        read=time.perf_counter()-t
        t=time.perf_counter()
        host=torch.from_numpy(a)
        prepare=time.perf_counter()-t
        torch.cuda.synchronize()
        t=time.perf_counter()
        dev=host.to("cuda")
        torch.cuda.synchronize()
        transfer_wall=time.perf_counter()-t
        e0,e1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        e0.record()
        result=obj.integrate_batch_tensors(dev,enable_gpu_zinger=True)
        e1.record()
        torch.cuda.synchronize()
        stage.append(dict(host_allocation_s=allocation,read_s=read,host_view_s=prepare,h2d_wall_s=transfer_wall,compute_ms=e0.elapsed_time(e1)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(replays=rows,serialized_stages=stage),indent=2))
if __name__=="__main__": main()
