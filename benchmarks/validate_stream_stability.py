"""Repeat CUDA replays in fresh processes to isolate allocator state."""
import argparse, json, random, subprocess, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--worker",type=int)
    a=p.parse_args()
    if a.worker:
        from synxs2.io import load_geometry,load_mask
        from synxs2.streaming import run_gpu_batch_stream_replay
        folder=a.root/"popc"
        files=sorted(folder.glob("*.tif"))[:1024]
        for f in files: f.read_bytes()
        r=run_gpu_batch_stream_replay(str(folder),load_geometry(str(a.root/"calib.poni")),
            static_mask=load_mask(str(a.root/"mask.edf")),backend="cuda",max_frames=len(files),
            batch_size=a.worker,io_workers=8,use_pinned_double_buffer=False,measure_extras=False)
        print(json.dumps(dict(batch=a.worker,fps=r["end_to_end_fps"],seconds=r["total_elapsed_s"],
                              zingers=r["total_zingers_masked"])),flush=True)
        return
    rows=[]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    for rep in range(3):
        sizes=[64,128,256]
        random.Random(71+rep).shuffle(sizes)
        for size in sizes:
            cmd=[sys.executable,str(Path(__file__).resolve()),"--root",str(a.root),
                 "--output",str(a.output),"--worker",str(size)]
            try:
                r=subprocess.run(cmd,capture_output=True,text=True,timeout=180,check=True)
                row=json.loads(r.stdout.strip().splitlines()[-1])
            except subprocess.TimeoutExpired:
                row=dict(batch=size,timeout_s=180)
            row.update(repetition=rep,cache="pre-read; residency unverified",process="fresh")
            rows.append(row)
            a.output.write_text(json.dumps(rows,indent=2))
            print(row,flush=True)
if __name__=="__main__": main()
