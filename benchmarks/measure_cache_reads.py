"""Read-only Windows cache-bypass and buffered TIFF read comparison."""
import ctypes as C
from ctypes import wintypes as W
import argparse, json, os, random, time
from pathlib import Path
if os.name != "nt": raise SystemExit("Windows required")
k=C.WinDLL("kernel32",use_last_error=True)
k.CreateFileW.argtypes=[W.LPCWSTR,W.DWORD,W.DWORD,C.c_void_p,W.DWORD,W.DWORD,W.HANDLE]
k.CreateFileW.restype=W.HANDLE
k.ReadFile.argtypes=[W.HANDLE,C.c_void_p,W.DWORD,C.POINTER(W.DWORD),C.c_void_p]
k.ReadFile.restype=W.BOOL
k.CloseHandle.argtypes=[W.HANDLE]
k.VirtualAlloc.argtypes=[C.c_void_p,C.c_size_t,W.DWORD,W.DWORD]
k.VirtualAlloc.restype=C.c_void_p
k.VirtualFree.argtypes=[C.c_void_p,C.c_size_t,W.DWORD]
invalid=C.c_void_p(-1).value
ap=argparse.ArgumentParser()
ap.add_argument("--folder",type=Path,required=True)
ap.add_argument("--output",type=Path,required=True)
ap.add_argument("--frames",type=int,default=64)
args=ap.parse_args()
files=sorted(args.folder.glob("*.tif"))[:args.frames]
if not files: raise SystemExit("No TIFF files")
# 64 KiB aligns allocations and read sizes for common sector sizes.
align=65536
capacity=((max(f.stat().st_size for f in files)+align-1)//align)*align
buf=k.VirtualAlloc(None,capacity,0x3000,0x04)
if not buf: raise C.WinError(C.get_last_error())
def bypass(f):
 h=k.CreateFileW(str(f),0x80000000,1,None,3,0x20000000,None)
 if h==invalid: raise C.WinError(C.get_last_error())
 try:
  count=W.DWORD()
  n=((f.stat().st_size+align-1)//align)*align
  if not k.ReadFile(h,buf,n,C.byref(count),None): raise C.WinError(C.get_last_error())
  if count.value!=f.stat().st_size: raise IOError((f,count.value))
  return count.value
 finally: k.CloseHandle(h)
rows=[]
try:
 for rep in range(3):
  modes=["buffered_pre_read","unbuffered_os_cache_bypass"]
  random.Random(rep).shuffle(modes)
  for mode in modes:
   if mode=="buffered_pre_read":
    for f in files: f.read_bytes()
   t=time.perf_counter()
   total=sum(bypass(f) if mode.startswith("unbuffered") else len(f.read_bytes()) for f in files)
   rows.append(dict(repetition=rep,mode=mode,seconds=time.perf_counter()-t,bytes=total))
finally: k.VirtualFree(buf,0,0x8000)
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(rows,indent=2))
print(rows)
