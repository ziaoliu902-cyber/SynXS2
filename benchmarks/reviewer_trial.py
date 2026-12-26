"""Run a small real-data trial on the public APS MgZrCl6 diffraction series."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

URL = "https://ndownloader.figshare.com/files/57772087"
SHA256 = "babec1bb3db97782a7e735dd633cf7803abeb9162f9dd7a14e0c3665bc2449bb"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("trial_result.json"))
    args = parser.parse_args()
    if not args.input.exists() and args.download:
        args.input.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Downloaded file checksum does not match")
        args.input.write_bytes(data)
    if hashlib.sha256(args.input.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Input checksum does not match the recorded APS data file")

    import numpy as np
    import torch
    from synxs2.unmixing import DualScalePhysicalMCR
    torch.set_num_threads(2)
    q0 = np.loadtxt(args.input, delimiter=",", max_rows=1)
    series = np.loadtxt(args.input, delimiter=",", skiprows=1)
    q = np.linspace(0.8, 3.6, 240)
    indices = np.linspace(0, len(series)-1, 8, dtype=int)
    y = np.maximum(np.vstack([np.interp(q, q0, series[i]) for i in indices]), 1e-6)
    fit = DualScalePhysicalMCR(n_cryst_components=3, include_amorphous_halo=False,
        n_warmup_rigid=15, n_adam=60, n_lbfgs=10, device="cpu").fit(q, y)
    result = {"source_doi": "10.6084/m9.figshare.30080968.v1",
              "input_sha256": SHA256, "frames": indices.tolist(),
              "fit": fit.to_dict(),
              "scope": "Installation trial and in-sample reconstruction only"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print("Wrote", args.output)

if __name__ == "__main__":
    main()
