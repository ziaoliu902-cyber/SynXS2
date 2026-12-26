"""Compare rigid NMF and dual-scale MCR on the same ten dkf415 splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_realdata_groundtruth import score_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="NPZ with q and Y arrays")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with np.load(args.input) as dataset:
        rows = []
        for seed in range(2025, 2035):
            row = score_split(dataset["q"], dataset["Y"], seed, paired=True)
            row["dual_minus_rigid_r2"] = {
                weight: value - row["rigid_nmf_r2"]
                for weight, value in row["dual_r2"].items()
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    means = {"rigid_nmf": float(np.mean([row["rigid_nmf_r2"] for row in rows]))}
    for weight in ("0.0", "0.1"):
        means["dual_" + weight] = float(np.mean([row["dual_r2"][weight] for row in rows]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"splits": rows, "mean_r2": means}, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
