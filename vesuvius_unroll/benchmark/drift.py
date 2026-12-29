"""Measure registered surface drift. No realignment, interpolation or acceptance tolerance."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..io import atomic, require


def compare(a, b):
    before, after = [json.loads((p / "layout.json").read_bytes()) for p in (a, b)]
    for k in ("shape", "pitch_cells", "chunks", "uv0", "order", "position"):
        require(before[k] == after[k], f"Different map grid {k}")
    mismatches = {}
    hist = np.zeros(577, "i8")
    n = m = shared = 0
    peak = 0.0
    for name in before["chunks"]:
        with np.load(a / name) as x, np.load(b / name) as y:
            ok = []
            for doc in (x, y):
                ok.append((doc["g"] >= 2) & (doc["two"] == 0))
            common = ok[0] & ok[1]
            n += int(ok[0].sum())
            m += int(ok[1].sum())
            shared += int(common.sum())
            for k in ("g", "two", "strict_two"):
                mismatches[k] = mismatches.get(k, 0) + int(
                    np.count_nonzero(x[k] != y[k])
                )
            d = x["zyx"][common].astype("i8") - y["zyx"][common]
            d2 = np.einsum("ij,ij->i", d, d)
            peak = max(peak, float(d2.max(initial=0)) ** 0.5 / 4)
            hist += np.bincount(np.minimum(d2, 577), minlength=578)[:577]
    require(shared > 0, "No shared measured positions")
    return dict(
        shape=before["shape"],
        measured_reference=n,
        measured_replay=m,
        shared=shared,
        support_iou=shared / (n + m - shared),
        flag_changes=mismatches,
        identical=int(hist[0]),
        within_one=int(hist[:17].sum()),
        within_six=int(hist.sum()),
        worst_voxels=peak,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "Choose a fresh report path")
    report = compare(args.reference, args.layout)
    print(report)
    atomic(args.out, report)


if __name__ == "__main__":
    main()
