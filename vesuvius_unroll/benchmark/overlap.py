"""Measure geometry agreement in the original CT frame, independent of UV placement."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..io import atomic, require, sha
from ..plan import A
from .compare import data


def identify(path):
    spec = json.loads((path / "layout.json").read_bytes())
    if "volume_zyx" in spec:
        matched = tuple(spec["volume_zyx"]) == A.volume and spec["voxel_um"] == A.pitch
    else:
        ct = json.loads((path / "ct.json").read_bytes())
        matched = (
            ct["inventory"] == A.inventory
            and ct["voxel_um"] == A.pitch
            and ct["level"] == A.level
        )
    info = spec.get("regrid")
    maps = {k: sha(path / k) for k in spec["chunks"]}
    if info is not None:
        matched = (
            matched
            and info.get("format") == "surface-regrid-v1"
            and info.get("lattice") == A.version
            and info.get("maps") == maps
        )
    else:
        matched = matched and spec.get("position") == (
            "ZYX. Scan index = zyx / 4 + 0.5. 65535 is absent."
        )
    require(matched, "Expected PHerc1667 ordered coordinates")
    return dict(
        shape=spec["shape"],
        layout=sha(path / "layout.json"),
        maps=maps,
    )


def distance(source, target, *, join=None):
    # Use the same systematic subsample as the Forrest comparison.
    p, ok = source
    q, valid = target
    samples = p[::4, ::4][ok[::4, ::4]]
    require(len(samples) > 0 and valid.any(), "No measured support")
    d = cKDTree(q[valid]).query(samples, workers=3)[0]
    result = dict(
        queries=len(d),
        within_one=int((d <= 1).sum()),
        within_six=int((d <= 6).sum()),
        median=float(np.median(d)),
        p95=float(np.percentile(d, 95)),
        p99=float(np.percentile(d, 99)),
    )
    if join is not None:
        # Crop the queries only. A legitimate nearest point can cross a band boundary.
        bands = []
        for offset in (-256, 0, 256):
            low = join + offset - 128
            z = samples[:, 0]
            local = d[(z >= low) & (z < low + 256)]
            require(len(local) > 0, "Empty comparison band")
            bands.append(
                dict(
                    start=low,
                    end=low + 256,
                    queries=len(local),
                    within_six=int((local <= 6).sum()),
                    median=float(np.median(local)),
                    p95=float(np.percentile(local, 95)),
                )
            )
        result["z_bands"] = bands
    return result


def compare(reference, run, join=None):
    provenance = [identify(p) for p in (reference, run)]
    a, b = data(reference), data(run)
    return dict(
        level=A.level,
        voxel_um=A.pitch,
        provenance=provenance,
        reference_to_run=distance(a, b, join=join),
        run_to_reference=distance(b, a, join=join),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--join", type=int, help="Compare three 256-voxel bands around this CT z"
    )
    args = parser.parse_args()
    require(not args.out.exists(), "Choose a new report path")
    report = compare(args.reference, args.run, args.join)
    atomic(args.out, report)
    for k in ("reference_to_run", "run_to_reference"):
        print(k, report[k])


if __name__ == "__main__":
    main()
