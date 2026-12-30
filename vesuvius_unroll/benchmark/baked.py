"""Audit an encoded regrid and the Reader schedule against the parent map."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from .. import plan
from ..io import atomic, bind_layout, require, sha
from . import compare, max_geo, proximity
from .regrid import identity, supported_runs
from .shear import measure


def audit(parent, center, binary, threads):
    from ..ink import mesh
    from ..geometry.measured import corrected

    plan.load_rows(Path("plan"))
    root = Path("layout")
    pins = bind_layout(persist=False)
    metadata = json.loads((root / "layout.json").read_bytes())
    spec = metadata["regrid"]
    receipt = json.loads(Path("regrid.json").read_bytes())
    require(
        spec == receipt["regrid"] and receipt["layout"] == sha(root / "inputs.json"),
        "Damaged derivative",
    )
    prior = json.loads((root / "parent.json").read_bytes())
    require(
        prior["plan"] == sha("plan/plan.json") == sha(parent / "plan/plan.json")
        and prior["attachments"] == sha(parent / "layout/attachments/receipt.json")
        and prior["strain"] == sha(parent / "layout/strain/receipt.json")
        and all(sha(parent / "layout" / k) == v for k, v in prior["layout"].items()),
        "Different parent",
    )
    p, mask, files = corrected(root, metadata)
    require(pins == files, "View input mismatch")
    ids = np.full(mask.shape, -1, "i4")
    grid = mesh.read_grid(root, pins)
    core = grid[7 : 7 + mesh.H, 7 : 7 + mesh.W]
    require(
        not core["move"].any() and np.array_equal(core["g"], mask),
        "Reader support differs",
    )
    for x, name in zip(range(0, mesh.W, 2048), metadata["chunks"], strict=True):
        cut = np.s_[:, x : x + 2048]
        with np.load(root / name) as d:
            ids[cut] = d["source_id"]
        m = mask[cut]
        centerline = core["pos"][cut][m].astype("f4") * 0.25 + 0.5
        require(
            np.array_equal(centerline, p[cut][m]),
            "Reader and viewer coordinates differ",
        )
    require(
        np.array_equal(ids >= 0, mask)
        and identity(ids) == spec["inverse_sha256"]
        and identity(np.ascontiguousarray(core["normal"])) == spec["normal_sha256"],
        "Bad packed normals or origins",
    )
    inventory = {
        tuple(map(int, k.split("/")))
        for k in json.loads(Path("plan/ct.json").read_bytes())
    }
    bands = mesh.plan(grid, inventory)
    blocks = sum(len(live) for band in bands for live, _ in band)
    chunks = set(int(x) for band in bands for _, keys in band for x in keys)
    del grid, core
    old = np.zeros(spec["parent_shape"], "?")
    for x, name in zip(
        range(0, old.shape[1], 2048),
        json.loads((parent / "layout/layout.json").read_bytes())["chunks"],
        strict=True,
    ):
        with np.load(parent / "layout" / name) as d:
            old[:, x : x + 2048] = (d["g"] >= 2) & (d["two"] == 0)
    require(int(old.sum()) == spec["input_sites"], "Mismatched parent count")
    from .regrid import occupancy

    require(occupancy(old, ids) == spec["distinct_origins"], "Missing origins")
    runs = supported_runs(p, ids, old)
    del old, ids
    shape = compare.shape_score(p, mask, plan.current())
    require(
        all(v["regular"] == shape["runs"][k]["regular"] for k, v in runs.items()),
        "Different output counts",
    )
    shape["proximity"] = proximity.exhaustive(p, mask)
    angles = measure(p, mask)
    require(angles["quads"] == shape["regular"], "Inconsistent regularity")
    result = dict(
        receipt=receipt,
        runs=runs,
        shape=shape,
        angles=angles,
        reader_windows=blocks,
        reader_chunks=len(chunks),
    )
    if binary:
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            visible, sources = max_geo.prepare(
                folder, p, mask, center, dict(layout=sha(root / "inputs.json"))
            )
            del p
            result["geocheck"] = max_geo.check(
                folder, visible, sources, binary, threads
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--center", type=Path)
    parser.add_argument("--geocheck", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    require(
        not args.out.exists()
        and bool(args.geocheck) == bool(args.center)
        and 1 <= args.threads <= 32,
        "Check paths and thread count",
    )
    result = audit(args.parent, args.center, args.geocheck, args.threads)
    atomic(args.out, result)
    print(
        "verified", result["angles"], result["reader_windows"], result["reader_chunks"]
    )


if __name__ == "__main__":
    main()
