"""Provisional overlapping slab solutions, later bound to the exact graph hash."""

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from .build import DEST, EDGE, NODE, PLAN, load_curve
from .solve import blocks, frames, optimize, reweight_raw


def identity(n, e):
    h = hashlib.sha256(str(n).encode("ascii"))
    h.update(memoryview(e).cast("B"))
    return h.hexdigest()


def partial(lo, hi, curve):
    blocks = []
    parts = []
    end = None
    for z in range(lo // 16 * 16, hi, 16):
        path = DEST / f"b{z:05d}.bin"
        with path.open("rb") as f:
            start, n, m, _ = np.fromfile(f, "i8", 4)
            if end is None:
                base = start
            else:
                assert end == start
            end = start + n
            blocks.append(np.fromfile(f, NODE, n))
            e = np.fromfile(f, EDGE, m)
            parts.append(e[e["a"] >= base])
    nodes = np.concatenate(blocks)
    graph = np.concatenate(parts)
    graph["a"] -= base
    graph["b"] -= base
    theta, r = frames(nodes["zyx"], curve)
    reweight_raw(graph)
    graph["k"] += np.rint(theta[graph["a"]] - theta[graph["b"]]).astype("i4")
    xyz = nodes["zyx"] if os.getenv("WINDING_METHOD") == "coarse" else None
    return base, end, graph, xyz


def main(lane=0, lanes=1):
    assert 0 <= lane < lanes
    shape = json.loads((PLAN / "plan.json").read_text())["volume"]
    windows = blocks((shape[0] + 1) // 2)
    curve = load_curve(PLAN / "curve.json")
    folder = Path("early")
    folder.mkdir(exist_ok=True)
    for j, (lo, hi) in enumerate(windows):
        if j % lanes != lane:
            continue
        fname = folder / f"slabs-{j:02d}.npz"
        if fname.exists():
            continue
        while not (DEST / f"b{((hi - 1) // 16) * 16:05d}.bin").exists():
            if (DEST / "complete.json").exists():
                raise ValueError("Missing plane in completed graph")
            time.sleep(2)
            if Path("build.status").exists() and not (DEST / "complete.json").exists():
                raise RuntimeError("Check graph construction")
        base, end, graph, xyz = partial(lo, hi, curve)
        if not len(graph):
            continue
        n = end - base
        print("starting", j, lo, hi, n, len(graph), flush=True)
        y, cc, info = optimize(n, graph, positions=xyz)
        tmp = fname.with_suffix(".partial.npz")
        np.savez_compressed(
            tmp, turn=y, cc=cc, graph=identity(n, graph), info=json.dumps(info)
        )
        tmp.replace(fname)
        print("provisional", j, info, flush=True)
        del graph, y, cc, xyz
        gc.collect()


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
