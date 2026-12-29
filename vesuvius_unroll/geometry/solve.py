"""Hierarchical integer L1 unwrapping from WSM patch differences alone."""

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np

from ..io import atomic
from .build import DEST, EDGE, NODE, PLAN, load_curve, ptr
from .reference_cut import lib, unit
from .winding_cut import CutError, DynamicCut

SOL = Path("turns")


def forest(n, e, take=None):
    assert e.dtype == EDGE and n < 2**31 and len(e) < 2**31
    group = np.empty(n, "i4")
    y = np.empty_like(group)
    if take is not None:
        assert len(take) == len(e) and take.itemsize == 1
    count = lib.forest(
        int(n), len(e), ptr(e), ptr(group), ptr(y), None if take is None else ptr(take)
    )
    return count, group, y


def loss(e, y):
    return sum(
        float(np.dot(np.abs(y[v["b"]] - y[v["a"]] - v["k"]).astype("f8"), v["w"]))
        for v in (e[i : i + 2000000] for i in range(0, len(e), 2000000))
    )


def descent(y, e, limit=96, split=None, *, step=None, progress=None):
    traces = []
    for i in range(limit):
        gain, up = unit(y, e, split) if step is None else step(y, e)
        if gain <= 0:
            break
        y += up
        traces.append(gain)
        if progress is not None:
            progress(i + 1)
    return traces


def slab_descent(y, graph, limit=96, progress=None):
    """Solve a fixed, uncontracted slab. Never reuse state across graphs."""
    mode = os.getenv("WINDING_SLAB_SOLVER", "auto")
    if mode not in ("auto", "dynamic", "bk"):
        raise ValueError(f"Unknown WINDING_SLAB_SOLVER={mode!r}")
    if mode != "bk" and len(graph):
        trial = y.copy()
        try:
            solver = DynamicCut()
            try:
                gains = descent(trial, graph, limit, step=solver, progress=progress)
            finally:
                solver.close()
        except CutError as exc:
            if mode == "dynamic":
                raise
            warnings.warn(
                f"Dynamic cut failed ({exc}), restarting slab with PyMaxflow",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            y[:] = trial
            return gains, "dynamic"
    return descent(y, graph, limit, progress=progress), "bk"


def blocks(Z, step=308, depth=372):
    # Keep a single copy of each physical patch in the overlaps.
    z = min(0, Z - depth) if Z < depth else 0
    z = max(0, z)
    pairs = []
    while True:
        pairs.append((z, min(z + depth, Z)))
        if z + depth >= Z:
            break
        z += step
    return pairs


def frames(zyx, curve):
    z, y, x = zyx.T
    dy = y - np.interp(z, curve[:, 0], curve[:, 1])
    dx = x - np.interp(z, curve[:, 0], curve[:, 2])
    return ((-np.arctan2(dy, dx) / (2 * np.pi)) % 1).astype("f4"), np.hypot(
        dy, dx
    ).astype("f4")


def reweight_raw(e):
    # Apply before the angular seam is added. A physical cycle jump and
    # a crossing of the angular chart seam are different observations.
    factor = int(os.getenv("WINDING_CROSS", "1"))
    if factor not in (1, 3):
        raise ValueError("Unexpected crossing weight")
    if factor != 1:
        e["w"][e["k"] != 0] *= factor


def assemble(root, dest, curve, shape):
    files = sorted(root.glob("b?????.bin"))
    totals = np.array([np.fromfile(f, "i8", 4) for f in files])
    if len(files) != (shape[0] + 15) // 16:
        raise ValueError("Gap in graph")
    n, m, l = map(int, totals[:, 1:].sum(0))
    assert n > 0 and m > 0 and l > 0
    nodes = np.lib.format.open_memmap(
        dest / "nodes.npy", mode="w+", dtype=NODE, shape=(n,)
    )
    edges = np.lib.format.open_memmap(
        dest / "edges.npy", mode="w+", dtype=EDGE, shape=(m,)
    )
    at = np.zeros((len(files) + 1, 3), "i8")
    at[1:] = np.cumsum(totals[:, 1:], axis=0)
    assert np.array_equal(at[:-1, 0], totals[:, 0])
    for j, f in enumerate(files):
        i0, e0, p0 = at[j]
        i1, e1, p1 = at[j + 1]
        with f.open("rb") as stream:
            stream.seek(32)
            nodes[i0:i1] = np.fromfile(stream, NODE, i1 - i0)
            sub = np.fromfile(stream, EDGE, e1 - e0)
            if len(sub):
                assert (
                    (sub["a"] >= 0).all()
                    and (sub["b"] >= i0).all()
                    and (sub["b"] < i1).all()
                )
                assert (
                    (sub["a"] < sub["b"]).all()
                    and (sub["w"] > 0).all()
                    and np.isfinite(sub["w"]).all()
                )
                edges[e0:e1] = sub
    theta, r = frames(nodes["zyx"], curve)
    for i in range(0, m, 1000000):
        batch = edges[i : i + 1000000]
        a, b = batch["a"], batch["b"]
        reweight_raw(batch)
        # Positive-X seam, rotor goes toward decreasing image Y on both scans.
        batch["k"] += np.rint(theta[a] - theta[b]).astype("i4")
    edges.flush()
    nodes.flush()
    np.save(dest / "offsets.npy", at)
    np.save(dest / "theta.npy", theta)
    np.save(dest / "radius.npy", r)
    return nodes, edges, at


def select(lo, hi, at, edges):
    i0, e0, _ = at[lo // 16]
    i1, e1, _ = at[(hi + 15) // 16]
    e = edges[e0:e1]
    ix = np.flatnonzero(e["a"] >= i0)
    graph = e[ix]
    graph["a"] -= i0
    graph["b"] -= i0
    return i0, i1, ix + e0, graph


def optimize(n, graph, stable=None):
    start = time.monotonic()
    t = n
    working = graph
    if stable is not None:
        # Keep a ring of uncertain nodes unconstrained. Elsewhere contract
        # only differences on which the prior, overlapping solves agreed.
        t, mapping, dy = forest(n, graph, stable)
        other = graph.copy()
        q = lib.contract(len(graph), ptr(other), ptr(mapping), ptr(dy))
        working = other[:q]
    nc, cc, y = forest(t, working)
    init = loss(working, y)
    if not len(working):
        trace, solver = [], "empty"
    elif stable is None:
        trace, solver = slab_descent(y, working)
    else:
        trace, solver = descent(y, working, split=1024), "bk-split"
    final = loss(working, y)
    if stable is not None:
        y = y[mapping] + dy
        cc = cc[mapping]
    mass = float(graph["w"].sum(dtype="f8"))
    info = dict(
        nodes=int(n),
        piece_count=int(t),
        components=int(nc),
        links=len(graph),
        solver=solver,
        initial=round(init, 2),
        final=round(final, 2),
        missed=round(loss(graph, y) / max(mass, 1), 6),
        steps=len(trace),
        seconds=round(time.monotonic() - start, 2),
    )
    return y, cc, info


def consistent(n, e, votes):
    allow = votes > 0
    out = np.zeros(n, "?")
    for j in range(0, len(e), 1000000):
        v = e[j : j + 1000000][~allow[j : j + 1000000]]
        out[v["a"]] = True
        out[v["b"]] = True
    for j in range(0, len(e), 1000000):
        v = e[j : j + 1000000]
        allow[j : j + len(v)] &= ~(out[v["a"]] | out[v["b"]])
    return allow


def stage(parts, at, edges, tag, dest, previous=None):
    votes = np.zeros(len(edges), "i1")
    report = []
    for j, (lo, hi) in enumerate(parts):
        i0, i1, idx, graph = select(lo, hi, at, edges)
        if not len(graph):
            continue
        freeze = (
            consistent(i1 - i0, graph, previous[idx]) if previous is not None else None
        )
        from .early import identity

        provision = Path("early") / f"{tag}-{j:02d}.npz"
        record = None
        if provision.exists():
            with np.load(provision, allow_pickle=False) as data:
                valid_freeze = freeze is None or (
                    "freeze" in data
                    and str(data["freeze"]) == identity(i1 - i0, freeze)
                )
                if valid_freeze and str(data["graph"]) == identity(i1 - i0, graph):
                    y, cc = data["turn"], data["cc"]
                    record = json.loads(str(data["info"]))
                    record["reused"] = True
        if record is None:
            y, cc, record = optimize(i1 - i0, graph, freeze)
        record.update(lo=lo, hi=hi)
        report.append(record)
        print(tag, j, record, flush=True)
        np.savez_compressed(dest / f"{tag}-{j:02d}.npz", i0=i0, i1=i1, turn=y, cc=cc)
        satisfied = y[graph["b"]] - y[graph["a"]] == graph["k"]
        votes[idx] = np.where(satisfied & (votes[idx] >= 0), 1, -1)
        del idx, graph, y, cc
    atomic(dest / (tag + ".json"), report)
    return votes


def assess(nodes, edges, y, cc, dest):
    weights = np.bincount(cc, nodes["n"])
    largest = weights.argmax()
    bad = np.zeros(len(nodes), "?")
    total = 0.0
    lost = 0.0
    for i in range(0, len(edges), 1000000):
        v = edges[i : i + 1000000]
        delta = y[v["b"]] - y[v["a"]] - v["k"]
        broken = v[delta != 0]
        bad[broken["a"]] = True
        bad[broken["b"]] = True
        total += v["w"].sum(dtype="f8")
        lost += np.dot(abs(delta).astype("f8"), v["w"])
    near = bad.copy()
    for i in range(0, len(edges), 1000000):
        v = edges[i : i + 1000000]
        near[v["a"][bad[v["b"]]]] = True
        near[v["b"][bad[v["a"]]]] = True
    kept = cc == largest
    grade = np.where(kept, np.where(near, 2, 3), 0).astype("u1")
    np.save(dest / "grade.npy", grade)
    np.save(dest / "turn.npy", y)
    np.save(dest / "cc.npy", cc)
    return dict(
        patches=len(nodes),
        links=len(edges),
        components=len(weights),
        main_cells=float(weights.max() / weights.sum()),
        main_patches=int(kept.sum()),
        trusted_patches=int((grade == 3).sum()),
        main_range=[int(y[kept].min()), int(y[kept].max())],
        missed=float(lost / total),
    )


def run():
    meta = json.loads((DEST / "complete.json").read_text())
    shape = meta["shape"]
    SOL.mkdir(exist_ok=True)
    curve = load_curve(PLAN / "curve.json")
    nodes, edges, at = assemble(DEST, SOL, curve, shape)
    windows = blocks(shape[0])
    print("assembled", len(nodes), len(edges), len(windows), flush=True)
    votes = stage(windows, at, edges, "slabs", SOL)
    mode = os.getenv("WINDING_ALIGNED")
    direct = mode == "fast"
    if not direct:
        bundles = [
            (windows[i][0], windows[min(i + 2, len(windows) - 1)][1])
            for i in range(0, len(windows) - 1, 2)
        ]
        if not bundles:
            bundles = windows
        votes = stage(bundles, at, edges, "blocks", SOL, votes)
        keep = consistent(len(nodes), edges, votes)
        y, cc, info = optimize(len(nodes), edges, keep)
        print("all", info, flush=True)
        np.save(SOL / "coarse.npy", y)
    if mode in ("1", "fast"):
        # The aligned proposal depends only on slabs. Skip the regional
        # and coarse comparisons when the caller requests a direct merge.
        del votes
        from . import choose, polish, stitch, tangent

        stitch.report(kinds=("slabs",) if direct else ("slabs", "blocks"))
        stitch.improve(schedule=((256, 0), (160, 80), (96, 0), (80, 40)))
        tangent.run(levels=3)
        polish.run(stage=2, direct=direct)
        choose.accept()
        return
    # Revisit broken links including all their boundary costs, at growing
    # radii. A whole-graph polish is optional on smaller scans.
    from .refine import relax

    info["local"] = relax(y, edges)
    if os.getenv("WINDING_GLOBAL_POLISH") == "1" and len(edges) < 32000000:
        trace = descent(y, edges, 24)
        info["refine_steps"] = len(trace)
    result = assess(nodes, edges, y, cc, SOL)
    result.update(
        source=meta["source"],
        stages=info,
        cross_weight=int(os.getenv("WINDING_CROSS", "1")),
    )
    print("final", result, flush=True)
    atomic(SOL / "complete.json", result)


if __name__ == "__main__":
    run()
