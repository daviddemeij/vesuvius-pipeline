"""Time the PHerc1667 slab stage with parallelism across and within slabs."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..geometry.early import identity
from ..geometry.solve import blocks, forest, loss, select, slab_descent
from ..geometry.winding_cut import library
from ..io import atomic, sha, require
from .max_solve import run_max


def inputs(turns, root):
    root.mkdir(exist_ok=True, parents=True)
    e, theta, at = [
        np.load(turns / (k + ".npy"), mmap_mode="r")
        for k in ("edges", "theta", "offsets")
    ]
    cases = []
    for i, (lo, hi) in enumerate(blocks(4635)):
        a, b, _, graph = select(lo, hi, at, e)
        n = b - a
        components, cc, start = forest(n, graph)
        slots = np.floor((-theta[a:b].astype("f8") % 1) * 4096).astype("<i4") & 4095
        p = root / str(i)
        p.mkdir(exist_ok=True)
        with (p / "data.g").open("wb") as f:
            f.write(f"uwv1 {n} {len(graph)}\n".encode())
            start.tofile(f)
            graph.tofile(f)
        slots.tofile(p / "data.s")
        cases.append((i, p, start, graph, components, cc))
    return sorted(cases, key=lambda x: -len(x[3]))


def solve(threads, binary, case):
    i, root, start, graph, _, _ = case
    p = root / "data.g"
    if threads:
        y, stats = run_max(
            binary, root, threads, p, root / "data.s", f"max{threads}", len(start)
        )
        return y, stats
    tick = time.perf_counter()
    with p.open("rb") as f:
        f.readline()
        y = np.fromfile(f, "<i4", len(start))
        e = np.fromfile(f, graph.dtype, len(graph))
    trace, mode = slab_descent(y, e)
    require(mode == "dynamic", "Dynamic solver unavailable")
    y.tofile(root / "dynamic.n")
    return y, dict(seconds=time.perf_counter() - tick, steps=len(trace))


def bench(binary, turns, folder, count):
    require(not folder.exists(), "Use a fresh destination")
    library()
    cases = inputs(turns, folder / "graphs")
    rows = []
    report = dict(
        binary=sha(binary),
        graphs={i: sha(p / "data.g") for i, p, *_ in cases},
        mass=sum(float(g["w"].sum(dtype="f8")) for _, _, _, g, *_ in cases),
        runs=rows,
    )
    settings = [(8, 0), (1, 8), (4, 2), (2, 4)]
    for rep in range(count):
        for jobs, threads in settings[::-1] if rep % 2 else settings:
            with ThreadPoolExecutor(jobs) as pool:
                begin = time.perf_counter()
                results = list(pool.map(lambda c: solve(threads, binary, c), cases))
                wall = time.perf_counter() - begin
            weights = []
            for (i, p, start, e, nc, cc), (y, stats) in zip(
                cases, results, strict=True
            ):
                value = loss(e, y)
                weights.append(value)
                if rep == 0 and threads in (0, 8):
                    early = folder / ("max8" if threads else "dynamic") / "early"
                    early.mkdir(parents=True, exist_ok=True)
                    info = dict(
                        nodes=len(start),
                        piece_count=len(start),
                        components=nc,
                        links=len(e),
                        solver="max8" if threads else "dynamic",
                        initial=loss(e, start),
                        final=value,
                        missed=value / float(e["w"].sum(dtype="f8")),
                        **stats,
                    )
                    np.savez_compressed(
                        early / f"slabs-{i:02d}.npz",
                        turn=y,
                        cc=cc,
                        graph=identity(len(start), e),
                        info=json.dumps(info),
                    )
            item = dict(
                repeat=rep,
                workers=jobs,
                threads=threads or 1,
                solver="max" if threads else "dynamic",
                seconds=wall,
                loss=sum(weights),
                weighted_error=sum(weights) / report["mass"],
            )
            print(item, flush=True)
            rows.append(item)
            atomic(folder / "run.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("turns", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    bench(args.binary.resolve(), args.turns, args.out, args.repeats)
