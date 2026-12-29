"""Run max's published slab command and our dynamic cuts on identical PHerc1667 edges."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from ..geometry.solve import blocks, forest, loss, select, slab_descent
from ..io import atomic, require, sha


def run_max(binary, root, threads, path, slot, name, size):
    out = root / (name + ".n")
    start = time.perf_counter()
    result = subprocess.run(
        [
            str(binary),
            "solve",
            str(path),
            str(out),
            "--slot",
            str(slot),
            "--sect",
            "128,32,8",
            "--all",
            "0",
        ],
        env=dict(os.environ, UW_THREADS=str(threads)),
        capture_output=True,
        check=True,
        text=True,
    )
    elapsed = time.perf_counter() - start
    y = np.fromfile(out, "<i4")
    require(len(y) == size, "Incomplete max solution")
    return y, dict(seconds=elapsed, stdout=result.stdout.splitlines()[-1])


def compare(binary, root, threads, edges, start, slots, reverse):
    path = root / "data.g"
    slot = root / "data.s"
    with path.open("wb") as f:
        f.write(f"uwv1 {len(start)} {len(edges)}\n".encode())
        start.tofile(f)
        edges.tofile(f)
    slots.tofile(slot)
    # Every solver starts with the very same integer labels. Independently
    # recalculate weighted L1 from the original, unsquashed float32 edges.
    results = {}
    solutions = {}
    for t in [0, *threads][::-1] if reverse else [0, *threads]:
        if t:
            name = f"max{t}"
            y, stats = run_max(binary, root, t, path, slot, name, len(start))
        else:
            name = "dynamic"
            with path.open("rb") as f:
                begin = time.perf_counter()
                f.readline()
                y = np.fromfile(f, "<i4", len(start))
                e = np.fromfile(f, edges.dtype, len(edges))
                tick = time.perf_counter()
                trace, mode = slab_descent(y, e)
                stop = time.perf_counter()
                y.tofile(root / "dynamic.n")
                stats = dict(
                    seconds=time.perf_counter() - begin,
                    compute=stop - tick,
                    steps=len(trace),
                )
                require(mode == "dynamic", "Dynamic solver unavailable")
        stats["loss"] = loss(edges, y)
        results[name] = stats
        solutions[name] = y
    for t in threads:
        name = f"max{t}"
        d = solutions[name] - solutions["dynamic"]
        results[name]["different_links"] = int(
            np.count_nonzero(d[edges["a"]] != d[edges["b"]])
        )
    return dict(
        graph=sha(path),
        slots=sha(slot),
        nodes=len(start),
        links=len(edges),
        initial=loss(edges, start),
        mass=float(edges["w"].sum(dtype="f8")),
        **results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("turns", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, nargs="+", default=[8])
    parser.add_argument("--whole", action="store_true")
    args = parser.parse_args()
    require(not args.out.exists(), "Use a fresh destination")
    require(all(t > 0 for t in args.threads), "Invalid thread count")
    e, theta, at = [
        np.load(args.turns / (k + ".npy"), mmap_mode="r")
        for k in ("edges", "theta", "offsets")
    ]
    windows = list(blocks(4635))
    report = dict(binary=sha(args.binary), threads=args.threads, slabs=[])
    if args.whole:
        windows = [(0, 4635)]
    with tempfile.TemporaryDirectory() as tmp:
        for i, (lo, hi) in enumerate(windows):
            a, b, _, graph = select(lo, hi, at, e)
            t = time.perf_counter()
            _, _, start = forest(b - a, graph)
            seed_s = time.perf_counter() - t
            # max uses the first cell's angle. On our graphs the available
            # angle is the patch centroid, with the opposite angular sign.
            slots = np.floor((-theta[a:b].astype("f8") % 1) * 4096).astype("<i4") & 4095
            item = compare(
                args.binary.resolve(),
                Path(tmp),
                args.threads,
                graph,
                start,
                slots,
                bool(i % 2),
            )
            item.update(lo=lo, hi=hi, seed=seed_s)
            report["slabs"].append(item)
            atomic(args.out, report)
            print(
                i,
                {
                    k: (round(v["seconds"], 3), round(v["loss"], 2))
                    for k, v in item.items()
                    if isinstance(v, dict)
                },
                flush=True,
            )


if __name__ == "__main__":
    main()
