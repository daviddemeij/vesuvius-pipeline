"""PHerc1667 matched WSM throughput on one dense CT box. Run from a fresh directory."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numcodecs import blosc

from .. import ct, plan
from ..io import atomic, sha, require
from ..models import WSM

ORIGIN = (4862, 1320, 1560)
SHAPE = (402, 788, 788)
SIZE = 192
BOX = Path("box.u8")


def windows(shift):
    # Match max's shifted lattice, including the forced box faces. Select
    # only the 2 x 4 x 4 regular starts on each grid, omitting extra faces.
    axes = [plan.axis(n, s) for n, s in zip(SHAPE, shift, strict=True)]
    wanted = [s + np.arange(k) * 154 for s, k in zip(shift, (2, 4, 4), strict=True)]
    return {
        i: p
        for i, p in enumerate(itertools.product(*axes))
        if all(x in starts for x, starts in zip(p, wanted, strict=True))
    }


def patch(a, p):
    return a[tuple(slice(i, i + SIZE) for i in p)]


def prepare():
    require(plan.current() == plan.A, "Set VESUVIUS_SCROLL=PHerc1667")
    plan.prepare()
    inv = json.loads(Path("plan/ct.json").read_bytes())
    a = np.zeros(SHAPE, np.uint8)
    base = np.array(ORIGIN)
    for k, h in inv.items():
        first = np.array(list(map(int, k.split("/")))) * 128 - base
        top, bottom = np.maximum(0, first), np.minimum(first + 128, SHAPE)
        if np.all(top < bottom):
            a[tuple(map(slice, top, bottom))] = ct.fetch(k, h, 128)[
                tuple(map(slice, top - first, bottom - first))
            ]
    a.tofile(BOX)
    fracs = []
    check = hashlib.sha256()
    for i, shift in enumerate(plan.OFFSETS):
        grid = windows(shift)
        require(len(grid) == 32, "Wrong tile selection")
        Path(f"only{i}").write_text("".join(f"{n}\n" for n in grid))
        for p in grid.values():
            x = np.ascontiguousarray(patch(a, p))
            check.update(x)
            fracs.append(np.count_nonzero(x) / x.size)
    require(min(fracs) > 0.001, "A window would be filtered")
    atomic(
        "input.json",
        dict(
            origin=ORIGIN,
            shape=SHAPE,
            shift=plan.OFFSETS,
            inventory=plan.A.inventory,
            voxels_sha256=check.hexdigest(),
            file=sha(BOX),
            windows=len(fracs),
            min_fraction=min(fracs),
        ),
    )
    print(Path("input.json").read_text())


def packed(p):
    with p.open("rb") as f:
        tag, z, y, x, mean, scale, *sizes = struct.unpack("<4sIIIffQQQ", f.read(48))
        require(tag == b"AP97" and (z, y, x) == (96, 96, 96), "Invalid AP97")
        a, b, c = (
            np.frombuffer(blosc.decompress(f.read(n)), t)
            for n, t in zip(sizes, ("<i2", "u1", "u1"))
        )
        return a.astype("f4") * scale + mean, b, c > 0


def ours(weights, run):
    from ..wsm.predict import predictor, write
    from ..wsm import predict
    import torch

    require(sha(weights) == WSM, "Wrong WSM v3")
    blosc.set_nthreads(1)
    batch_size, _ = predict.profile("auto", "cuda")
    net = None
    wall = []
    for grid in (0, 0, 1, 2, 3):
        prefix = Path(f"{run}-{len(wall)}")
        predict.ROOT = prefix
        (prefix / "tiles").mkdir(parents=True)
        started = time.perf_counter()
        a = np.memmap(BOX, "u1", "r", shape=SHAPE)
        picks = list(windows(plan.OFFSETS[grid]).items())
        done = []
        with ThreadPoolExecutor(5) as pool:
            for j in range(0, len(picks), batch_size):
                items = picks[j : j + batch_size]
                batch = np.stack([patch(a, p) for _, p in items])
                if net is None:
                    net, info = predictor(weights, "auto", "cuda", batch)
                pred = net(batch)
                for n, (index, _) in enumerate(items):
                    done.append(
                        pool.submit(
                            write,
                            index,
                            pred["phi_96"][n],
                            pred["band_96_u8"][n],
                            pred["fg_96"][n],
                        )
                    )
            for f in done:
                f.result()
        torch.cuda.synchronize()
        wall.append(time.perf_counter() - started)
        print(grid, wall[-1], flush=True)
    return dict(times=wall, seconds=sum(wall[1:]), runtime=info, weights=WSM)


def upstream(root, batch, run, precision="dec8"):
    env = dict(
        os.environ,
        NWC_MCC=str(root / "mcc/mcc"),
        NWC_TUNE="0",
        NWC_SEARCH="0",
        NWC_CACHE=str(root / "cache"),
        NWC_BACKEND="gpu",
        MCUDA_DRIVER="libcuda",
        MCUDA_BACKEND="gpu",
    )
    env.pop("NWC_PREC", None)
    env.pop("NWC_PREC_SET", None)
    if precision == "dec8":
        env["NWC_PREC_SET"] = str(root / "max/data/wsm-dec8.set")
    (root / "cache").mkdir(exist_ok=True)
    binary = root / "max/out/wsm"
    weights = root / "w.pt.zst"
    wall, logs, sizes = [], [], []
    with subprocess.Popen(
        [binary, "serve", weights],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    ) as proc:
        for i in (0, 0, 1, 2, 3):
            prefix = Path(f"{run}-{len(wall)}")
            require(not prefix.exists(), "Use a fresh output name")
            shift = ",".join(map(str, plan.OFFSETS[i]))
            shape = " ".join(map(str, SHAPE))
            line = f"{BOX} {shape} {prefix} --overlap 38 --shift {shift} --pack 1 --only only{i} --batch {batch}"
            t = time.perf_counter()
            print(line, file=proc.stdin, flush=True)
            for msg in proc.stdout:
                if msg.startswith("wsm tiles:"):
                    break
            else:
                raise RuntimeError(f"max stopped during grid {i}, status {proc.wait()}")
            wall.append(time.perf_counter() - t)
            logs.append(msg.strip())
            print(i, wall[-1], msg, flush=True)
            require("32 run, 0 kept" in msg, "max skipped an input")
            (manifest,) = prefix.glob("tiles-z*.tsv")
            rows = {
                int(f[0]): tuple(map(int, f[4:7]))
                for f in (s.split() for s in manifest.read_text().splitlines())
                if f and not f[0].startswith("#")
            }
            require(rows == windows(plan.OFFSETS[i]), "max used different origins")
            sizes.append(sum(p.stat().st_size for p in prefix.glob("t*.bin")))
        proc.stdin.close()
        require(proc.wait(timeout=60) == 0, "max failed")
    return dict(
        times=wall,
        seconds=sum(wall[1:]),
        logs=logs,
        packed_bytes=sizes,
        weights=sha(weights),
        binary=sha(binary),
        batch=batch,
        precision=precision,
    )


def agreement(root, prior, run):
    paths = [f"{prior}-{i}" for i in range(1, 5)]
    subprocess.run([root / "max/out/wsm", "unpack", *paths], check=True)
    cells = bad = band = count = 0
    phase = []
    n = 96**3
    for i, shift in enumerate(plan.OFFSETS, 1):
        for j in windows(shift):
            filename = f"t{j:07d}.bin"
            raw = np.fromfile(Path(f"{prior}-{i}") / filename, "u1")
            p, q, m = (
                raw[: 2 * n].view("<i2").astype("f4") / 2048,
                raw[2 * n : 3 * n],
                raw[3 * n :] > 0,
            )
            x, y, g = packed(Path(f"{run}-{i}/tiles") / filename)
            require(np.array_equal(m, g), "Different foreground masks")
            cells += int(m.sum())
            band += int(np.abs(q[m].astype("i2") - y[m]).sum())
            # Same sign and median-offset convention as max/tools/wsmtilecmp.py.
            mask = m & (q > 0.35 * 255)
            if mask.sum() < 1000:
                continue

            def score(s):
                d = p[mask] - s * x[mask]
                e = np.abs(d - np.median(d))
                return int((e > 0.5).sum()), float(np.median(e))

            b, median = min(score(1), score(-1))
            phase.append(median)
            bad += b
            count += int(mask.sum())
    return dict(
        foreground=cells,
        band_mae=band / cells / 255,
        eligible=len(phase),
        high_band=count,
        over_half=bad,
        median_tile_median=float(np.median(phase)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("prep", "ours", "max", "compare"))
    parser.add_argument("name")
    parser.add_argument("--root", type=Path, default=Path("/content/maxbench"))
    parser.add_argument(
        "--weights", type=Path, default=Path("/content/integration/models/wsm_v3.pt")
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--precision", choices=("bf16", "dec8"), default="dec8")
    parser.add_argument("--prior")
    args = parser.parse_args()
    if args.method == "prep":
        prepare()
        return
    require(
        sha(BOX) == json.loads(Path("input.json").read_bytes())["file"], "Input changed"
    )
    if args.method == "ours":
        stats = ours(args.weights, args.name)
    elif args.method == "max":
        stats = upstream(args.root.resolve(), args.batch, args.name, args.precision)
    else:
        stats = agreement(args.root.resolve(), args.prior, args.name)
    print(stats)
    atomic(f"{args.prior or ''}{args.name}.json", stats)


if __name__ == "__main__":
    main()
