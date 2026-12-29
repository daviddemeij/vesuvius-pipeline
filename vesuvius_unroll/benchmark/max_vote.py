"""Time the PHerc1667 graph builders on one paired dense box, stopping before solving."""

import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..geometry import build
from ..io import atomic, sha, require
from ..wsm.archive import compress_bytes, _SPILL_CODEC
from .max_wsm import plan, packed, ORIGIN, SHAPE, windows


def pair(tile, ap, wt, codec):
    phase, band, fg = packed(tile)
    q = np.rint(phase * 2048)
    require(q.min() >= -32768 and q.max() <= 32767, "Would clip phase")
    arrays = q.astype("<i2"), band, fg.astype("u1")
    payload = b"".join(x.tobytes() for x in arrays)
    require(codec(str(wt).encode(), payload) == 0, "WT1 roundtrip failed")
    chunks = [compress_bytes(x, _SPILL_CODEC, x.dtype.itemsize) for x in arrays]
    ap.write_bytes(
        struct.pack("<4sIIIffQQQ", b"AP97", 96, 96, 96, 0, 1 / 2048, *map(len, chunks))
        + b"".join(chunks)
    )
    for before, after in zip(arrays, packed(ap)):
        require(
            np.array_equal(
                before * (1 / 2048) if before is arrays[0] else before, after
            ),
            "AP97 roundtrip failed",
        )
    return hashlib.sha256(payload).hexdigest()


def prepare(src, root, codec):
    codec = ctypes.CDLL(str(codec.resolve())).packcheck
    codec.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    rows = []
    hashes = []
    for i, shift in enumerate(plan.OFFSETS):
        wt = root / f"p{i}"
        wt.mkdir()
        with (wt / "tiles.tsv").open("w") as f:
            for j, pos in windows(shift).items():
                name = f"t{j:07d}.bin"
                xyz = (np.array(pos) - shift) // 154 + 200
                print(j, *xyz, *(np.array(pos) + 192), sep="\t", file=f)
                h = pair(
                    src / f"grid{i + 1}" / name,
                    root / f"{len(rows)}.ap",
                    wt / name,
                    codec,
                )
                rows.append([*xyz, *pos, 192, 192, 192, i])
                hashes.append(h)
    require(len(rows) == 128, "Wrong grid")
    return np.array(rows, "i4"), hashes


def rolling(root, rows, curve, out):
    shape = np.array(SHAPE) // 2
    origin = rows[:, 3] // 2
    boundary = np.zeros(shape[1:], "u8")
    scratch = np.empty_like(boundary)
    params = np.full((len(rows), 3), np.nan, "f4")
    cache = {}
    n = m = points = 0

    def decode(i):
        z, y, x = rows[i, 3:6] // 2
        ctr = [
            np.interp(z + 47.5, curve[:, 0], curve[:, j]) - d
            for j, d in enumerate((y, x), 1)
        ]
        return i, build.read((root / f"{i}.ap").read_bytes(), ctr)

    for z in range(0, shape[0], 64):
        stop = min(z + 64, shape[0])
        known = np.flatnonzero((origin + 96 > z) & (origin < stop + 48))
        use = known[origin[known] < stop]
        require(len(use) > 0, "Empty band")
        with ThreadPoolExecutor(5) as pool:
            cache.update(pool.map(decode, [i for i in known if i not in cache]))
        par = build.align(*build.arrays(known, rows, cache), params[known])
        params[use] = par[origin[known] < stop]
        tiles, data, _ = build.arrays(use, rows, cache)
        for zp in range(z, stop, 16):
            h = build.plane(
                zp,
                shape,
                tiles,
                data,
                params[use],
                n,
                boundary,
                scratch,
                out / f"b{zp}.bin",
            )
            boundary, scratch = scratch, boundary
            n += int(h[1])
            m += int(h[2])
            points += int(h[3])
    return dict(patches=n, links=m, points=points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("src", "binary", "codec", "line", "work"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    root = args.work
    root.mkdir()
    rows, hashes = prepare(args.src, root, args.codec)
    curve = (np.loadtxt(args.line) - np.array(ORIGIN) - 0.5) * 0.5
    output = dict(
        tiles=hashes, centerline=sha(args.line), binary=sha(args.binary), times=[]
    )
    for run in range(4):
        for who in ["rolling", "max"] if run % 2 == 0 else ["max", "rolling"]:
            out = root / f"{who}-{run}"
            out.mkdir()
            start = time.perf_counter()
            if who == "rolling":
                record = rolling(root, rows, curve, out)
            else:
                cmd = [
                    args.binary,
                    "vote",
                    out / "vote",
                    *map(str, SHAPE),
                    *[f"{root}/p{i},192,1,-192,-192,-192" for i in range(4)],
                    "--org",
                    ",".join(map(str, ORIGIN)),
                    "--umb",
                    args.line,
                    "--sense",
                    "-1",
                    "--vote",
                    "0",
                    "--lam",
                    ".1",
                    "--sect",
                    "128,32,8",
                    "--keep",
                    "2",
                ]
                log = subprocess.check_output(
                    cmd, text=True, env=dict(os.environ, UW_THREADS="8")
                )
                require(
                    "128 tiles of 4 passes" in log and "kept" in log, "Incomplete vote"
                )
                record = {"log": log.replace(str(out), "out")}
            elapsed = time.perf_counter() - start
            size = sum(x.stat().st_size for x in out.iterdir())
            print(run, who, elapsed, size, flush=True)
            output["times"].append(
                dict(method=who, warmup=run == 0, seconds=elapsed, bytes=size, **record)
            )
            atomic(root / "receipt.json", output)


if __name__ == "__main__":
    main()
