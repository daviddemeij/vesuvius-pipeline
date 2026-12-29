"""One measured surface, fixed depth convention, immutable displacement."""

import ctypes as C
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from ..plan import layout_shape

H, W = layout_shape()
T = 36
NY, NX = (H + 41) // T, (W + 41) // T

GRID = (109, 62, 62)
PACK = np.dtype(
    [("pos", "<u2", (3,)), ("normal", "i1", (3,)), ("move", "i1", (2,)), ("g", "u1")]
)
assert PACK.itemsize == 12


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_grid(root, pins):
    if json.loads((root / "layout.json").read_bytes())["shape"] != [H, W]:
        raise ValueError("Unexpected map shape")
    grid = np.zeros((max(H + 48, NY * T + 14), max(W + 48, NX * T + 14)), PACK)
    for x in range(0, W, 2048):
        name = f"map-{x:06d}.npz"
        a, b, c = [root / f / name for f in ("", "attachments", "strain")]
        for p in (a, b, c):
            if digest(p) != pins[p.relative_to(root).as_posix()]:
                raise ValueError("Grid changed")
        with np.load(a) as s, np.load(b) as t, np.load(c) as d:
            m = s["g"] >= 2
            q = t["proposal"]
            ok = m & (s["two"] == 0)
            restore = (q > 0) & (q <= 2)
            if np.any(restore & (~m | ok)):
                raise ValueError("Unverified recovery")
            v = grid[7 : 7 + H, 7 + x : 7 + x + m.shape[1]]
            v["pos"] = s["zyx"]
            v["normal"] = s["normal"]
            v["move"] = d["uv"]
            v["g"] = ok.astype("u1") + restore * 2
            if np.any((v["g"] == 0) & np.any(v["move"] != 0, 2)):
                raise ValueError("Warp support")
    if not grid["g"].any():
        raise ValueError("Surface area mismatch")
    return grid


def planner():
    src = Path(__file__).with_name("plan.cpp")
    so = src.with_name("native_plan.so")
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-fPIC",
                "-shared",
                str(src),
                "-o",
                str(so),
            ],
            check=True,
        )
    lib = C.CDLL(str(so.resolve()))
    lib.scan.argtypes = [C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    return lib.scan


def plan(grid, inv, start=0):
    scan = planner()
    available = np.zeros(GRID, "u1")
    available[tuple(np.array(list(inv)).T)] = 1
    bands = []
    for j in range(start, NY):
        line = grid[j * T : j * T + 50]
        core = line["g"][1:-1].any(0)
        live = np.flatnonzero(
            np.lib.stride_tricks.sliding_window_view(core[1:], 48)[::36][:NX].any(-1)
        )
        if not len(live):
            bands.append([])
            continue
        chunks = np.zeros(GRID, "u1")
        scan(
            line.shape[1], int(live[-1]) * T + 50, line.ctypes.data, chunks.ctypes.data
        )
        ids = np.flatnonzero((chunks & available).ravel())
        bands.append([(live, ids)])
    return bands


# Blocks consist of 128 consecutive strides. Cells are centered at u+.5.
# A six-cell leading margin places edges near window centers.
B = 128
NB = (NX + B - 1) // B
STEP = 288
PAD = 48
assert NX * T - 6 >= W and NY * T - 6 >= H


def key(y, b):
    return f"band-{y:02}-{b:02}.npz"


def band(y):
    return f"band-{y:02}.json"
