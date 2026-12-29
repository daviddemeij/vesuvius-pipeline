"""Reversible 2D strain correction for a frozen, anchored 846B map."""

import ctypes as C
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..io import atomic, require, sha
from .surface import surfaces

BASE = Path("layout")
OUT = BASE / "strain"
N = 24


def native():
    src = Path(__file__).with_suffix(".cpp")
    so = src.with_name("native_strain.so")
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            [
                "c++",
                "-O3",
                "-march=native",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(src),
                "-o",
                str(so) + ".tmp",
            ],
            check=True,
        )
        Path(str(so) + ".tmp").replace(so)
    return C.CDLL(str(so.resolve()))


def ptr(*xs):
    for x in xs:
        require(x.flags.c_contiguous, "Noncontiguous")
        yield C.c_void_p(x.ctypes.data)


def fit(lib, p, mask):
    h, w = mask.shape
    require(
        p.shape == (h, w, 3) and p.dtype == np.uint16 and mask.itemsize == 1,
        "Invalid frame",
    )
    d = np.zeros((h, w, 2), "i1")
    work = np.zeros((5, h, w, 2), "f4")
    lib.fit(h, w, *ptr(p, mask, d, work[0], work[3], work[4]), N)
    return d


def run():
    lib = native()
    OUT.mkdir(exist_ok=True)
    spec = json.loads((BASE / "layout.json").read_text())
    h, w = spec["shape"]
    p = np.zeros((h, w, 3), "u2")
    mask = np.zeros((h, w), "u1")
    d = np.zeros((h, w, 2), "i1")
    for xyz, m, x, _, _ in surfaces(BASE, method="anchored"):
        p[:, x : x + m.shape[1]] = xyz
        mask[:, x : x + m.shape[1]] = m
    require(mask.any(), "Empty geometry")
    print("loaded", flush=True)

    def job(x):
        left = max(0, x - N - 2)
        right = min(x + 512 + N + 2, w)
        end = min(x + 512, w)
        out = fit(lib, p[:, left:right].copy(), mask[:, left:right].copy())
        d[:, x:end] = out[:, x - left : end - left]

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(job, range(0, w, 512)))
    print("solved", flush=True)
    # Non-overlapping writes, including the 12-cell forward/backward halos.
    stop = np.zeros_like(mask)

    def protect(x):
        lib.protect(h, w, x, min(w, x + 512), *ptr(p, mask, d, stop))
        lib.guard(h, w, x, min(w, x + 512), *ptr(p, mask, d, stop))

    with ThreadPoolExecutor(6) as pool:
        for start in [0, 512]:
            list(pool.map(protect, range(start, w, 1024)))
    d[stop > 0] = 0
    print("protected", int(stop.sum()), flush=True)

    def audit(x):
        a = np.zeros((3, 3, 2, 4))
        lib.audit(h, w, x, min(w, x + 512), *ptr(p, mask, d, a))
        return a

    with ThreadPoolExecutor(6) as pool:
        a = sum(pool.map(audit, range(0, w, 512)))
    stats = {}
    for i, axis in enumerate(("horizontal", "vertical", "diagonal")):
        for j, k in enumerate((1, 4, 12)):
            m = a[i, j]
            m[:, 1] /= m[:, 0]
            stats[axis + str(k)] = m.tolist()
            print(axis, k, m[:, 1:3].tolist(), flush=True)
    files = {}
    maximum = 0
    for i, name in enumerate(spec["chunks"]):
        sl = slice(2048 * i, 2048 * (i + 1))
        q = d[:, sl].copy()
        require(not np.any(q[mask[:, sl] == 0]), "Motion outside support")
        maximum = max(maximum, int((q.astype("i2") ** 2).sum(-1).max()))
        np.savez_compressed(OUT / name, uv=q)
        files[name] = sha(OUT / name)
    require(maximum < 2048, "Fold bound")
    controls = {}
    source = Path(__file__)
    atomic(
        OUT / "receipt.json",
        dict(
            files=files,
            checks=controls,
            metrics=stats,
            columns=["count", "mean_abs_log_length_ratio", "outside_2x", "outside_4x"],
            order=["native", "corrected"],
            protected=int(stop.sum()),
            units="add signed (u,v) /128 to native map-cell centers",
            cycles=N,
            max_displacement_voxels=maximum**0.5 / 16,
            unroll=sha(BASE / "layout.json"),
            mask=sha(BASE / "attachments/receipt.json"),
            code=sha(source),
            native=sha(source.with_suffix(".cpp")),
        ),
    )
