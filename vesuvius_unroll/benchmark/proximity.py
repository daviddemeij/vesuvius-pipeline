"""Exhaustive sheet proximity with an in-memory spatial index."""

import argparse
import ctypes as C
import json
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from ..io import atomic, require, sha


@lru_cache(maxsize=1)
def native():
    omp = (
        ["-fopenmp"]
        if sys.platform != "darwin"
        else [
            "-Xpreprocessor",
            "-fopenmp",
            "-L/opt/homebrew/opt/libomp/lib",
            "-Wl,-rpath,/opt/homebrew/opt/libomp/lib",
            "-lomp",
        ]
    )
    src = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory() as folder:
        library = Path(folder) / "proximity.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                *omp,
                str(src),
                "-o",
                str(library),
            ],
            check=True,
        )
        lib = C.CDLL(str(library))
    lib.near_sheet.argtypes = [C.c_int, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p]
    lib.near_sheet.restype = C.c_int
    i, p = C.c_int, C.c_void_p
    lib.index_primary.argtypes = [p, i, i, i, i, p, p]
    lib.index_primary.restype = i
    lib.uncovered.argtypes = [p, i, i, i, p, p, i, p, i, p]
    lib.uncovered.restype = None
    lib.nearest6.argtypes = [p, i, p, i, p]
    lib.nearest6.restype = i
    lib.sheet_runs.argtypes = [i, i, p, p, p, i, p, p]
    lib.sheet_runs.restype = i
    return lib


def nearest6(reference, queries):
    """Return original row indices of neighbors at most six voxels away or -1."""
    for a in (reference, queries):
        require(
            a.ndim == 2
            and a.shape[1] == 3
            and a.dtype == np.float32
            and len(a) < 2**31,
            "Expected float32 point rows",
        )
    ref, q = (np.require(a, requirements=["C", "A"]) for a in (reference, queries))
    out = np.empty(len(q), "i4")
    code = native().nearest6(
        ref.ctypes.data, len(ref), q.ctypes.data, len(q), out.ctypes.data
    )
    require(code == 0, f"Nearest neighbor search failed ({code})")
    return out


class Primary:
    """Hold an immutable spatial index of physical positions in quarter voxels."""

    def __init__(self, points):
        self._check(points)
        require(len(points) > 0, "Empty primary surface")
        self._xyz = np.array(points, order="C", copy=True)
        shape = tuple(map(int, points.max(0) // 64 + 1))
        require(np.prod(shape) < 120_000_000, "Spatial grid too large")
        self._head = np.full(shape, -1, "i4")
        self._next = np.empty(len(points), "i4")
        code = native().index_primary(
            self._xyz.ctypes.data,
            len(points),
            *shape,
            self._head.ctypes.data,
            self._next.ctypes.data,
        )
        require(code == 0, "Invalid spatial index")

    @staticmethod
    def _check(points):
        require(
            points.dtype == np.uint16
            and points.ndim == 2
            and points.shape[1] == 3
            and len(points) < 2**31,
            "Expected quarter voxel coordinates",
        )

    def far(self, queries, radius):
        self._check(queries)
        require(
            isinstance(radius, int) and 0 <= radius <= 64,
            "Invalid radius in quarter voxels",
        )
        q = np.require(queries, requirements=["C", "A"])
        keep = np.empty(len(q), "?")
        native().uncovered(
            self._xyz.ctypes.data,
            *self._head.shape,
            self._head.ctypes.data,
            self._next.ctypes.data,
            len(q),
            q.ctypes.data,
            radius,
            keep.ctypes.data,
        )
        return keep


def radius(p, mask):
    require(
        p.shape == (*mask.shape, 3)
        and mask.ndim == 2
        and mask.dtype == np.bool_
        and p.dtype == np.float32,
        "Expected float32 positions and a boolean sheet mask",
    )
    xyz = np.require(p, requirements=["C", "A"])
    keep = np.ascontiguousarray(mask)
    out = np.zeros(mask.shape, dtype="u1")
    code = native().near_sheet(
        *keep.shape, xyz.ctypes.data, keep.ctypes.data, out.ctypes.data
    )
    require(code == 0, f"Proximity index failed ({code})")
    return out


def summary(keep, near):
    hist = np.zeros((4, 16), "i8")
    for start in range(0, len(keep), 64):
        region = slice(start, start + 64)
        r, c = np.nonzero(keep[region])
        phase = (r % 4) * 4 + c % 4
        key = phase + 16 * near[region][r, c]
        hist += np.bincount(key, minlength=64).reshape(4, 16)
    counts = hist.sum(0)
    hits = hist[1:].cumsum(0)
    return dict(
        n=int(counts.sum()),
        offsets=counts.tolist(),
        distances={
            str(k): dict(n=int(h.sum()), offsets=h.tolist())
            for k, h in zip((5, 6, 10), hits, strict=True)
        },
    )


def exhaustive(p, mask):
    return summary(mask, radius(p, mask))


def audit(folder: Path):
    """Report the full mask and, where available, retained and new populations."""
    from .compare import data

    p, mask = data(folder)
    radii = radius(p, mask)
    result = dict(full=summary(mask, radii))
    spec = json.loads((folder / "layout.json").read_bytes())
    if spec.get("trace_fit"):
        groups = []
        for name in spec["chunks"]:
            with np.load(folder / name) as f:
                groups.append(f["traced"])
        traced = np.hstack(groups)
        require(
            traced.shape == mask.shape and traced.dtype == np.bool_,
            "Invalid trace flags",
        )
        result["original"] = summary(mask & ~traced, radii)
        result["traced"] = summary(mask & traced, radii)
    result["layout"] = sha(folder / "layout.json")
    result["maps"] = {name: sha(folder / name) for name in spec["chunks"]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    atomic(args.out, audit(args.layout))


class SlabPrimary:
    """Exact quarter-voxel queries with at most two resident spatial grids.

    Partition once in Z, keeping only the packed coordinates of distant
    slabs. Each local index has a 16-voxel halo, inclusive on both sides.
    """

    def __init__(self, chunks, depth=1024):
        require(isinstance(depth, int) and 64 <= depth <= 4096, "Invalid slab")
        self.depth = depth
        self.parts = {}
        self.size = 0
        self.cache = {}
        for points in chunks:
            Primary._check(points)
            self.size += len(points)
            for block, idx in self.groups(points):
                self.parts.setdefault(block, []).append(
                    points[idx].copy() if isinstance(idx, slice) else points[idx]
                )
        require(self.size > 0, "Empty primary surface")

    def groups(self, points):
        if not len(points):
            return
        ids = points[:, 0] // self.depth
        if ids.min() == ids.max():
            yield int(ids[0]), slice(None)
            return
        order = np.argsort(ids, kind="stable")
        blocks, starts = np.unique(ids[order], return_index=True)
        for block, rows in zip(blocks, np.split(order, starts[1:]), strict=True):
            yield int(block), rows

    def slab(self, block):
        """Return coordinates covering all possible neighbors of this slab."""
        lo = max(0, block * self.depth - 64)
        hi = (block + 1) * self.depth + 64
        parts = list(self.parts.get(block, ()))
        for b in (block - 1, block + 1):
            for p in self.parts.get(b, ()):
                z = p[:, 0].astype("i4")
                parts.append(p[(z >= lo) & (z < hi)])
        points = np.concatenate(parts) if parts else np.empty((0, 3), "u2")
        return lo, points

    def far(self, queries, radius):
        Primary._check(queries)
        require(isinstance(radius, int) and 0 <= radius <= 64, "Invalid radius")
        keep = np.ones(len(queries), bool)
        for block, idx in self.groups(queries):
            if block not in self.cache:
                if len(self.cache) >= 2:
                    self.cache.pop(next(iter(self.cache)))
                origin, points = self.slab(block)
                points[:, 0] -= origin
                self.cache[block] = origin, Primary(points) if len(points) else None
            origin, index = self.cache[block]
            if index is not None:
                q = queries[idx].copy()
                q[:, 0] -= origin
                keep[idx] = index.far(q, radius)
        return keep
