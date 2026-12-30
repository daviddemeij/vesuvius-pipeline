"""Geometry scores in working scan voxels. The public comparison uses PHerc1667 level 2."""

import argparse
import ctypes
import ctypes.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .. import plan
from ..io import atomic, require, sha

PINS = {
    "unroll.map.00": "c570a33f5e5f9c98a7fbaddbc7cbcef118ca07168bf7e9cc425d6cba1c7af05a",
    "wall.npz": "42b954204c67fa8fbcf25554800d27947eafbb4b96fe881254373d30c35226ef",
}


def decompress(payload, size):
    try:
        import zstandard

        decoded = zstandard.ZstdDecompressor().decompress(payload, max_output_size=size)
        require(len(decoded) == size, "Unexpected reference segment length")
        return np.frombuffer(decoded, "u1")
    except ImportError:
        z = ctypes.CDLL(
            ctypes.util.find_library("zstd")
            or "/opt/homebrew/opt/zstd/lib/libzstd.dylib"
        )
        raw = np.empty(size, "u1")
        fn = z.ZSTD_decompress
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        fn.restype = ctypes.c_size_t
        require(
            fn(raw.ctypes.data, size, payload, len(payload)) == size,
            "Invalid zstd stream",
        )
        return raw


def reference(public):
    for k, v in PINS.items():
        require(sha(public / k) == v, "Reference changed")
    # Decode published byte planes as signed horizontal and vertical differences.
    with (public / "unroll.map.00").open("rb") as f:
        header = json.loads(f.readline())
        rows, width, span = header["h"], header["w"], header["block"]
        xyz = np.empty((rows, width, 3), "f4")
        for i, size in enumerate(header["xyz"]):
            start = i * span
            count = min(width - start, span)
            a = decompress(f.read(size), 12 * rows * count)
            q = a.reshape(4, -1).T.copy().view("<i4").reshape(rows, count, 3)
            np.cumsum(q, axis=0, out=q)
            np.cumsum(q, axis=1, out=q)
            xyz[:, start : start + count] = q / np.float32(header["scale"])
        maps = {}
        for key, size in header["maps"].items():
            ds = 4 if key == "x" else 1
            shape = ((rows + ds - 1) // ds, (width + ds - 1) // ds)
            maps[key] = decompress(f.read(size), int(np.prod(shape))).reshape(shape)
        require(not f.read(1), "Unexpected reference payload")
    with np.load(public / "wall.npz") as data:
        maps["wall"] = data["wall"]
    return xyz, maps


class Coverage:
    def __init__(self, volume=plan.A.volume):
        self.bins = {
            s: np.zeros(tuple((d + s - 1) // s for d in volume), bool) for s in (16, 32)
        }
        self.n = self.excess = self.square = self.pairs = self.clean = 0
        self.area = 0.0
        self.prev = None

    def add(self, p, g, axis):
        # p uses the working scan level. g accepts one measured surface per pixel.
        self.n += int(g.sum())
        points = np.rint(p[g]).astype("i4")
        for s, b in self.bins.items():
            idx = np.clip(points // s, 0, np.array(b.shape) - 1)
            b[tuple(idx.T)] = 1
        if self.prev is not None:
            p = np.concatenate([self.prev[0], p], axis=axis)
            g = np.concatenate([self.prev[1], g], axis=axis)
        self.prev = (np.take(p, [-1], axis=axis), np.take(g, [-1], axis=axis))
        ok = g[..., 1:, 1:] & g[..., :-1, 1:] & g[..., 1:, :-1] & g[..., :-1, :-1]
        a = p[..., 1:, 1:, :][ok]
        b = p[..., :-1, 1:, :][ok]
        c = p[..., 1:, :-1, :][ok]
        d = p[..., :-1, :-1, :][ok]
        u, v, w, t = b - a, c - a, c - d, b - d

        def norm(x):
            return np.sqrt(np.einsum("ij,ij->i", x, x))

        sides = np.stack([norm(x) for x in (u, v, w, t)])
        self.pairs += int(sides.size)
        self.excess += int((sides > 16).sum())
        self.square += int(ok.sum())
        k = (sides.min(0) > 4) & (sides.max(0) < 16)
        n1 = np.cross(u, v)
        n2 = np.cross(w, t)
        k &= np.einsum("ij,ij->i", n1, n2) > 0
        self.clean += int(k.sum())
        self.area += float(0.5 * (norm(n1)[k] + norm(n2)[k]).sum(dtype="f8"))


def data(folder):
    layout = json.loads((folder / "layout.json").read_text())
    p = np.empty((*layout["shape"], 3), "f4")
    ok = np.empty(layout["shape"], bool)
    col = 0
    for name in layout["chunks"]:
        with np.load(folder / name) as d:
            n = d["g"].shape[1]
            p[:, col : col + n] = d["zyx"].astype("f4") * 0.25 + 0.5
            ok[:, col : col + n] = (d["g"] >= 2) & (d["two"] == 0)
            col += n
    require(
        col == p.shape[1] and layout["pitch_cells"] == 4.0, "Unexpected pitch or length"
    )
    return p, ok


def uninterrupted(p, ok, steps=48):
    # Of measured starting points, how many have a full run of measured
    # samples in a positive direction? No wrap, skip, bridge or missing step.
    out = {}
    for axis, name in [(1, "along"), (0, "down")]:
        v = p.swapaxes(axis, 1)
        m = ok.swapaxes(axis, 1)
        total = regular = 0
        for i in range(0, len(v), 96):
            seg = v[i : i + 96]
            use = m[i : i + 96]
            d = np.diff(seg, axis=1)
            d2 = np.einsum("ijk,ijk->ij", d, d)
            covered = use[:, :-1] & use[:, 1:]

            def windows(g):
                counts = np.pad(np.cumsum(g, axis=1, dtype="i4"), ((0, 0), (1, 0)))
                return int((counts[:, steps:] - counts[:, :-steps] == steps).sum())

            total += windows(covered)
            regular += windows(covered & (d2 > 16) & (d2 < 256))
        out[name] = dict(
            measured=total, regular=regular, share=float(regular / ok.sum())
        )
    return out


def exhaustive(p, ok):
    """Check all measured starts, including each of the 16 sampling offsets."""
    row, col = np.nonzero(ok)
    phases = (row % 4) * 4 + col % 4
    counts = np.bincount(phases, minlength=16)
    pts = p[ok]
    tree = cKDTree(pts)
    hits = np.zeros((3, 16), "i8")
    for i in range(0, len(row), 65536):
        pairs = cKDTree(pts[i : i + 65536]).sparse_distance_matrix(
            tree, 10.0, output_type="ndarray"
        )
        a, b = i + pairs["i"], pairs["j"]
        far = ((row[a] - row[b]) ** 2 + (col[a] - col[b]) ** 2) >= 48**2
        d = np.full(65536, np.inf)
        np.minimum.at(d, pairs["i"][far], pairs["v"][far])
        for j, k in enumerate((5, 6, 10)):
            hits[j] += np.bincount(phases[np.flatnonzero(d <= k) + i], minlength=16)
    return dict(
        n=int(counts.sum()),
        offsets=counts.tolist(),
        distances={
            str(k): dict(n=int(h.sum()), offsets=h.tolist())
            for k, h in zip((5, 6, 10), hits)
        },
    )


def measure(p, visible):
    out = {}
    for axis, name in [(0, "axial"), (1, "across")]:
        v = p.swapaxes(axis, 0)
        m = visible.swapaxes(axis, 0)
        vals = []
        for i in range(0, len(v) - 12, 64):
            q = v[i : i + 76]
            t = m[i : i + 76]
            # Require all of the 13 samples and reject obvious jumps.
            d = np.linalg.norm(np.diff(q, axis=0), axis=-1)
            ok = t[1:] & t[:-1] & (d < 16) & (d > 4)
            count = np.cumsum(ok, axis=0, dtype="i2")
            k = (
                count[11:] - np.concatenate([np.zeros_like(count[:1]), count[:-12]])
            ) == 12
            arc = np.cumsum(d * ok, axis=0, dtype="f8")
            vals.append(
                (arc[11:] - np.concatenate([np.zeros_like(arc[:1]), arc[:-12]]))[k]
                / 96.0
            )
        val = np.concatenate(vals)
        val = np.maximum(1 / val, val)
        out[name] = dict(
            n=len(val),
            median=float(np.median(val)),
            p95=float(np.quantile(val, 0.95)),
            over25=float(np.mean(val > 1.25)),
        )
    return out


def shape_score(p, ok, scan):
    """Measure the full surface in this scan's voxel frame without building a 3D tree."""
    stats = Coverage(scan.volume)
    for col in range(0, p.shape[1], 512):
        stats.add(p[:, col : col + 512], ok[:, col : col + 512], 1)
    result = dict(
        measured=stats.n,
        quads=stats.square,
        regular=stats.clean,
        regular_cm2=stats.area * (scan.pitch / 10000) ** 2,
        edge_above_2=stats.excess / max(1, stats.pairs),
        cubes={str(k): int(mask.sum()) for k, mask in stats.bins.items()},
    )
    print("sample geometry", result, flush=True)
    result["runs"] = uninterrupted(p, ok)
    result["distortion"] = measure(p, ok)
    print("runs", result["runs"], flush=True)
    return result


def score(p, ok, *, native=False):
    result = shape_score(p, ok, plan.A)
    if native:
        from .proximity import exhaustive as indexed

        result["proximity"] = indexed(p, ok)
    else:
        result["proximity"] = exhaustive(p, ok)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reference", type=Path, help="Forrest's PHerc1667 max-unroll-20261227 folder"
    )
    parser.add_argument(
        "--layout", type=Path, help="If omitted, score Forrest's own sheet"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--native-proximity",
        action="store_true",
        help="Use the C++ grid index for the full proximity check",
    )
    args = parser.parse_args()
    require(not args.out.exists(), "Use a new report path")
    coords, maps = reference(args.reference)
    coords *= 2
    coords -= 0.5
    solid = (maps["g"] >= 2) & (maps["two"] == 0)
    if args.layout is None:
        result = score(coords, solid, native=args.native_proximity)
    else:
        folder = args.layout
        eligible = (
            solid & (maps["grit"] == 0) & (maps["hold"] == 0) & (maps["wall"] == 0)
        )
        q = coords[::4, ::4][eligible[::4, ::4]]
        grade = maps["g"][::4, ::4][eligible[::4, ::4]]
        del maps, eligible
        pts, ok = data(folder)
        result = score(pts, ok, native=args.native_proximity)
        result["layout"] = {
            n: sha(folder / n)
            for n in json.loads((folder / "layout.json").read_bytes())["chunks"]
        }
        ref_dist = cKDTree(pts[ok]).query(q, workers=3)[0]
        dist = cKDTree(coords[solid]).query(pts[::4, ::4][ok[::4, ::4]], workers=3)[0]
        result["overlap"] = dict(
            queries=len(q),
            matched=int((ref_dist <= 6).sum()),
            trusted=int((grade == 3).sum()),
            trusted_matched=int(((ref_dist <= 6) & (grade == 3)).sum()),
            reverse_queries=len(dist),
            reverse_matched=int((dist <= 6).sum()),
        )
    result["reference"] = PINS
    atomic(args.out, result)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
