"""Decode the stock AP97 format and synchronize tile sign and fractional phase."""

import ctypes as C
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from numcodecs import blosc
from scipy.spatial import cKDTree

src = Path(__file__).with_name("cells.cpp")
libfile = src.with_suffix(".so")


def compile_cells():
    flags = ["-std=c++17", "-O3", "-march=native", "-fPIC", "-shared"]
    if sys.platform == "darwin":
        flags += [
            "-Xpreprocessor",
            "-fopenmp",
            "-I/opt/homebrew/opt/libomp/include",
            "-L/opt/homebrew/opt/libomp/lib",
            "-Wl,-rpath,/opt/homebrew/opt/libomp/lib",
            "-lomp",
        ]
    else:
        flags += ["-fopenmp"]
    subprocess.run(["c++", *flags, str(src), "-o", str(libfile) + ".tmp"], check=True)
    Path(str(libfile) + ".tmp").replace(libfile)


if not libfile.exists() or src.stat().st_mtime > libfile.stat().st_mtime:
    compile_cells()
lib = C.CDLL(str(libfile.resolve()))


def ptr(a):
    assert a.flags.c_contiguous
    return C.c_void_p(a.ctypes.data)


blosc.set_nthreads(1)


def read(raw, ctr):
    tag, z, y, x, mean, scale, a, b, c = struct.unpack_from("<4sIIIffQQQ", raw)
    assert tag == b"AP97" and (z, y, x) == (96, 96, 96) and 48 + a + b + c == len(raw)
    assert np.isfinite(mean + scale) and 0 < scale < 1
    view = memoryview(raw)[48:]
    phi, band, fg = [
        blosc.decompress(chunk) for chunk in (view[:a], view[a : a + b], view[a + b :])
    ]
    assert [len(phi), len(band), len(fg)] == [96**3 * k for k in (2, 1, 1)]
    data = np.empty((96, 96, 96, 2), "u1")
    stats = np.zeros(6, "f4")
    lib.compact(
        phi,
        C.c_float(mean),
        C.c_float(scale),
        band,
        fg,
        ptr(data),
        C.c_float(ctr[0]),
        C.c_float(ctr[1]),
        ptr(stats),
    )
    assert np.isfinite(stats).all()
    return data, stats


def arrays(ids, grid, cache):
    tiles = np.column_stack([grid[ids, 3:6] // 2, ids]).astype("i4", order="C")
    pointers = np.array([cache[i][0].ctypes.data for i in ids], dtype=np.uintp)
    stats = np.stack([cache[i][1] for i in ids])
    return tiles, pointers, stats


def align(tiles, data, stats, fixed):
    n = len(tiles)
    pairs = (
        cKDTree(tiles[:, :3])
        .query_pairs(86, p=np.inf, output_type="ndarray")
        .astype("i4", order="C")
    )
    obs = np.zeros((len(pairs), 5), "f4")
    lib.correlate(
        n, ptr(tiles), ptr(data), len(pairs), ptr(pairs), ptr(stats), ptr(obs)
    )
    a, b = pairs.T
    count, sim, dp, anti, ds = obs.T
    size, origin, R, radial, gmag, density = stats.T
    # Matched-phase or reversed-phase agreement after removing independent
    # constant shifts. Weak gradient and tiny overlaps do not decide direction.
    support = np.maximum(count - 15, 0) ** 0.78
    contrast = sim - anti
    J = support * contrast * np.maximum(np.maximum(sim, anti) - 0.25, 0)

    def gather(w, v):
        return np.bincount(a, w, minlength=n) + np.bincount(b, v, minlength=n)

    degree = gather(abs(J), abs(J))
    prior = radial * (3 + 0.095 * degree)
    known = np.isfinite(fixed[:, 0])
    sign = np.where(radial > 0, 1.0, -1.0)
    sign[known] = fixed[known, 0]
    for _ in range(14):
        vote = gather(J * sign[b], J * sign[a]) + prior
        bias = 0.16 * degree * sign
        update = np.where(vote + bias > 0, 1.0, -1.0)
        update[known] = fixed[known, 0]
        if np.array_equal(update, sign):
            break
        sign = update
    same = sign[a] == sign[b]
    corr = np.where(same, sim, anti)
    shift = np.where(same, dp, ds) * sign[a]
    confidence = support * np.maximum(corr - 0.4, 0) ** 2
    strength = gather(confidence, confidence)
    # Anchor to WSM's own high-band cells. No published reference or ink
    # influences any of these parameters.
    origin = sign * origin
    center = origin * np.clip(R / 0.55, 0, 1)
    center[known] = fixed[known, 1]
    anchor = (0.12 + R**2) * (strength + 2)
    for _ in range(5):
        e = shift - center[a] + center[b]
        e -= np.rint(e)
        d = origin - center
        update = (
            gather(confidence * e, -confidence * e) + anchor * (d - np.rint(d))
        ) / (strength + anchor)
        center[~known] += 0.6 * update[~known]
    center -= np.rint(center)
    match = corr * np.cos(2 * np.pi * (shift - center[a] + center[b]))
    score = gather(support * match, support * match) / np.maximum(
        gather(support, support), 1
    )
    worth = np.clip(score, 0.0, 1.0)
    # Isolated edges have no overlap vote. Preserve well-defined WSM sheets,
    # with reduced contribution, and keep low-confidence support explicit.
    weak = (degree < 3) & (R > 0.50) & (abs(radial) > 0.35) & (gmag > 0.013)
    worth[weak] = np.maximum(worth[weak], 0.25)
    worth[(worth < 0.20) | (size < 1024) | (gmag < 0.006) | (density < 0.001)] = 0
    par = np.column_stack([sign, center, worth]).astype("f4", order="C")
    par[known] = fixed[known]
    return par
