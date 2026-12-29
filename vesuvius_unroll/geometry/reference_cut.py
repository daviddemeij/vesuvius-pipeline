"""Original PyMaxflow unit cut and shared turn graph primitives."""

import ctypes as C
import subprocess
import tempfile
from pathlib import Path

import maxflow
import numpy as np


def ptr(a):
    if not a.flags.c_contiguous:
        raise ValueError("Non-contiguous turn solver array")
    return C.c_void_p(a.ctypes.data)


src = Path(__file__).resolve().with_name("turns.cpp")
library = src.with_suffix(".so")
if not library.exists() or library.stat().st_mtime < src.stat().st_mtime:
    with tempfile.TemporaryDirectory(dir=src.parent) as temp:
        output = Path(temp) / "turns.so"
        subprocess.run(
            [
                "c++",
                "-O3",
                "-march=native",
                "-fPIC",
                "-shared",
                "-std=c++17",
                str(src),
                "-o",
                str(output),
            ],
            check=True,
        )
        output.replace(library)
lib = C.CDLL(str(library))


def unit(y, e, split=None):
    # For exact links the cut pays one weight. For the other links only
    # their signed slope matters. A simultaneous -1 move is equivalent to
    # raising the complementary set, since there is no absolute turn prior.
    h = np.zeros(len(y), "i8")
    a = np.empty(len(e), "i4")
    b = np.empty_like(a)
    w = np.empty(len(e), "i8")
    m = lib.incidence(len(e), ptr(e), ptr(y), ptr(h), ptr(a), ptr(b), ptr(w))
    a, b, w = a[:m], b[:m], w[:m]
    if split is not None and m:
        degree = np.bincount(a, minlength=len(y)) + np.bincount(b, minlength=len(y))
        hub = int(degree.argmax())
        if degree[hub] >= split:
            # Conditioning the hub on each side converts all its incident
            # edges into unary terms. This avoids scanning a huge neighbor
            # list on every flow augmentation in the contracted graph.
            left, right = a == hub, b == hub
            spoke = np.zeros_like(h)
            np.add.at(spoke, b[left], w[left])
            np.add.at(spoke, a[right], w[right])
            other = ~(left | right)
            a, b, w = a[other], b[other], w[other]
            offset = int(h[hub] + spoke.sum())
            h[hub] = 0
            low, x = cut(a, b, w, h + spoke)
            high, z = cut(a, b, w, h - spoke)
            if high - offset >= low:
                z[hub] = True
                return high - offset, z
            x[hub] = False
            return low, x
    return cut(a, b, w, h)


def cut(a, b, w, h):
    g = maxflow.Graph[int](len(h), len(a))
    nodes = g.add_nodes(len(h))
    g.add_edges(a, b, w, w)
    src = np.maximum(-h, 0)
    g.add_grid_tedges(nodes, src, np.maximum(h, 0))
    gain = src.sum() - g.maxflow()
    return int(gain), ~g.get_grid_segments(nodes)
