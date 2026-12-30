"""Reusable CPU cut for one fixed set of weighted integer turn differences."""

import ctypes as C
import hashlib
import os
import platform
import subprocess
import tempfile
import weakref
from functools import lru_cache
from pathlib import Path

import numpy as np

EDGE = np.dtype([("a", "<i4"), ("b", "<i4"), ("k", "<i4"), ("w", "<f4")])
BK_FILES = ("graph.h", "block.h", "graph.cpp", "maxflow.cpp", "instances.inc")
BK_PACKAGE = BK_FILES + ("GPL.TXT", "README.TXT", "CHANGES.TXT")


class CutError(RuntimeError):
    """The dynamic solver cannot safely handle this solve."""


@lru_cache(maxsize=2)
def library(*, outside=False):
    source = (
        Path(__file__)
        .resolve()
        .with_name("outside_cut.cpp" if outside else "winding_cut.cpp")
    )
    flags = ["-O3", "-march=native", "-std=c++17", "-DNDEBUG", "-fPIC", "-shared"]
    key = hashlib.sha256(repr((flags, platform.system(), platform.machine())).encode())
    headers = [] if outside else [source.with_name("multilevel.h")]
    for path in [source, *headers, *(source.parent / "bk" / name for name in BK_FILES)]:
        key.update(path.read_bytes())
    folder = source.parent / ".build"
    folder.mkdir(exist_ok=True)
    target = folder / f"winding-{key.hexdigest()[:20]}.so"
    if not target.exists():
        # Concurrent workers can build the same revision. Never load a
        # partial library or reuse one built against different headers.
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            output = Path(temp) / "cut.so"
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    *flags,
                    "-isystem",
                    str(source.parent),
                    str(source),
                    "-o",
                    str(output),
                ],
                check=True,
            )
            output.replace(target)
    lib = C.CDLL(str(target))
    pointer = C.c_void_p
    lib.winding_step.argtypes = [
        C.POINTER(pointer),
        C.c_int,
        C.c_int,
        pointer,
        pointer,
        pointer,
        C.c_char_p,
        C.c_size_t,
    ]
    lib.winding_step.restype = C.c_int64
    if not outside:
        lib.winding_order.argtypes = [C.c_int, C.c_int] + [pointer] * 6
        lib.winding_order.restype = C.c_int
        lib.winding_descent.argtypes = [
            C.c_int,
            C.c_int,
            pointer,
            pointer,
            C.c_int,
            pointer,
            C.c_char_p,
            C.c_size_t,
        ]
        lib.winding_descent.restype = C.c_int
        lib.winding_coarse.argtypes = lib.winding_descent.argtypes
        lib.winding_coarse.restype = C.c_int
    lib.drop_cut.argtypes = [pointer]
    lib.drop_cut.restype = None
    return lib


class DynamicCut:
    """Call with an unchanged edge array and apply each positive move exactly once.

    The instance owns the search trees for one solve. Create another instance
    for a new seed, a reweighting, or a different graph.
    """

    def __init__(self, *, outside=False):
        try:
            self.lib = library(outside=True) if outside else library()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise CutError(f"unable to load dynamic BK: {exc}") from exc
        self.outside = outside
        self.state = C.c_void_p()
        self.edges = None
        self.close = weakref.finalize(self, self.lib.drop_cut, self.state)

    def _validate(self, y, e):
        if not self.close.alive:
            raise CutError("closed solver")
        if (
            e.dtype != EDGE
            or e.ndim != 1
            or not e.flags.c_contiguous
            or y.dtype != np.int32
            or y.ndim != 1
            or not y.flags.c_contiguous
            or not np.little_endian
            or e.ctypes.data % 4
            or y.ctypes.data % 4
        ):
            raise CutError("invalid graph or turn layout")
        if not (0 < len(y) < 2**30 and 0 < len(e) < 2**30):
            raise CutError("unsupported graph size")

    def solve(self, y, e, limit, *, positions=None, method="dynamic"):
        """Return the finest-level gains. Commit labels only after the checks pass."""
        self._validate(y, e)
        if self.outside or self.edges is not None or not 0 <= limit < 2**31:
            raise CutError("unsupported batch solve")
        if method not in ("dynamic", "coarse"):
            raise CutError(f"Unknown cut method {method!r}")
        if positions is None:
            graph, turns = e.copy(), y.copy()
        else:
            if positions.shape != (len(y), 3) or positions.dtype != np.float32:
                raise CutError("invalid slab positions")
            xyz = np.require(positions, requirements=["C", "A"])
            graph, turns = np.empty_like(e), np.empty_like(y)
            inverse = np.empty_like(y)
            rc = self.lib.winding_order(
                len(y),
                len(e),
                xyz.ctypes.data,
                y.ctypes.data,
                e.ctypes.data,
                turns.ctypes.data,
                graph.ctypes.data,
                inverse.ctypes.data,
            )
            if rc:
                raise CutError(f"spatial snapshot failed ({rc})")
        trace = np.empty(limit, dtype=np.int64)
        msg = C.create_string_buffer(256)
        run = (
            self.lib.winding_coarse if method == "coarse" else self.lib.winding_descent
        )
        n = run(
            len(y),
            len(e),
            graph.ctypes.data,
            turns.ctypes.data,
            limit,
            trace.ctypes.data,
            msg,
            len(msg),
        )
        if n < 0:
            raise CutError(msg.value.decode(errors="replace"))
        y[:] = turns if positions is None else turns[inverse]
        return trace[:n].tolist()

    def __call__(self, y, e):
        self._validate(y, e)
        # A caller can reweight the same NumPy buffer in place between
        # solves. Never apply old residuals to modified records.
        identity = hashlib.sha256(e).digest()
        if self.edges is None:
            self.edges = e
            self.shape = len(y), len(e), e.ctypes.data
            self.identity = identity
        if (
            self.edges is not e
            or identity != self.identity
            or self.shape != (len(y), len(e), e.ctypes.data)
        ):
            raise CutError("changed graph")
        move = np.empty(len(y), dtype=bool)
        msg = C.create_string_buffer(256)
        gain = self.lib.winding_step(
            C.byref(self.state),
            len(y),
            len(e),
            e.ctypes.data,
            y.ctypes.data,
            move.ctypes.data,
            msg,
            len(msg),
        )
        if gain < 0:
            self.close()
            raise CutError(msg.value.decode(errors="replace"))
        return gain, move
