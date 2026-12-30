"""Geometry-only second flattening of a measured surface.

The solver returns a coarse forward field in map-index units. Sampling it
returns positions in the original CT frame and a nearest input ID for every
resampled position. More output pixels do not imply more observations.
"""

import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from ..io import require

SOURCE = Path(__file__).with_suffix(".cpp")
LIMIT = 280_000_000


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
    with tempfile.TemporaryDirectory() as work:
        lib = Path(work) / "regrid.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                *omp,
                str(SOURCE),
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = C.CDLL(str(lib))
    i, f, p = C.c_int, C.c_float, C.c_void_p
    fn.check_positions.argtypes = [i, p, p]
    fn.fit.argtypes = [i, i, i, p, p, f, f, i, i, f, f, f, p]
    fn.fair.argtypes = [i, i, p, p, p, i, f, f, f, f]
    fn.guard_symmetric.argtypes = [i, i, f, p, f]
    fn.ridge.argtypes = [i, i, p, p, p, f]
    fn.sample.argtypes = [i, i, i, p, p, p, i, i, i, i, p, p, p, p, p, p]
    return fn


def check(p, mask):
    require(
        mask.ndim == 2
        and mask.dtype == bool
        and p.shape == (*mask.shape, 3)
        and p.dtype == np.float32
        and min(mask.shape) >= 2
        and max(mask.shape) <= 200_000
        and mask.size <= LIMIT
        and mask.any(),
        "Expected float32 ZYX and nonempty bool support",
    )
    p, mask = (np.require(x, requirements=["C", "A"]) for x in (p, mask))
    require(
        native().check_positions(mask.size, p.ctypes.data, mask.ctypes.data) == 0,
        "Invalid source positions",
    )
    return p, mask


@dataclass(frozen=True)
class Fit:
    """Symmetric Dirichlet fit with bounded crease correction."""

    step: int = 2
    screen: float = 1e-8
    weak: float = 0.0003
    rounds: int = 42
    sweeps: int = 6
    prior: float = 0.0003
    coupling: float = 0.30
    scale: float = 1.0
    determinant: float = 0.16
    robust: bool = True
    symmetric: bool = True

    def validate(self):
        require(self == Fit(), "Unsupported metric parameters")


def fair(p, mask, *, after, config=Fit(), diagnostics=None):
    """Relax an interior point relative to its original tangent plane.

    The first pass reduces the effect of small kinks on distance estimates.
    The second pass regularizes inverse samples. Each stage has its own cap
    on normal and tangential motion in CT voxels. No holes are filled.
    """
    p, mask = check(p, mask)
    require(type(after) is bool, "Expected a stage selector")
    config.validate()
    settings = (9, 2.0, 0.25, 0.4, 0.03) if after else (2, 1.0, 0.7, 0.45, 0.2)
    result = p.copy()
    rc = native().fair(
        *mask.shape, p.ctypes.data, mask.ctypes.data, result.ctypes.data, *settings
    )
    require(rc == 0, "Surface regularization failed")
    if after:
        moves = native().ridge(
            *mask.shape, p.ctypes.data, mask.ctypes.data, result.ctypes.data, 3.5
        )
        require(0 <= moves <= mask.size, "Invalid crease adjustment")
        if diagnostics is not None:
            diagnostics["crease_moves"] = moves
    return result


def fit(p, mask, config=Fit()):
    """Compute an in-plane displacement at each knot, including the last edge."""
    config.validate()
    p, mask = check(p, mask)
    step = config.step
    shape = tuple(-(-s // step) + 1 for s in mask.shape)
    field = np.zeros((*shape, 2), "f4")
    fn = native()
    rc = fn.fit(
        *mask.shape,
        step,
        p.ctypes.data,
        mask.ctypes.data,
        config.screen,
        config.weak,
        config.rounds,
        config.sweeps,
        config.prior,
        config.coupling,
        config.scale,
        field.ctypes.data,
    )
    require(rc == 0 and np.isfinite(field).all(), "Metric solve failed")
    passes = fn.guard_symmetric(*shape, step, field.ctypes.data, config.determinant)
    require(passes >= 0 and np.isfinite(field).all(), "Unresolved cell fold")
    return field, passes


def sample(p, mask, field, step, *, normals=None, diagnostics=None):
    """Sample an injective forward deformation, keeping nearest source IDs.

    Return positions, support mask, original row-major IDs (-1 where absent),
    and the output origin (row, column) in the deformed map. Missing input
    points never become source IDs. Restart from the original observations
    whenever fitting another field.

    With unit normal inputs, omit opposite-facing neighbors and append
    weighted signed-byte unit normals to the result, in scan ZYX.
    """
    require(type(step) is int and 2 <= step <= 16, "Invalid step")
    p, mask = check(p, mask)
    shape = tuple(-(-s // step) + 1 for s in mask.shape)
    require(
        field.shape == (*shape, 2) and field.dtype == np.float32,
        "Invalid displacement",
    )
    field = np.require(field, requirements=["C", "A"])
    # Reduce each component separately. Both extrema propagate NaN, and the
    # strict bounds reject it without a field-sized temporary array.
    low = np.array([field[..., i].min() for i in (1, 0)])
    high = np.array([field[..., i].max() for i in (1, 0)])
    require((low > -200_000).all() and (high < 200_000).all(), "Invalid displacement")
    origin = np.floor(low).astype(int) - 1
    extent = np.ceil(high).astype(int) + 2
    dims = tuple(map(int, extent + mask.shape - origin))
    require(dims[0] * dims[1] <= LIMIT, "Deformation exceeds output limits")
    pos = np.zeros((*dims, 3), "f4")
    valid = np.zeros(dims, "?")
    ids = np.full(dims, -1, "i4")
    if normals is not None:
        require(
            normals.dtype == np.float32 and normals.shape == p.shape,
            "Expected float32 normals",
        )
        normals = np.require(normals, requirements=["C", "A"])
        for r in range(0, len(mask), 16):
            block = normals[r : r + 16][mask[r : r + 16]]
            require(
                np.all(np.abs(np.einsum("ij,ij->i", block, block) - 1) < 1e-4),
                "Expected unit normals",
            )
        output = np.zeros((*dims, 3), "i1")
    stats = np.zeros(2, "i8")
    bad = native().sample(
        *mask.shape,
        step,
        p.ctypes.data,
        mask.ctypes.data,
        field.ctypes.data,
        *dims,
        *origin,
        pos.ctypes.data,
        valid.ctypes.data,
        ids.ctypes.data,
        normals.ctypes.data if normals is not None else None,
        output.ctypes.data if normals is not None else None,
        stats.ctypes.data,
    )
    require(bad != -2, "Overlapping outer boundary")
    require(bad != -3, "Nonpositive cell determinant")
    require(bad == 0 and valid.any(), f"Invalid or ambiguous inverse ({bad})")
    result = pos, valid, ids, tuple(map(int, origin))
    if normals is not None:
        if diagnostics is not None:
            diagnostics.update(
                opposite_neighbors=int(stats[0]), nearest_fallbacks=int(stats[1])
            )
        return *result, output
    return result
