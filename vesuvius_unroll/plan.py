"""Interleaved four-pass WSM plan for pinned scans. All positions use scan ZYX."""

import gzip
import hashlib
import json
import os
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .io import sha

VOLUME = (13926, 7859, 7859)
SIDE, TRIM, CHUNK = 192, 14, 128
CURVE_SHA = "ee70bf0dc96f87fb2cf31b280ccd8aa6d26272aeda027eba499f4ce8c2859aae"
CT_SHA = "b0999e68a9fdc8c6847968d7f1191693c06838f47b36d6cee30edb5dab4543c1"


STRIDE = 154
OVERLAP = SIDE - STRIDE
OFFSETS = ((0, 0, 0), (18, 56, 96), (38, 114, 38), (56, 18, 134))
SIZE = (74539, 74975, 75410, 74212)
VERSION = "0846b-four-grid-v1"


@dataclass(frozen=True)
class Scan:
    version: str
    volume: tuple
    sizes: tuple
    inventory: str
    curve: str
    pitch: float
    level: int


B = Scan(VERSION, VOLUME, SIZE, CT_SHA, CURVE_SHA, 9.362, 0)
A = Scan(
    "1667-four-grid-v1",
    (9269, 3808, 3808),
    (13267, 13217, 13408, 13322),
    "0cda3cc433e84fd1ac11ef93fcd6b8eaae2f4488671346d87f9443da1d74dedc",
    "8bdc05fb74b3950964a96324e55bd45e7feaa79d851a85d7b91e379eacade9d1",
    9.596,
    2,
)
SCANS = {B.version: B, A.version: A}
SCROLLS = {"PHerc0846B": B, "PHerc1667": A}


def scroll():
    return os.environ.get("VESUVIUS_SCROLL", "PHerc0846B")


def current():
    return SCROLLS[scroll()]


def lattice():
    """Reject stale grid settings before scheduling a full four-pass run."""
    if os.environ.get("VESUVIUS_GRID", "four") != "four":
        raise ValueError("This pipeline requires the four-grid WSM plan")
    return current()


def run_id():
    return "four-grid-" + ("1667" if lattice() == A else "846b")


# Nonempty full CT windows in schedule order. These pins come from masked
# scan chunks, independently of WSM, and include windows active only at the rim.
ACTIVE = {
    A: (45123, "b6b5d7e8257fe3df913d9a7cc6366c3817bf89a827fb9f95c6e3bae5887912b6"),
    B: (262343, None),
}


def verify_active(ids):
    count, digest = ACTIVE[lattice()]
    if len(ids) != count:
        raise ValueError("Different nonempty CT count")
    if (
        digest
        and hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        != digest
    ):
        raise ValueError("Nonempty CT set changed")


CALIBRATION_846 = (1.024, 1.013)
TRACE846 = "boundary-trace-846b-v1"
BALANCE846 = "robust-spacing-846b-v2"


def relaxed_846(spec):
    return (
        spec.get("stretch_uv") == list(CALIBRATION_846)
        and spec.get("screen") == 0.000002
        and spec.get("cycles") == 10
        and spec.get("stiffness") == 0.00035
        and spec.get("axial_distance") is True
    )


def layout_shape():
    path = Path("layout/layout.json")
    if path.exists():
        spec = json.loads(path.read_bytes())
        if "regrid" in spec:
            h, w = spec["shape"]
            info = spec["regrid"]
            if not (
                info.get("format") == "surface-regrid-v1"
                and info.get("lattice") == lattice().version
                and spec.get("volume_zyx") == list(current().volume)
                and spec.get("voxel_um") == current().pitch
                and spec.get("pitch_cells") == 4.0
                and type(h) is int
                and type(w) is int
                and 0 < h < 4096
                and 0 < w < 160000
                and h * w <= 280_000_000
                and (current() != A or (h < 3000 and w < 50000))
                and len(info.get("parent", "")) == 64
                and len(info.get("field", "")) == 64
            ):
                raise ValueError("Invalid resampled layout")
            return h, w
    if current() == B:
        # Keep the fixed release grid and all verification digests intact.
        # Only a newly solved, explicitly marked fit may use a different grid.
        if path.exists():
            if spec.get("metric_solver") == "ldlt":
                h, w = spec["shape"]
                if (
                    spec.get("volume_zyx") != list(B.volume)
                    or spec.get("pitch_cells") != 4.0
                    or (
                        spec.get("stretch_uv") is not None
                        and (
                            not relaxed_846(spec)
                            or spec.get("trace_fit") != TRACE846
                            or spec.get("spacing_fit") != BALANCE846
                            or h * w > 224_000_000
                        )
                    )
                    or not (0 < h < 4096 and 0 < w < 160000)
                ):
                    raise ValueError("Unexpected PHerc0846B direct fit")
                return h, w
        return (1804, 101329)
    if not path.exists():
        raise FileNotFoundError(path)
    if not spec.get("contact") or spec.get("pitch_cells") != 4.0:
        raise ValueError("PHerc1667 requires the ordered layout")
    h, w = spec["shape"]
    if not (0 < h < 3000 and 0 < w < 50000):
        raise ValueError("Unexpected PHerc1667 layout size")
    return (h, w)


def axis(n, shift):
    # Include the true faces, with even starts so half-scale phases coincide.
    return np.unique(
        np.r_[0, np.arange(shift, n - SIDE + 1, STRIDE), (n - SIDE + 1) // 2 * 2]
    ).astype("<i4")


def proof(scan=B):
    """Each point must be in at least one grid's trimmed core, including faces."""
    hist = []
    for dim, n in enumerate(scan.volume):
        bits = np.zeros(n, dtype="u1")
        for grid, offset in enumerate(OFFSETS):
            for x in axis(n, offset[dim]):
                lo = 0 if x == 0 else x + 2 * TRIM
                hi = n if x + SIDE >= n else x + SIDE - 2 * TRIM
                bits[lo:hi] |= 1 << grid
        hist.append(np.bincount(bits, minlength=16))
    counts = [0] * 5
    for z, y, x in product(range(16), repeat=3):
        counts[bin(z & y & x).count("1")] += int(hist[0][z] * hist[1][y] * hist[2][x])
    if counts[0] or sum(counts) != np.prod(scan.volume):
        raise ValueError("Four-grid core coverage failed")
    return counts


def schedule(keys, scan=B):
    present = np.zeros((np.array(scan.volume) + CHUNK - 1) // CHUNK, dtype=bool)
    present[tuple(keys.T)] = True
    grids = []
    for grid, offset in enumerate(OFFSETS):
        axes = [axis(n, d) for n, d in zip(scan.volume, offset)]
        # A window that sees no stored chunks cannot contribute any data.
        intersects = present
        for dim, starts in enumerate(axes):
            hits = []
            for start in starts:
                indices = range(
                    start // CHUNK,
                    min((start + SIDE - 1) // CHUNK + 1, intersects.shape[dim]),
                )
                hits.append(np.take(intersects, list(indices), axis=dim).any(axis=dim))
            intersects = np.stack(hits, axis=dim)
        pos = np.stack([s[t] for s, t in zip(axes, np.where(intersects))], axis=1)
        if len(pos) != scan.sizes[grid]:
            raise ValueError("Unexpected coverage for grid %d" % grid)
        grids.append(np.column_stack([np.full(len(pos), grid), pos]))
    raw = np.vstack(grids)
    xyz = raw[:, 1:]
    # A globally unique grid_zyx addresses each origin. It is not a neighbor rule.
    ijk = np.column_stack([np.unique(c, return_inverse=True)[1] for c in xyz.T])
    if len(np.unique(xyz, axis=0)) != len(raw):
        raise ValueError("Duplicate origin")
    order = np.lexsort(np.column_stack([xyz // (2 * CHUNK), xyz, raw[:, 0]]).T[::-1])
    valid = np.minimum(scan.volume - xyz, SIDE)
    return np.column_stack([ijk, xyz, valid, raw[:, 0]])[order].astype("<i4")


def input_keys(folder, scan=None):
    scan = scan or current()
    if (
        sha(folder / "ct.json") != scan.inventory
        or sha(folder / "curve.json") != scan.curve
    ):
        raise ValueError("Source identity mismatch")
    return np.array(
        [
            list(map(int, k.split("/")))
            for k in json.loads((folder / "ct.json").read_bytes())
        ]
    )


def load_rows(folder, scan=None):
    scan = scan or lattice()
    info = json.loads((folder / "plan.json").read_bytes())
    rows = np.load(folder / "tiles.npy", allow_pickle=False)
    if (
        info["kind"] != scan.version
        or tuple(info["volume"]) != scan.volume
        or tuple(info["tiles_per_grid"]) != scan.sizes
        or info["ct_sha256"] != scan.inventory
        or info["curve_sha256"] != scan.curve
        or info["tiles"] != sum(scan.sizes)
        or info["offsets_zyx"] != list(map(list, OFFSETS))
        or info["stride"] != STRIDE
        or info["overlap"] != OVERLAP
        or info["trim"] != TRIM
        or info["side"] != SIDE
        or info["chunk"] != CHUNK
        or info["tiles_sha256"] != sha(folder / "tiles.npy")
        or info["retained_grid_multiplicity"] != proof(scan)
        or rows.dtype != np.dtype("<i4")
        or not np.array_equal(rows, schedule(input_keys(folder, scan), scan))
    ):
        raise ValueError("Four-grid plan changed")
    return rows


def prepare(dest=Path("plan")):
    scan = lattice()
    prefix = "1667-" if scan == A else ""
    bundled = Path(__file__).parent / "scans"
    dest.mkdir(exist_ok=True, parents=True)
    for name in ("ct.json", "curve.json", "plan.json"):
        raw = (
            gzip.decompress((bundled / (prefix + "ct.json.gz")).read_bytes())
            if name == "ct.json"
            else (bundled / (prefix + name)).read_bytes()
        )
        target = dest / name
        if target.exists() and target.read_bytes() != raw:
            raise ValueError(f"Different scan input {name}")
        if not target.exists():
            target.write_bytes(raw)
    target = dest / "tiles.npy"
    if not target.exists():
        rows = schedule(input_keys(dest), scan)
        with target.with_suffix(".tmp").open("wb") as f:
            np.save(f, rows, allow_pickle=False)
        target.with_suffix(".tmp").replace(target)
    return load_rows(dest)
