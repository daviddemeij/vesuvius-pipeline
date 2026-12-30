"""Export the recovered surface in native and corrected viewer coordinates."""

import ctypes as C
from functools import lru_cache
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import tifffile

from .io import atomic, sha

from . import plan

H, W = plan.layout_shape()
STRIPE = 2048
NATIVE = "surface-native.zip"
folder = Path("export")
BASE = Path("layout")
OUT = BASE / "strain"


def bounds(box):
    u, v, w, h = box
    if not (0 <= u < u + w <= W and 0 <= v < v + h <= H):
        raise ValueError("Selected crop lies outside the map")


DTYPE = np.dtype(
    [
        ("zyx", "<u2", (3,)),
        ("normal", "i1", (3,)),
        ("shift", "i1", (2,)),
        ("status", "u1"),
        ("grade", "u1"),
        ("strict_conflict", "u1"),
    ]
)


def lattice(folder, box):
    """Read the selected source vertices plus one halo cell on all sides."""
    bounds(box)
    u, v, w, h = box
    x0, y0 = u - 1, H - v - h - 1
    grid = np.zeros((h + 2, w + 2), dtype=DTYPE)
    grid["zyx"] = 65535
    with zipfile.ZipFile(Path(folder) / NATIVE) as archive:
        for j in range(max(0, x0) // STRIPE, (min(W, u + w + 1) - 1) // STRIPE + 1):
            x = j * STRIPE
            with np.load(
                io.BytesIO(archive.read(f"surface/map-{x:06}.npz")), allow_pickle=False
            ) as data:
                left, right = max(x0, x), min(u + w + 1, x + STRIPE, W)
                t, b = max(0, y0), min(H, y0 + h + 2)
                for k in DTYPE.names:
                    grid[k][t - y0 : b - y0, left - x0 : right - x0] = data[k][
                        t:b, left - x : right - x
                    ]
    return grid


@lru_cache(maxsize=1)
def _center_kernel():
    """Load once per process. Standalone exports can also run without a compiler."""
    src = Path(__file__).with_name("geometry") / "project.cpp"
    try:
        with tempfile.TemporaryDirectory() as work:
            lib = Path(work) / "project.so"
            compiler = [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
            ]
            omp = (
                ["-fopenmp"]
                if sys.platform != "darwin"
                else [
                    "-Xpreprocessor",
                    "-fopenmp",
                    "-I/opt/homebrew/opt/libomp/include",
                    "-L/opt/homebrew/opt/libomp/lib",
                    "-Wl,-rpath,/opt/homebrew/opt/libomp/lib",
                    "-lomp",
                ]
            )
            target = [str(src), "-o", str(lib)]
            if subprocess.run(
                [*compiler, *omp, *target], capture_output=True
            ).returncode:
                subprocess.run([*compiler, *target], check=True, capture_output=True)
            fn = C.CDLL(str(lib)).project_centers
    except (OSError, subprocess.CalledProcessError):
        return None
    ptr = C.c_void_p
    fn.argtypes = [ptr, C.c_int64, C.c_int64, C.c_int, ptr, ptr, ptr, ptr]
    fn.restype = C.c_int
    return fn


def project(grid, x, y):
    """Sample the warped lattice, with a one-cell halo and integer centers.

    Returns scan ZYX and unit normals, with NaN where support is inadequate.
    Integer center arrays use native code when available. Floating coordinates
    and other layouts retain the NumPy reference implementation.
    """
    if (
        isinstance(x, np.ndarray)
        and isinstance(y, np.ndarray)
        and x.shape == y.shape
        and x.dtype.kind in "iu"
        and y.dtype.kind in "iu"
        and 0 < x.size < 2**31
        and grid.ndim == 2
        and grid.dtype == DTYPE
        and DTYPE.itemsize == 14
        and grid.flags.c_contiguous
        and grid.ctypes.data % 2 == 0
        and np.little_endian
    ):
        fn = _center_kernel()
        if fn is not None:
            ix = np.require(x, dtype="i8", requirements=["C", "A"])
            iy = np.require(y, dtype="i8", requirements=["C", "A"])
            pos = np.empty(x.shape + (3,), "f4")
            norm = np.empty_like(pos)
            if fn(
                grid.ctypes.data,
                *grid.shape,
                ix.size,
                ix.ctypes.data,
                iy.ctypes.data,
                pos.ctypes.data,
                norm.ctypes.data,
            ):
                return pos, norm
    return _project_numpy(grid, x, y)


def _project_numpy(grid, x, y):
    """Reference interpolator for arbitrary zero-based source lattice indices."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype="f8"), np.asarray(y, dtype="f8"))
    shape = x.shape
    x, y = x.ravel(), y.ravel()
    height, width = grid.shape
    if not ((x >= 0.5) & (y >= 0.5) & (x <= width - 1.5) & (y <= height - 1.5)).all():
        raise ValueError("Need a one-cell halo")
    flat = grid.ravel()
    shifts = flat["shift"]
    a, b = x.copy(), y.copy()
    # Invert the bilinear displacement with Newton steps, bounded to the
    # displacement radius. Fall back to the contractive fixed-point iteration.
    for step in range(256):
        ix, iy = a.astype(np.int64), b.astype(np.int64)
        u, v = (a - ix)[:, None], (b - iy)[:, None]
        i = iy * width + ix
        p = shifts[i].astype("f8") / 128
        q = shifts[i + 1].astype("f8") / 128
        r = shifts[i + width].astype("f8") / 128
        s = shifts[i + width + 1].astype("f8") / 128
        d = (1 - v) * ((1 - u) * p + u * q) + v * ((1 - u) * r + u * s)
        ex, ey = x - d[:, 0] - a, y - d[:, 1] - b
        if max(np.abs(ex).max(initial=0), np.abs(ey).max(initial=0)) < 1e-7:
            break
        if step >= 5:
            a, b = x - d[:, 0], y - d[:, 1]
            continue
        dx, dy = (1 - v) * (q - p) + v * (s - r), (1 - u) * (r - p) + u * (s - q)
        xx, xy, yx, yy = 1 + dx[:, 0], dy[:, 0], dx[:, 1], 1 + dy[:, 1]
        det = xx * yy - xy * yx
        nx, ny = a + (yy * ex - xy * ey) / det, b + (xx * ey - yx * ex) / det
        safe = np.maximum(abs(nx - x), abs(ny - y)) <= 0.34
        a, b = np.where(safe, nx, x - d[:, 0]), np.where(safe, ny, y - d[:, 1])
    else:
        raise ValueError("Displacement inverse did not converge")

    center = (b + 0.5).astype(np.int64) * width + (a + 0.5).astype(np.int64)
    ref = flat[center]
    pos = np.zeros((len(a), 3))
    normal = np.zeros_like(pos)
    total = np.zeros(len(a))
    for k, weight in (
        (i, (1 - u) * (1 - v)),
        (i + 1, u * (1 - v)),
        (i + width, (1 - u) * v),
        (i + width + 1, u * v),
    ):
        neighbor = flat[k]
        delta = (neighbor["zyx"].astype("f8") - ref["zyx"]) * 0.25
        dist2 = (delta * delta).sum(1)
        dot = (neighbor["normal"].astype("i4") * ref["normal"]).sum(1)
        axis = (abs(k - center) == 1) | (abs(k - center) == width)
        ok = (
            (neighbor["status"] != 0) & (dot >= 0) & (dist2 <= np.where(axis, 324, 648))
        )
        w = weight * ok[:, None]
        pos += w * (neighbor["zyx"] * 0.25 + 0.5)
        normal += w * (neighbor["normal"] / 127.0)
        total += w[:, 0]
    length = np.linalg.norm(normal, axis=1)
    valid = (ref["status"] != 0) & (total >= 0.499) & (length >= 0.65 * total)
    pos[~valid] = normal[~valid] = np.nan
    pos /= np.maximum(total[:, None], 1e-12)
    normal /= np.maximum(length[:, None], 1e-12)
    return tuple(m.reshape(shape + (3,)).astype("f4") for m in (pos, normal))


def surface(folder, box):
    """Sample the corrected surface at each requested overview pixel center."""
    grid = lattice(folder, box)
    source = grid[1:-1, 1:-1][::-1]
    result = {k: source[k].copy() for k in ("status", "grade", "strict_conflict")}
    h, w = source.shape
    pos = np.full((h, w, 3), np.nan, "f4")
    norm = np.full_like(pos, np.nan)
    for row in range(0, h, 32):
        rows = slice(row, row + 32)
        y, x = np.nonzero(result["status"][rows])
        if len(y):
            y += row
            pos[y, x], norm[y, x] = project(grid, x + 1, h - y)
    if not np.array_equal(np.isfinite(pos).all(axis=2), result["status"] > 0):
        raise ValueError("Unexpected geometry support")
    return dict(zyx=pos, normal=norm, **result)


def native(x):
    k = f"map-{x:06}.npz"
    paths = [BASE / k, BASE / "attachments" / k, OUT / k]
    with np.load(paths[0]) as a, np.load(paths[1]) as b, np.load(paths[2]) as d:
        grade = a["g"]
        measured = grade >= 2
        core = measured & (a["two"] == 0)
        tentative = np.isin(b["proposal"], [1, 2])
        assert not (tentative & (~measured | core)).any()
        status = core.astype("u1") + tentative.astype("u1") * 2
        valid = status > 0
        zyx, normal, shift, strict = a["zyx"], a["normal"], d["uv"], a["strict_two"]
        assert valid.shape == (H, min(2048, W - x))
        assert not np.any(zyx[valid] == 65535)
        assert np.all(zyx[valid].astype(float) / 4 + 0.5 < plan.current().volume)
        assert not np.any(shift[~valid])
        assert grade.dtype == "u1"
        assert (
            normal.dtype == shift.dtype == "i1"
            and zyx.dtype == "<u2"
            and strict.dtype == "u1"
        )
        assert not np.any((normal[valid] == 0).all(axis=1))
        zyx[~valid] = 65535
        normal[~valid] = 0
        grade[~valid] = 0
        strict[~valid] = 0
        arrays = dict(
            zyx=zyx,
            normal=normal,
            shift=shift,
            status=status,
            grade=grade,
            strict_conflict=strict,
        )
        assert all(not a.dtype.hasobject for a in arrays.values())
        stream = io.BytesIO()
        np.savez_compressed(stream, **arrays)
        return (
            "surface/" + k,
            stream.getvalue(),
            dict(
                u=x,
                cols=valid.shape[1],
                regular=int(core.sum()),
                tentative=int(tentative.sum()),
            ),
        )


def mesh(x):
    cols = min(4097, W - x)
    name = f"{plan.scroll()}-u{x:06}.tifxyz"
    out = folder / name
    out.mkdir(exist_ok=True)
    arr = surface(folder, (x, 0, cols, H))
    for i in [0, cols - 1]:
        canonical = surface(folder, (x + i, 0, 1, H))
        np.testing.assert_allclose(
            arr["zyx"][:, i], canonical["zyx"][:, 0], rtol=0, atol=0.002, equal_nan=True
        )
        arr["zyx"][:, i] = canonical["zyx"][:, 0]
    good = arr["status"] != 0
    xyz = np.where(good[..., None], arr["zyx"][..., ::-1], np.float32(-1))
    assert (xyz[good] >= 0).all() and xyz.dtype == "f4"
    if good.any():
        lo = xyz[good].min(0).tolist()
        hi = xyz[good].max(0).tolist()
    else:
        # A strip can consist entirely of the resampling border. Its axes
        # and bounding box use the same TifXYZ missing-coordinate sentinel.
        lo = hi = [-1.0] * 3
    count = bad = 0
    flags = arr["status"].copy() | (arr["strict_conflict"] << 2)
    for dim in (0, 1):
        a, b = (
            (np.s_[:-1, :], np.s_[1:, :]) if dim == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        )
        m = good[a] & good[b]
        far = m & (((xyz[a] - xyz[b]) ** 2).sum(2) > 324)
        flags[a][far] |= 8
        flags[b][far] |= 8
        if dim == 0 and x:
            m = m[:, 1:]
            far = far[:, 1:]
        count += int(m.sum())
        bad += int(far.sum())
    record = dict(
        name=name,
        uuid=name,
        type="seg",
        format="tifxyz",
        scale=[0.125, 0.125],
        bbox=[lo, hi],
        scan="20251217075048" if plan.current() == plan.A else "20250804142305",
        level=plan.current().level,
        scroll=plan.scroll(),
        voxel_size_um=plan.current().pitch,
        origin_uv=[x, 0],
        grid_shape=[H, cols],
        pitch_voxels=8,
        usage="Experimental surface. Inspect possible layer jumps.",
    )
    (out / "meta.json").write_text(json.dumps(record, indent=2) + "\n")
    for axis, values in zip("xyz", xyz.transpose(2, 0, 1)):
        tifffile.imwrite(
            out / f"{axis}.tif",
            values,
            metadata=None,
            software=False,
            photometric="minisblack",
            compression="deflate",
            compressionargs=dict(level=3),
        )
    tifffile.imwrite(
        folder / (name + ".flags.tif"),
        flags,
        metadata=None,
        software=False,
        photometric="minisblack",
        compression="deflate",
    )
    assert np.array_equal(tifffile.imread(folder / (name + ".flags.tif")), flags)

    files = [f"{name}/{part}" for part in ("x.tif", "y.tif", "z.tif", "meta.json")]
    files.append(name + ".flags.tif")
    return dict(
        u=x,
        cols=cols,
        adjacent=count,
        long_edges=bad,
        files={path: sha(folder / path) for path in files},
    )


def export():
    spec = json.loads((BASE / "layout.json").read_bytes())
    if spec["shape"] != [H, W]:
        raise ValueError("Unexpected map shape")
    folder.mkdir(exist_ok=True)
    records = []
    tmp = folder / "native.tmp"
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as a:
        for x in range(0, W, STRIPE):
            name, data, info = native(x)
            records.append(info)
            a.writestr(name, data)
    tmp.replace(folder / NATIVE)
    with tifffile.TiffWriter(folder / "ct.tif", bigtiff=True) as t:
        ct = np.zeros((H, W), np.uint8)
        for x in range(0, W, STRIPE):
            with np.load(BASE / f"ct-{x:06d}.npz") as raw:
                tile = raw["ct"]
                ct[:, x : x + tile.shape[1]] = tile[::-1]
        t.write(ct, compression="deflate", photometric="minisblack", metadata=None)
        del ct
    strips = []
    for x in range(0, W - 1, 4096):
        strips.append(mesh(x))
        print("Exported", x, flush=True)
    atomic(
        folder / "complete.json",
        dict(
            shape=[H, W],
            geometry=records,
            strips=strips,
            native=sha(folder / NATIVE),
            ct=sha(folder / "ct.tif"),
            surface=sha(BASE / "strain/receipt.json"),
        ),
    )
