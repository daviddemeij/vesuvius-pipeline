"""One map in increasing winding order, with distances fitted along the sheet."""

import ctypes as C
import hashlib
import math
import os
import tempfile
from functools import lru_cache
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..io import atomic, require, sha
from .build import DEST, PLAN, POINT, load_curve, ptr
from .solve import SOL, frames

src = Path(__file__).with_suffix(".cpp")


def eigen_directory():
    roots = (
        [Path(os.environ["EIGEN3_INCLUDE_DIR"])]
        if "EIGEN3_INCLUDE_DIR" in os.environ
        else [
            Path(x) / "include/eigen3" for x in ("/usr", "/usr/local", "/opt/homebrew")
        ]
    )
    for root in roots:
        if (root / "Eigen/SparseCholesky").is_file():
            return root
    raise RuntimeError(
        "The direct layout requires Eigen headers. Set EIGEN3_INCLUDE_DIR to the directory containing Eigen/SparseCholesky."
    )


@lru_cache(maxsize=2)
def native(direct=False):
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
    flags = [
        os.environ.get("CXX", "c++"),
        "-O3",
        "-march=native",
        "-fPIC",
        "-shared",
        "-std=c++17",
        *omp,
    ]
    key = hashlib.sha256(src.read_bytes())
    key.update(src.with_name("trace.h").read_bytes())
    if direct:
        root = eigen_directory()
        flags += [
            "-DVESUVIUS_LDLT",
            "-DNDEBUG",
            "-DEIGEN_MPL2_ONLY",
            "-isystem",
            str(root),
        ]
        key.update(src.with_name("layout_ldlt.h").read_bytes())
        key.update((root / "Eigen/src/Core/util/Macros.h").read_bytes())
    key.update(repr(flags).encode())
    folder = src.parent / ".build"
    folder.mkdir(exist_ok=True)
    target = folder / f"layout-{key.hexdigest()[:20]}.so"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / "layout.so"
            subprocess.run([*flags, str(src), "-o", str(path)], check=True)
            path.replace(target)
    return C.CDLL(str(target))


lib = native()
PIX = np.dtype(
    [
        ("pos", "<f4", (3,)),
        ("weight", "<f4"),
        ("normal", "i1", (3,)),
        ("grade", "u1"),
        ("conf", "u1"),
        ("band", "u1"),
        ("conflict", "u1"),
        ("pad", "u1"),
    ]
)
assert PIX.itemsize == 24


def point_files(root):
    if (root / "packed.json").exists():
        from ..compact import planes

        for data, _ in planes(root):
            start, n, m, length = np.frombuffer(data, "<i8", 4)
            if length:
                p = np.frombuffer(data, POINT, length, 32 + 16 * (n + m))
                if p["id"].min() < start or p["id"].max() >= start + n:
                    raise ValueError("Invalid packed point id")
                yield p
        return
    for path in sorted(root.glob("b?????.bin")):
        with path.open("rb") as f:
            start, n, m, length = np.fromfile(f, "i8", 4)
            f.seek(16 * (n + m), 1)
            p = np.fromfile(f, POINT, length)
        if length:
            assert (
                len(p) == length
                and p["id"].min() >= start
                and p["id"].max() < start + n
            )
            yield p


def layout_prior(turn, theta, radius, weights, good, bins=192, normal=None):
    # Estimate a typical circumference along each part of the unwrapped
    # angle, pooling different heights. This is a soft tether only.
    lo, hi = int(turn[good].min()), int(turn[good].max())
    length = bins * (hi - lo + 1)
    idx = np.clip(((turn[good] - lo) + theta[good]) * bins, 0, length - 1)
    i = idx.astype("i4")
    r = radius[good].astype("f8")
    w = np.minimum(weights[good], 12).astype("f8")

    def avg(w):
        counts = np.bincount(i, w, minlength=length)
        sums = np.bincount(i, w * r, minlength=length)
        counts = gaussian_filter1d(counts, 3)
        ok = counts > 0.02
        return np.interp(
            np.arange(length),
            np.flatnonzero(ok),
            gaussian_filter1d(sums, 3)[ok] / counts[ok],
        )

    radial = avg(w)
    radial = avg(w / np.maximum(1, abs((r - radial[i]) / (10 + 0.12 * radial[i]))))
    # Fill short, torn ends without adding fictitious material to the solve.
    smooth = gaussian_filter1d(radial, 3)
    unit = np.maximum(smooth, 8) * 2 * np.pi / bins
    slope = np.minimum(abs(np.gradient(smooth)), 1.6 * unit)
    distance = np.hypot(slope, unit)
    if normal is not None:
        # Projected arc length undercounts corrugations. Estimate the local
        # ratio of circular advance to intrinsic length from oriented tangent
        # samples in a sector, across heights. Limit leverage in crushed or
        # poorly supported sectors.
        ny, nx = normal[good, 1:3].T
        h = np.hypot(ny, nx)
        ph = -2 * np.pi * theta[good]
        cos = (ny * np.sin(ph) + nx * np.cos(ph)) / np.maximum(0.05, h)
        density = w * h
        cnt = gaussian_filter1d(np.bincount(i, density, minlength=length), 5)
        proj = gaussian_filter1d(np.bincount(i, density * cos, minlength=length), 5)
        ratio = (cnt + 60) / (np.maximum(0, proj) + 60)
        distance = np.maximum(distance, unit * np.clip(ratio, 1.0, 1.62))
    u = np.r_[0, np.cumsum(distance)]
    return lo, hi, u, smooth


def axial_distance(z, n, w, good, bin_size=24):
    # A unit tangent in the most axial direction advances sqrt(1-nz^2)
    # cells in z. Estimate this projection over the scroll at each height.
    # Restrict the leverage of near-horizontal shelves and disconnected tips.
    rows = np.floor(z[good] / bin_size).astype("i4").clip(min=0)
    h = np.sqrt(np.clip(1.0 - n[good] ** 2, 0.0, 1.0))
    weight = np.clip(w[good], 0, 12) * np.clip(h / 0.5, 0, 1)
    total = gaussian_filter1d(np.bincount(rows, weight), 2.0)
    projected = gaussian_filter1d(np.bincount(rows, weight * h), 2.0)
    scale = np.clip((total + 80.0) / (projected + 80.0), 1.0, 1.25)
    centers = (np.arange(len(scale)) + 0.5) * bin_size
    arc = bin_size * (np.cumsum(scale) - 0.5 * scale)
    return z + np.interp(z, centers, arc - centers)


def run(
    root=DEST,
    sol=SOL,
    dest=Path("layout"),
    pitch=4.0,
    kernel=1.16,
    screen=0.0009,
    intrinsic=False,
    iterations=128,
    cycles=0,
    stiffness=0.035,
    axial=False,
    conflict_cells=4.5,
    direct=False,
    basis_only=False,
    stretch=None,
    trace=False,
):
    if conflict_cells not in (4.5, 8.0):
        raise ValueError("Unvalidated conflict distance")
    t0 = time.monotonic()
    dest.mkdir(exist_ok=True, parents=True)

    def get(x):
        return np.load(sol / (x + ".npy"), mmap_mode="r")

    nodes, edges, turn, grade, theta = [
        get(n) for n in ("nodes", "edges", "turn", "grade", "theta")
    ]
    frame = np.zeros((len(turn), 12), "f4")
    for points in point_files(root):
        lib.moments(ptr(frame), len(points), ptr(points))
    lib.normalize(ptr(frame), len(nodes))
    good = (grade > 0) & (frame[:, 6] > 0)
    curve = load_curve(PLAN / "curve.json")
    a, r = frames(frame[:, :3], curve)
    a += np.rint(theta - a)
    low, high, prior, radial = layout_prior(
        turn, a, r, frame[:, 6], good, normal=frame[:, 3:6] if intrinsic else None
    )
    frame[:, 7] = np.interp(((turn - low) + a) * 192, np.arange(len(prior)), prior)
    frame[:, 8] = (
        axial_distance(frame[:, 0], frame[:, 3], frame[:, 6], good)
        if axial
        else frame[:, 0]
    )
    stats = np.zeros(5, "f4")
    print(
        "layout prior",
        low,
        high,
        good.sum(),
        round(prior[-1], 1),
        round(time.monotonic() - t0, 2),
        flush=True,
    )
    assert np.isfinite(frame).all() and len(edges) < 2**31
    count = native(direct).unfold(
        ptr(frame),
        len(frame),
        ptr(edges),
        len(edges),
        ptr(turn),
        ptr(theta),
        ptr(grade),
        C.c_float(screen),
        iterations,
        ptr(stats),
        cycles,
        C.c_float(stiffness),
    )
    if count < 0 or not np.isfinite(frame).all():
        raise RuntimeError("Surface layout solve failed")
    bottom, left = frame[good, 9:11].min(0)[::-1]
    top, right = frame[good, 9:11].max(0)[::-1]
    v0, u0 = (math.floor(v / pitch) * pitch - 32 for v in (bottom, left))
    rows = math.ceil((top + 32 - v0) / pitch)
    cols = math.ceil((right + 32 - u0) / pitch)
    if stretch is not None:
        u, v = stretch
        if not (0.95 < u < 1.05 and 0.95 < v < 1.05):
            raise ValueError("Invalid metric scale")
        # Adjust patch centers in sheet space only. The physical CT positions,
        # tangent bases, nominal sample spacing and voxel pitch are unchanged.
        frame[:, 9] = u0 + (frame[:, 9] - u0) * u
        frame[:, 10] = v0 + (frame[:, 10] - v0) * v
        rows, cols = math.ceil(rows * v) + 3, math.ceil(cols * u) + 3
        prior = prior * u
    np.save(dest / "basis.npy", frame)
    np.savez(dest / "profile.npz", low=low, high=high, prior=prior, radial=radial)
    print(
        "layout solved",
        count,
        stats,
        "shape",
        rows,
        cols,
        round(time.monotonic() - t0, 2),
        flush=True,
    )
    if rows * cols > 770000000 or rows <= 0 or cols <= 0:
        raise ValueError("Check raster dimensions")
    summary = dict(
        shape=[rows, cols],
        pitch_cells=pitch,
        order="rows increasing z, columns from core outward",
        position="ZYX. Scan index = zyx / 4 + 0.5. 65535 is absent.",
        grade="3 no failed adjacent constraints, 2 other observed, 1 interpolated, 0 absent",
        uv0=[u0, v0],
        springs=count,
        error_cells=stats[3:].tolist(),
        screen=screen,
        intrinsic=intrinsic,
        iterations=iterations,
        cycles=cycles,
        stiffness=stiffness,
        low=low,
        high=high,
        chunks=[f"map-{i:06d}.npz" for i in range(0, cols, 2048)],
    )
    if axial:
        summary["axial_distance"] = True
    if direct:
        from ..plan import current

        summary["metric_solver"] = "ldlt"
        summary["iterations"] = None
        summary["volume_zyx"] = list(current().volume)
        summary["voxel_um"] = current().pitch
    if stretch is not None:
        summary["stretch_uv"] = list(stretch)
    if basis_only:
        # The ordered pass splats twice with its own kernels. It only
        # consumes the basis, shape and profile from this first step.
        summary["basis_only"] = True
        atomic(dest / "layout.json", summary)
        return
    img = np.zeros((rows, cols), dtype=PIX)
    drops = 0
    for points in point_files(root):
        drops += lib.splat(
            ptr(frame),
            ptr(grade),
            len(points),
            ptr(points),
            rows,
            cols,
            C.c_float(v0),
            C.c_float(u0),
            ptr(img),
            C.c_float(pitch),
            C.c_float(kernel),
            C.c_float(conflict_cells),
            C.c_float(conflict_cells),
        )
    traced = None
    if trace:
        from .contact import branches, TRACE846
        from ..plan import B, relaxed_846

        require(
            direct
            and tuple(summary["volume_zyx"]) == B.volume
            and (stretch is None or relaxed_846(summary))
            and (pitch, kernel, conflict_cells) == (4.0, 1.16, 8.0)
            and drops == 0,
            "Expected the PHerc0846B direct fit",
        )
        observed = (img["grade"] >= 2) & (img["conflict"] == 0)
        selected, samples = branches(
            img,
            observed,
            np.zeros_like(observed),
            root,
            frame,
            grade,
            (u0, v0),
            kernel,
            B.volume,
        )
        traced = np.zeros_like(observed)
        traced.flat[selected] = True
        samples["grade"] = 2
        samples["pad"] = 1
        img.reshape(-1)[selected] = samples
        summary.update(
            trace_fit=TRACE846,
            traced=len(selected),
            trace_source=sha(src.with_name("trace.h")),
            trace_raster=sha(src),
        )
        del observed, selected, samples
        if stretch is not None:
            from .contact import balance
            from ..plan import BALANCE846

            # Use the same quarter-voxel quantization as the saved measurements.
            # Conflicts and missing sites never exert a force or move.
            seen = np.where(img["conflict"] == 0, img["grade"], 0).astype("u1")
            positions = np.empty((*img.shape, 3), "u2")
            for j in range(0, rows, 48):
                sl = slice(j, j + 48)
                positions[sl] = np.clip(np.rint(img["pos"][sl] * 8), 0, 65534)
            adjusted, moved = balance(
                positions, img["normal"], seen, positions, B.volume
            )
            del positions
            for j in range(0, rows, 48):
                sl = slice(j, j + 48)
                ok = seen[sl] >= 2
                img["pos"][sl][ok] = adjusted[sl][ok].astype("f4") * 0.125
            del adjusted, seen
            summary.update(
                spacing_fit=BALANCE846,
                spacing_moved=moved,
                spacing_source=sha(src.with_name("contact.cpp")),
            )
    fill = lib.bridge(ptr(img), rows, cols, 10, C.c_float(pitch))
    print("raster", fill, drops, round(time.monotonic() - t0, 2), flush=True)
    counts = np.zeros(4, dtype="i8")
    overlap = 0
    # Streaming storage by columns limits peak scratch and supports later
    # resampling on the original scan, even without the CPU scratch volume.
    for col in range(0, cols, 2048):
        chunk = img[:, col : col + 2048]
        mask = chunk["grade"] > 0
        counts += np.bincount(chunk["grade"].reshape(-1), minlength=4)
        overlap += int(chunk["conflict"].sum())
        coords = np.clip(np.rint(chunk["pos"] * 8), 0, 65534).astype("<u2")
        coords[~mask] = 65535
        name = f"map-{col:06d}.npz"
        extra = dict(strict_two=chunk["pad"]) if conflict_cells > 4.5 else {}
        if traced is not None:
            selected = traced[:, col : col + 2048]
            extra.update(
                traced=selected,
                resolved=selected,
                prior_two=chunk["conflict"] | selected,
            )
        np.savez_compressed(
            dest / name,
            zyx=coords,
            normal=chunk["normal"],
            g=chunk["grade"],
            two=chunk["conflict"],
            conf=chunk["conf"],
            band=chunk["band"],
            **extra,
        )
    summary.update(grades=counts.tolist(), overlap=overlap, dropped=drops)
    if conflict_cells > 4.5:
        assert not np.any(img["conflict"] > img["pad"])
        summary.update(
            conflict_cells=conflict_cells,
            strict_cells=4.5,
            strict_overlap=int(img["pad"].sum()),
        )
    print(
        "finished",
        summary["grades"],
        overlap,
        round(time.monotonic() - t0, 2),
        flush=True,
    )
    atomic(dest / "layout.json", summary)
    return summary


if __name__ == "__main__":
    run()
