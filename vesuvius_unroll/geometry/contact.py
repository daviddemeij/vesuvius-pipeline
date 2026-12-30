"""Ordered fit for PHerc1667 and consistency checks for both scan layouts."""

import ctypes as C
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .. import plan
from ..io import atomic, require, sha
from . import layout
from .build import ptr


def raster(folder, kernel):
    spec = json.loads((folder / "layout.json").read_text())
    frame = np.load(folder / "basis.npy", mmap_mode="r")
    grade = np.load(Path("turns/grade.npy"), mmap_mode="r")
    rows, cols = spec["shape"]
    img = np.zeros((rows, cols), dtype=layout.PIX)
    u0, v0 = spec["uv0"]
    drops = 0
    for points in layout.point_files(Path("bands")):
        drops += layout.lib.splat(
            layout.ptr(frame),
            layout.ptr(grade),
            len(points),
            layout.ptr(points),
            rows,
            cols,
            C.c_float(v0),
            C.c_float(u0),
            layout.ptr(img),
            C.c_float(4.0),
            C.c_float(kernel),
            C.c_float(8.0),
            C.c_float(8.0),
        )
    assert drops == 0
    return img


def split(img):
    seen = np.where(img["conflict"] == 0, img["grade"], 0)
    p = np.clip(np.rint(img["pos"] * 8), 0, 65534).astype("<u2")
    return p, img["normal"].copy(), seen


def adaptive(folder, primary=1.16, outer=1.55):
    # Keep every original conflict. Where the raster is empty, look for a
    # measured sample on a slightly wider footprint. Never promote a bridge.
    img = raster(folder, primary)
    larger = raster(folder, outer)
    extra = (img["grade"] == 0) & (larger["grade"] >= 2) & (larger["conflict"] == 0)
    img[extra] = larger[extra]
    img["grade"][extra] = 2
    del larger
    return img, extra


def test(p, observed, contested):
    h, w = observed.shape
    if w > 4096:
        # Keep the original search radius across chunk boundaries.
        out = np.zeros_like(contested)
        for i in range(0, w, 2048):
            left = max(0, i - 5)
            r = min(w, i + 2048)
            k = slice(left, min(w, r + 5))
            out[:, i:r] = test(p[:, k], observed[:, k], contested[:, k])[
                :, i - left : r - left
            ]
        return out
    # Require geometric evidence along two distinct axes. Calculate all
    # decisions from the original support. A proposal cannot support another.
    rr, cc = np.nonzero(contested)
    use = (rr >= 5) & (cc >= 5) & (rr < h - 5) & (cc < w - 5)
    rr, cc = rr[use], cc[use]
    pts = p[rr, cc]
    votes = np.zeros(len(rr), "u1")
    bad = np.zeros(len(rr), "?")
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        scale = 8 * np.hypot(dr, dc)
        sides = []
        for sign in (-1, 1):
            steps = np.zeros(len(pts), "i2")
            delta = np.zeros_like(pts)
            for i in range(1, 6):
                a, b = rr + i * dr * sign, cc + i * dc * sign
                ok = observed[a, b] & (steps == 0)
                steps[ok] = i
                delta[ok] = (p[a[ok], b[ok]] - pts[ok]) / i
            length = np.linalg.norm(delta, axis=1)
            match = (steps > 0) & (length > 0.62 * scale) & (length < 1.38 * scale)
            bad |= (steps == 1) & ~match
            sides.append((delta, match))
        (a, m), (b, n) = sides
        votes += m & n & (np.linalg.norm(a + b, axis=1) < scale * 0.40)
    candidate = np.zeros_like(contested)
    candidate[rr, cc] = (votes >= 2) & ~bad
    return candidate


def trace_choices(image, observed, edge, candidates, volume=plan.A.volume):
    """Choose one measured branch per disputed pixel, or leave it unresolved."""
    h, w = image.shape
    cells = np.flatnonzero((image["conflict"] != 0) & ~observed).astype("i4")
    require(
        image.dtype == layout.PIX
        and image.flags.c_contiguous
        and observed.dtype == edge.dtype == np.bool_
        and observed.shape == edge.shape == image.shape
        and observed.flags.c_contiguous
        and edge.flags.c_contiguous
        and w > 2
        and h * w <= 224_000_000
        and len(volume) == 3
        and all(0 < n <= 16384 for n in volume),
        "Invalid trace raster",
    )
    slots = np.full((h, w), -1, "i4")
    slots.flat[cells] = np.arange(len(cells), dtype="i4")
    options = candidates(slots, len(cells))
    require(
        options.shape == (len(cells), 4)
        and options.flags.c_contiguous
        and options.dtype == layout.PIX,
        "Invalid candidate buffer",
    )
    pick = np.full(len(cells), -1, "i1")
    count = layout.lib.trace_sheet(
        h,
        w,
        ptr(image),
        ptr(observed),
        ptr(edge),
        len(cells),
        ptr(options),
        ptr(slots),
        ptr(cells),
        ptr(pick),
        *map(int, volume),
    )
    use = np.flatnonzero(pick >= 0)
    require(count == len(use) and (pick < 4).all(), "Invalid sheet traversal")
    return cells[use], options[use, pick[use]]


def branches(image, observed, edge, root, frame, grade, uv0, kernel, volume):
    u0, v0 = uv0

    def gather(slots, count):
        candidates = np.zeros((count, 4), dtype=layout.PIX)
        if count:
            for points in layout.point_files(root):
                dropped = layout.lib.trace_candidates(
                    ptr(frame),
                    ptr(grade),
                    len(points),
                    ptr(points),
                    *image.shape,
                    C.c_float(v0),
                    C.c_float(u0),
                    ptr(candidates),
                    ptr(slots),
                    C.c_float(kernel),
                )
                require(dropped == 0, "Candidate outside flattened sheet")
        return candidates

    return trace_choices(image, observed, edge, gather, volume)


def trace_sheet(folder, image, p, normal, seen, chosen, edge):
    spec = json.loads((folder / "layout.json").read_bytes())
    frame = np.load(folder / "basis.npy", mmap_mode="r")
    grade = np.load("turns/grade.npy", mmap_mode="r")
    # Previously resolved points can veto a discontinuity. They cannot
    # serve as the trusted starting point for a new path.
    cells, values = branches(
        image,
        (seen >= 2) | chosen,
        edge | chosen,
        Path("bands"),
        frame,
        grade,
        spec["uv0"],
        1.35,
        plan.A.volume,
    )
    ij = np.unravel_index(cells, image.shape)
    for name in ("pos", "normal", "weight", "conf", "band"):
        image[name][ij] = values[name]
    p[ij] = np.rint(values["pos"] * 8).astype("u2")
    normal[ij] = values["normal"]
    chosen[ij] = True
    return cells


def native_contact():
    src = Path(__file__).with_suffix(".cpp")
    so = src.with_name("native_contact.so")
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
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
        subprocess.run(
            [
                "c++",
                "-O3",
                "-march=native",
                "-fPIC",
                "-shared",
                "-std=c++17",
                *omp,
                str(src),
                "-o",
                str(so) + ".tmp",
            ],
            check=True,
        )
        Path(str(so) + ".tmp").replace(so)
    return C.CDLL(str(so.resolve()))


def measure(
    p,
    n,
    seen,
    priority=None,
    return_field=False,
    taper=False,
    volume=(9269, 3808, 3808),
):
    lib = native_contact()
    require(
        p.shape == n.shape == (*seen.shape, 3)
        and p.dtype == np.uint16
        and n.dtype == np.int8,
        "Unexpected coordinates",
    )
    require(p.flags.c_contiguous and n.flags.c_contiguous, "Invalid stride")
    valid = np.ascontiguousarray(seen >= 2)
    out = np.zeros((*seen.shape, 4), "f4")
    flags = np.zeros_like(seen, dtype="u1")
    if priority is not None:
        require(
            priority.shape == seen.shape
            and priority.dtype == np.uint8
            and priority.flags.c_contiguous,
            "Invalid priority",
        )
    require(
        len(volume) == 3 and all(isinstance(s, int) and 0 < s <= 16384 for s in volume),
        "Invalid scan shape",
    )
    rc = lib.contact(
        ptr(p),
        ptr(n),
        ptr(valid),
        *seen.shape,
        *volume,
        ptr(out),
        ptr(priority) if priority is not None else None,
        ptr(flags),
        int(taper),
    )
    require(rc == 0, "Check geometry and scan bounds")
    ids = valid & (out[:, :, 0] <= 6)
    contacts = out[ids]
    d = out[:, :, 0][valid]
    sampled = valid[::4, ::4]
    summary = dict(
        n=len(d),
        within={str(k): int((d <= k).sum()) for k in (3, 4, 5, 6, 7, 8, 10)},
        sampled=int(sampled.sum()),
        sampled6=int((out[::4, ::4, 0][sampled] <= 6).sum()),
        parallel=int((contacts[:, 2] > 0.6).sum()),
        ordered=int((contacts[:, 1] > 0.5).sum()),
        pushable=int((contacts[:, 3] != 0).sum()),
    )
    if return_field:
        return summary, out, flags
    return summary, out[:, :, 3].copy()


def adjust(p, n, seen, force, limit=1.5):
    # Soft normal displacement. The requested separation is one raster pitch.
    # Preserve the footprint and enforce the chosen cap in scan voxels after rounding.
    valid = seen >= 2
    raw = np.clip(0.54 * force, -limit, limit)
    smooth = gaussian_filter(raw, 0.85) / np.maximum(
        0.05, gaussian_filter(valid.astype("f4"), 0.85)
    )
    raw = 0.68 * raw + 0.32 * smooth
    raw[~valid] = 0
    rows, cols = np.nonzero(np.abs(raw) > 0.12)
    delta = n[rows, cols].astype("f4")
    delta *= ((4 * raw[rows, cols]) / np.maximum(1, np.linalg.norm(delta, axis=1)))[
        :, None
    ]
    delta = np.rint(delta).astype("i4")
    for _ in range(3):
        fix = np.flatnonzero((delta**2).sum(1) > (4 * limit) ** 2)
        if not len(fix):
            break
        axis = np.abs(delta[fix]).argmax(1)
        delta[fix, axis] -= np.sign(delta[fix, axis])
    require((delta**2).sum(1).max(initial=0) <= (4 * limit) ** 2, "Displacement limit")
    out = p.copy()
    out[rows, cols] = np.clip(p[rows, cols].astype("i4") + delta, 0, 65534)
    return out, int((delta != 0).any(1).sum())


def outside_scan(xyz, grade, volume):
    """The encoded ZYX center is xyz / 4 + 0.5 in the selected scan level."""
    outside = np.zeros(grade.shape, dtype=bool)
    for k, n in enumerate(volume):
        outside |= xyz[..., k] >= 4 * n - 2
    return (grade > 0) & outside


CALIBRATION_1667 = (1.016, 1.013)
BALANCED = ("ldlt-balanced", "ldlt-traced")
CALIBRATED = ("ldlt-calibrated", *BALANCED)
TRACE = "boundary-trace-1667-v1"
TRACE846 = plan.TRACE846
BALANCE = "robust-spacing-1667-v1"


def balance(p, normal, seen, local, volume):
    """Regularize gaps between neighboring turns before final conflicts and bridges."""
    on_b = tuple(volume) == plan.B.volume
    cap = 3 if on_b else 10
    require(
        p.shape == normal.shape == local.shape == (*seen.shape, 3)
        and p.dtype == local.dtype == np.uint16
        and normal.dtype == np.int8
        and p.ndim == 3
        and len(volume) == 3
        and (not on_b or local is p)
        and all(isinstance(s, int) and 0 < s <= 13926 for s in volume),
        "Invalid spacing inputs",
    )
    valid = np.ascontiguousarray((seen >= 2) & ~outside_scan(p, seen, volume))
    out = local.copy(order="C")
    p = np.ascontiguousarray(p)
    normal = np.ascontiguousarray(normal)
    rc = native_contact().balance_scan(
        ptr(p), ptr(normal), ptr(valid), *seen.shape, *volume, ptr(out), int(on_b)
    )
    require(rc == 0, "Invalid spacing grid")
    moved = 0
    for offset in range(0, len(p), 64):
        sl = slice(offset, offset + 64)
        d = out[sl].astype("i4") - p[sl]
        require(np.max(np.abs(d), initial=0) <= cap, "Spacing adjustment outside cap")
        norm2 = np.einsum("ijk,ijk->ij", d, d)
        require(norm2.max(initial=0) <= cap * cap, "Spacing displacement limit")
        moved += int(np.count_nonzero(norm2))
    return out, moved


def outside_contact(p, grade, edge, volume, direct):
    """Prevent any splat, including a contested one, from overrunning the contact halo."""
    far = np.zeros_like(edge)
    for axis, size in enumerate(volume):
        far |= p[..., axis] >= 4 * (size + 5)
    far &= grade > 0
    if direct:
        far |= edge & outside_scan(p, grade, volume)
    return far


def check_fit(spec, fit):
    desired = "cg" if fit == "release" else "ldlt"
    on_b = tuple(spec.get("volume_zyx", ())) == plan.B.volume
    expected_trace = TRACE846 if on_b else TRACE
    spacing = BALANCE if not on_b and fit in BALANCED else None
    stretch = list(CALIBRATION_1667) if not on_b and fit in CALIBRATED else None
    if fit == "ldlt-relaxed":
        if not on_b or not plan.relaxed_846(spec):
            raise ValueError("Expected the relaxed PHerc0846B fit")
        stretch = list(plan.CALIBRATION_846)
        spacing = plan.BALANCE846
    traced = fit in ("ldlt-traced", "ldlt-relaxed")
    if (
        spec.get("metric_solver", "cg") != desired
        or spec.get("stretch_uv") != stretch
        or spec.get("spacing_fit") != spacing
        or (on_b and fit in ("ldlt-balanced", "ldlt-calibrated"))
        or spec.get("trace_fit") != (expected_trace if traced else None)
    ):
        raise ValueError(
            "Different layout fit already present. Use a fresh work directory."
        )


def ordered(dest=Path("ordered"), *, fit="release"):
    base = Path("relaxed")
    primary, outer = 1.35, 2.0
    limit = 2.5
    volume = (9269, 3808, 3808)
    voxel_um = 9.596
    if tuple(json.loads(Path("plan/plan.json").read_bytes())["volume"]) != volume:
        raise ValueError("This benchmark requires PHerc1667")
    if fit not in ("release", "ldlt-traced"):
        raise ValueError("Unknown PHerc1667 layout fit")
    if not (base / "layout.json").exists():
        layout.run(
            screen=0.000002,
            iterations=800,
            cycles=10,
            stiffness=0.00035,
            axial=True,
            conflict_cells=8.0,
            dest=base,
            direct=fit != "release",
            basis_only=fit != "release",
            stretch=CALIBRATION_1667 if fit in CALIBRATED else None,
        )
    spec = json.loads((base / "layout.json").read_text())
    # Both variants start from the same unmodified calibrated basis.
    check_fit(spec, "ldlt-calibrated" if fit in BALANCED else fit)
    require(spec["axial_distance"] and spec["pitch_cells"] == 4.0, "Unexpected layout")
    img, edge = adaptive(base, primary, outer)
    p, n, seen = split(img)
    # Keep the release halo for its exact replay. The native contact grid
    # rejects coordinates at or beyond the extra five voxels. All paths
    # still clip to the actual volume after displacement and bridging.
    outside = outside_contact(p, img["grade"], edge, volume, fit != "release")
    rejected_endpoints = int(outside.sum())
    img[outside] = np.zeros(1, layout.PIX)[0]
    seen[outside] = 0
    edge[outside] = False
    del outside
    orig = img["conflict"].copy()
    chosen = test(p.astype("f4") * 0.25 + 0.5, seen >= 2, orig > 0)
    traced = None
    if fit == "ldlt-traced":
        ids = trace_sheet(base, img, p, n, seen, chosen, edge)
        traced = np.zeros_like(chosen)
        traced.flat[ids] = True
        spec.update(
            trace_fit=TRACE,
            trace_source=sha(Path(__file__).with_name("trace.h")),
            trace_raster=sha(Path(__file__).with_name("layout.cpp")),
        )
    img["conflict"][chosen] = 0
    img["grade"][chosen] = 2
    seen[chosen] = 2
    priority = img["conf"] // 4
    priority[~edge] += 64
    priority[seen == 3] += 64
    priority[chosen] = 0
    contact, field, _ = measure(p, n, seen, return_field=True, volume=volume)
    reject = edge & (
        (field[:, :, 0] < 8.0) & ((field[:, :, 1] < 4.0) | (field[:, :, 2] < 0.5))
    )
    img[reject] = np.zeros(1, layout.PIX)[0]
    seen[reject] = 0
    edge[reject] = False
    del field
    before, f = measure(p, n, seen, taper=True, volume=volume)
    from scipy.ndimage import uniform_filter

    neighborhood = uniform_filter(
        ((seen >= 2) & ~edge & ~chosen).astype("f4"), size=17, mode="constant"
    )
    priority = np.rint(np.clip(neighborhood, 0, 1) * 190).astype("u1") + priority // 4
    del neighborhood
    q, changed = adjust(p, n, seen, f, limit=limit)
    if fit in BALANCED:
        q, changed = balance(p, n, seen, q, volume)
        spec.update(
            spacing_fit=BALANCE, spacing_source=sha(Path(__file__).with_suffix(".cpp"))
        )
    delta = (q.astype("i4") - p).astype("i1")
    del p, f
    after, field, flags = measure(q, n, seen, priority, True, volume=volume)
    flags &= ((field[:, :, 1] < 2.0) | (field[:, :, 2] < 0.25)).astype("u1")
    del field
    img["pos"][seen >= 2] = q[seen >= 2] / 8.0
    dest.mkdir(exist_ok=True)
    require(not (dest / "layout.json").exists(), "Choose a new destination")
    report = dict(
        primary=primary,
        outer=outer,
        initial=contact,
        before=before,
        after=after,
        moved=changed,
        extended=int(edge.sum()),
        extension_rejected=int(reject.sum()),
        suspect=int(flags.sum()),
        basis=sha(base / "basis.npy"),
    )
    excluded = 0
    if rejected_endpoints:
        report["outside_contact"] = rejected_endpoints
    shutil.copyfile(base / "profile.npz", dest / "profile.npz")
    img["conflict"] |= flags
    img["pad"] |= flags
    layout.lib.bridge(layout.ptr(img), *seen.shape, 10, layout.C.c_float(4.0))
    for j, name in enumerate(spec["chunks"]):
        cols = slice(j * 2048, (j + 1) * 2048)
        c = img[:, cols]
        xyz = np.clip(np.rint(c["pos"] * 8), 0, 65534).astype("<u2")
        # Ordering and interpolation can push a few end vertices past the scan.
        # Remove them once, before fitting the warp, texturing or sampling ink.
        outside = outside_scan(xyz, c["grade"], volume)
        excluded += int(outside.sum())
        c[outside] = np.zeros(1, layout.PIX)[0]
        for field in (edge, flags, delta, chosen):
            field[:, cols][outside] = 0
        if traced is not None:
            traced[:, cols][outside] = False
        xyz[c["grade"] == 0] = 65535
        np.savez_compressed(
            dest / name,
            zyx=xyz,
            normal=c["normal"],
            g=c["grade"],
            two=c["conflict"],
            strict_two=c["pad"],
            conf=c["conf"],
            band=c["band"],
            extension=edge[:, cols],
            suspect=flags[:, cols],
            prior_two=orig[:, cols],
            displacement=delta[:, cols],
            resolved=chosen[:, cols],
            **({"traced": traced[:, cols]} if traced is not None else {}),
        )
    report.update(
        outside_scan=excluded, suspect=int(flags.sum()), extended=int(edge.sum())
    )
    if traced is not None:
        report["traced"] = int(traced.sum())
        report["traced_unflagged"] = int((traced & (flags == 0)).sum())
    atomic(dest / "contact.json", report)
    if spec.pop("basis_only", False):
        spec.update(conflict_cells=8.0, strict_cells=4.5, dropped=0)
    spec.update(
        volume_zyx=list(volume),
        voxel_um=voxel_um,
        grades=np.bincount(img["grade"].reshape(-1), minlength=4).tolist(),
        overlap=int(img["conflict"].sum()),
        strict_overlap=int(img["pad"].sum()),
        contact=report,
        depth_limit_voxels=limit,
        conservative=False,
        angular=True,
        contact_parent=base.name,
        resolved=int((chosen & (flags == 0)).sum()),
        resolve=True,
        continuity=True,
        passes=1,
        taper=True,
    )
    atomic(dest / "layout.json", spec)
