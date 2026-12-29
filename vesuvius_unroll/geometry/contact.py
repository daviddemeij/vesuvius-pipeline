"""1667 experimental fit. Geometry is frozen before computing any reference scores."""

import ctypes as C
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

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


def measure(
    p,
    n,
    seen,
    priority=None,
    return_field=False,
    taper=False,
    volume=(9269, 3808, 3808),
):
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
    lib = C.CDLL(str(so.resolve()))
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


def ordered(dest=Path("ordered")):
    base = Path("relaxed")
    primary, outer = 1.35, 2.0
    limit = 2.5
    volume = (9269, 3808, 3808)
    voxel_um = 9.596
    if tuple(json.loads(Path("plan/plan.json").read_bytes())["volume"]) != volume:
        raise ValueError("This benchmark requires PHerc1667")
    if not (base / "layout.json").exists():
        layout.run(
            screen=0.000002,
            iterations=800,
            cycles=10,
            stiffness=0.00035,
            axial=True,
            conflict_cells=8.0,
            dest=base,
        )
    spec = json.loads((base / "layout.json").read_text())
    require(spec["axial_distance"] and spec["pitch_cells"] == 4.0, "Unexpected layout")
    img, edge = adaptive(base, primary, outer)
    p, n, seen = split(img)
    orig = img["conflict"].copy()
    chosen = test(p.astype("f4") * 0.25 + 0.5, seen >= 2, orig > 0)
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
        )
    report.update(
        outside_scan=excluded, suspect=int(flags.sum()), extended=int(edge.sum())
    )
    atomic(dest / "contact.json", report)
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
