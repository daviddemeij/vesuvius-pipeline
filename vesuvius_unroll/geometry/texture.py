"""Resample the verified scan at five symmetric depths on frozen geometry."""

import ctypes as C
import json
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .. import plan as plan4
from ..ct import source_url, fetch
from ..io import atomic, require, sha

PLAN = Path("plan")
CACHE = Path("ct")
SAMPLE = np.dtype([("pos", "<u2", (3,)), ("normal", "i1", (3,)), ("g", "u1")])
assert SAMPLE.itemsize == 10


def source():
    meta = json.loads((PLAN / "plan.json").read_text())
    spec = plan4.SCANS[meta["kind"]]
    plan4.input_keys(PLAN, spec)
    url = source_url(spec)
    keys = json.loads((PLAN / "ct.json").read_text())
    return spec, url, keys


def validate_ct():
    """Verify cached CT tiles against the bound surface in this workspace."""
    folder = Path("layout")
    layout = json.loads((folder / "layout.json").read_bytes())
    if "regrid" not in layout:
        return
    scan = plan4.current()
    metadata = json.loads((folder / "ct.json").read_bytes())
    files = [name.replace("map-", "ct-") for name in layout["chunks"]]
    require(
        metadata.get("inventory") == scan.inventory
        and metadata.get("level") == scan.level
        and metadata.get("voxel_um") == scan.pitch
        and metadata.get("layout_inputs_sha256") == sha(folder / "inputs.json")
        and metadata.get("files") == files,
        "Cached CT does not match the current surface or scan",
    )
    hashes = metadata.get("files_sha256")
    require(
        isinstance(hashes, dict) and set(hashes) == set(files),
        "Incomplete CT tile checksums",
    )
    for name in files:
        path = folder / name
        require(
            path.is_file() and sha(path) == hashes[name],
            f"Missing or damaged CT tile {name}",
        )


def verified(key, etag, url, store=False):
    import hashlib

    path = CACHE / key.replace("/", "_")
    if path.exists():
        a = path.read_bytes()
        if (
            len(a) == 128**3
            and hashlib.md5(a, usedforsecurity=False).hexdigest() == etag
        ):
            return np.frombuffer(a, "u1")
    b = fetch(key, etag, 128, url)
    if store:
        p = path.with_suffix(".tmp")
        p.write_bytes(b.tobytes())
        p.replace(path)
    return b


def reads(keys, etags, url, store=False, workers=18):
    it = iter(keys)
    with ThreadPoolExecutor(workers) as pool:
        q = deque()

        def add():
            key = next(it, None)
            if key is not None:
                q.append((key, pool.submit(verified, key, etags[key], url, store)))

        for _ in range(3 * workers):
            add()
        while q:
            key, x = q.popleft()
            yield key, x.result()
            add()


def ptr(a):
    assert a.flags.c_contiguous
    return C.c_void_p(a.ctypes.data)


def sample(dest=Path("layout"), extra=()):
    src = Path(__file__).with_suffix(".cpp")
    so = src.with_name("native_texture.so")
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-fPIC",
                "-shared",
                str(src),
                "-o",
                str(so),
            ],
            check=True,
        )
    lib = C.CDLL(str(so.resolve()))
    spec, url, etags = source()
    paths = [dest, *extra]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate geometry")
    jobs = [prepare(path, spec, etags, lib) for path in paths]
    project_all(jobs, lib, etags, url)
    for job in jobs:
        store(job, spec, url)


def prepare(dest, spec, etags, lib):
    info = json.loads((dest / "layout.json").read_text())
    if "regrid" in info:
        info["layout_inputs_sha256"] = sha(dest / "inputs.json")
    rows, cols = info["shape"]
    n = rows * cols
    assert 0 < n < 2**31
    samples = np.empty(n, SAMPLE)
    offset = 0
    shapes = []
    for name in info["chunks"]:
        with np.load(dest / name) as d:
            size = d["g"].size
            shapes.append(d["g"].shape)
            out = samples[offset : offset + size]
            out["pos"] = d["zyx"].reshape(-1, 3)
            out["normal"] = d["normal"].reshape(-1, 3)
            out["g"] = d["g"].ravel()
        offset += size
    assert offset == n
    shape = tuple((d + 127) // 128 for d in spec.volume)
    count = int(np.prod(shape))
    idx = np.zeros(count + 1, "i8")
    lib.assign(n, ptr(samples), *shape, ptr(idx), None)
    np.cumsum(idx, out=idx)
    refs = np.empty(int(idx[-1]), "i4")
    start = idx.copy()
    lib.assign(n, ptr(samples), *shape, ptr(start), ptr(refs))
    assert np.array_equal(start[:-1], idx[1:])
    offsets = {}
    for i in np.flatnonzero(np.diff(idx) > 0):
        k = tuple(map(int, np.unravel_index(i, shape)))
        key = "/".join(map(str, k))
        if key in etags:
            offsets[key] = (idx[i], idx[i + 1], k)
    out = np.zeros((n, 2), "f4")
    print("CT samples", n, len(refs), len(offsets), flush=True)
    return dest, info, shapes, offsets, refs, samples, out


def project_all(jobs, lib, etags, url):
    # Reuse a single CT request for every surface that touches that chunk.
    # Ascending numeric order preserves accumulation order in each map.
    keys = set()
    for j in jobs:
        keys.update(j[3])
    order = sorted(keys, key=lambda k: tuple(map(int, k.split("/"))))
    t0 = time.monotonic()
    for i, (name, buf) in enumerate(reads(order, etags, url)):
        for _, _, _, offsets, refs, samples, out in jobs:
            if name in offsets:
                lo, hi, k = offsets[name]
                lib.project(
                    int(hi - lo), ptr(refs[lo:hi]), ptr(samples), *k, ptr(buf), ptr(out)
                )
        if i % 1000 == 0:
            print("CT", i, len(order), round(time.monotonic() - t0, 1), flush=True)


def store(job, spec, url):
    dest, info, shapes, offsets, refs, samples, out = job
    if "regrid" in info:
        require(
            info["layout_inputs_sha256"] == sha(dest / "inputs.json"),
            "Surface changed during CT sampling",
        )
    pos = 0
    counts = np.zeros((4, 4), "i8")
    files = []
    for name, size in zip(info["chunks"], shapes):
        stop = pos + int(np.prod(size))
        block = out[pos:stop].reshape(*size, 2)
        ct = np.clip(np.rint(block[:, :, 0]), 0, 255).astype("u1")
        peak = np.clip(np.rint(block[:, :, 1]), 0, 255).astype("u1")
        grade = samples["g"][pos:stop].reshape(size)
        for level in range(1, 4):
            mask = grade == level
            counts[level] += [
                int(mask.sum()),
                int((ct[mask] < 60).sum()),
                int((ct[mask] == 0).sum()),
                int((peak[mask] >= 240).sum()),
            ]
        filename = name.replace("map-", "ct-")
        np.savez_compressed(dest / filename, ct=ct, peak=peak)
        files.append(filename)
        pos = stop
    metadata = dict(
        scan=url,
        inventory=spec.inventory,
        voxel_um=spec.pitch,
        level=spec.level,
        chunk_count=len(offsets),
        samples="trilinear at -2.8, -1.4, 0, 1.4, 2.8 scan voxels on the outward normal, averaged. Interpolated gaps use the center only.",
        peak="maximum contributing scan voxel",
        files=files,
        fields=["all", "ct_under_60", "zero", "peak_at_least_240"],
        by_grade=counts.tolist(),
    )
    if "regrid" in info:
        metadata.update(
            layout_inputs_sha256=info["layout_inputs_sha256"],
            files_sha256={name: sha(dest / name) for name in files},
        )
    atomic(dest / "ct.json", metadata)
    print("textured", counts.tolist(), flush=True)


if __name__ == "__main__":
    sample()
