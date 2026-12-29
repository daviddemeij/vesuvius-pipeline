"""Audit PHerc1667 WSM window counts for max's 14 slabs and our full-volume grids."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import hashlib
import xml.etree.ElementTree as ET

import requests
import numpy as np
from .. import plan, ct
from ..io import atomic, sha, require


def mask():
    base = ct.source_url(plan.A).removesuffix("2/") + "5/"
    host, key = base.split("/PHerc1667/")
    prefix = "PHerc1667/" + key
    r = requests.get(host, params={"list-type": "2", "prefix": prefix}, timeout=30)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    require(root.findtext("{*}IsTruncated") == "false", "Incomplete inventory")
    contents = {
        s.findtext("{*}Key").removeprefix(prefix): s.findtext("{*}ETag").strip('"')
        for s in root.findall("{*}Contents")
    }

    def load(k):
        for _ in range(3):
            try:
                raw = requests.get(base + k, timeout=60)
                raw.raise_for_status()
                if (
                    hashlib.md5(raw.content, usedforsecurity=False).hexdigest()
                    == contents[k]
                ):
                    return raw.content
            except requests.RequestException:
                pass
        raise RuntimeError(k)

    spec = json.loads(load(".zarray"))
    shape = spec["shape"]
    require(
        shape == [1159, 476, 476]
        and spec["chunks"] == [128] * 3
        and spec["dtype"] == "|u1"
        and spec["order"] == "C"
        and spec["compressor"] is None
        and spec["fill_value"] == 0
        and spec["dimension_separator"] == "/",
        "Unexpected scan",
    )
    arr = np.zeros(shape, "u1")

    def add(k):
        start = np.array(list(map(int, k.split("/")))) * 128
        extent = np.minimum(np.array(shape) - start, 128)
        require(
            len(start) == 3 and np.all(extent > 0) and np.all(start >= 0), "Invalid key"
        )
        arr[tuple(map(slice, start, start + extent))] = np.frombuffer(
            load(k), "u1"
        ).reshape((128,) * 3)[tuple(map(slice, extent))]

    keys = sorted(k for k in contents if not k.startswith("."))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(add, keys))
    # Average complete pairs on each axis before thresholding, as in prepopen.py.
    m = arr[:-1].reshape(579, 2, 238, 2, 238, 2).sum((1, 3, 5), dtype="u2") >= 72 * 8
    return m, dict(
        volume=base,
        keys=len(keys),
        inventory=hashlib.sha256(
            json.dumps(contents, sort_keys=True).encode()
        ).hexdigest(),
        coarse=hashlib.sha256(arr).hexdigest(),
        mask=hashlib.sha256(m).hexdigest(),
    )


def retained(a, m):
    low = np.asarray(a) // 16
    high = (np.asarray(a) + 207) // 16
    # Out-of-mask cells still count in the denominator of max's --where test.
    return np.count_nonzero(m[tuple(map(slice, low, high))]) * 200 > np.prod(high - low)


def lattice(m, slabs):
    for k, z, y, ny, x, nx in slabs:
        for i, (dz, dy, dx) in enumerate(plan.OFFSETS):
            for zz, yy, xx in product(
                z + dz + 154 * np.arange(4),
                y + plan.axis(ny, dy),
                x + plan.axis(nx, dx),
            ):
                yield (
                    int(k),
                    i,
                    int(zz),
                    int(yy),
                    int(xx),
                    int(retained([zz, yy, xx], m)),
                )


def prepare(folder):
    m, meta = mask()
    f = folder / "1667-slabs.txt"
    slabs = np.loadtxt(f, dtype=int)
    require(
        slabs.shape == (14, 6) and np.all(np.diff(slabs[:, 1]) == 616), "Wrong slabs"
    )
    rows = np.asarray(list(lattice(m, slabs)), dtype="<i4")
    np.save("boxes.npy", rows)
    meta.update(
        boxes=sha("boxes.npy"),
        slabs=sha(f),
        windows=len(rows),
        selected=int(rows[:, -1].sum()),
    )
    print(meta, flush=True)
    atomic("coarse.json", meta)


def occupancy(path, rows):
    """Count all nonzero voxels, streaming each verified 128-cube once."""
    from collections import defaultdict, deque

    require(sha(path) == plan.A.inventory and plan.current() == plan.A, "Wrong scan")
    hashes = json.loads(path.read_bytes())
    # Anchor windows by first chunk to avoid retaining per-window chunk lists.
    homes = defaultdict(list)
    for i, origin in enumerate(rows):
        homes[tuple(int(v) // 128 for v in origin)].append(i)
    counts = np.zeros(len(rows), dtype=np.int32)

    def fetch(k):
        key = "/".join(map(str, k))
        return k, ct.fetch(key, hashes[key], 128)

    keys = sorted(tuple(map(int, k.split("/"))) for k in hashes)
    with ThreadPoolExecutor(5) as pool:
        pending = deque()
        iterator = iter(keys)
        for k in keys:
            while len(pending) < 10 and (v := next(iterator, None)) is not None:
                pending.append(pool.submit(fetch, v))
            pos, vol = pending.popleft().result()
            require(pos == k, "Bad chunk order")
            lower = tuple(v * 128 for v in k)
            for cell in product(*(range(v - 2, v + 1) for v in k)):
                for i in homes.get(cell, ()):
                    slices = []
                    for x, chunk in zip(rows[i], lower):
                        a = int(x) - chunk
                        if a + 192 <= 0:
                            break
                        slices.append(slice(max(0, a), min(a + 192, 128)))
                    else:
                        counts[i] += np.count_nonzero(vol[tuple(slices)])
            if k[1:] == (keys[0][1], keys[0][2]):
                print(k, flush=True)
    return counts


def summary(boxes, counts):
    out = []
    for k in sorted(set(boxes[:, 0])):
        at = boxes[:, 0] == k
        want = at & (boxes[:, -1] == 1)
        out.append(
            dict(
                slab=int(k),
                candidate=int(at.sum()),
                coarse=int(want.sum()),
                active=int((want & (counts > 0.001 * 192**3)).sum()),
            )
        )
    return out


def count(path):
    meta = json.loads(Path("coarse.json").read_bytes())
    require(sha("boxes.npy") == meta["boxes"], "Changed plan")
    maxrows = np.load("boxes.npy")
    ours = np.load(path / "tiles.npy")
    origins = np.concatenate((maxrows[:, 2:5], ours[:, 3:6]))
    counts = occupancy(path / "ct.json", origins)
    require(int((counts[len(maxrows) :] > 0).sum()) == 45123, "Wrong active set size")
    slabs = summary(maxrows, counts[: len(maxrows)])
    np.save("counts.npy", counts)
    atomic(
        "workload.json",
        dict(
            upstream=meta,
            counts=sha("counts.npy"),
            plan=sha(path / "tiles.npy"),
            inventory=sha(path / "ct.json"),
            slabs=slabs,
            active=sum(v["active"] for v in slabs),
            ours=int((counts[len(maxrows) :] > 0).sum()),
            ours_over_threshold=int((counts[len(maxrows) :] > 0.001 * 192**3).sum()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--contest", type=Path)
    mode.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.contest:
        prepare(args.contest)
    else:
        count(args.plan)
