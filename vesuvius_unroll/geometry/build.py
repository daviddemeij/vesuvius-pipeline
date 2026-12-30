"""Dense four-grid voting in rolling 16-cell planes, without duplicate slab seams."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .. import plan as plan4
from ..io import atomic
from .model import align, arrays, lib, ptr, read

NODE = np.dtype([("zyx", "<f4", (3,)), ("n", "<u2"), ("conf", "u1"), ("band", "u1")])
EDGE = np.dtype([("a", "<i4"), ("b", "<i4"), ("k", "<i4"), ("w", "<f4")])
POINT = np.dtype(
    [
        ("id", "<i4"),
        ("pos", "<u2", (3,)),
        ("normal", "i1", (3,)),
        ("conf", "u1"),
        ("band", "u1"),
        ("pad", "u1"),
    ]
)
assert NODE.itemsize == EDGE.itemsize == POINT.itemsize == 16
ROOT = Path("capture")
DEST = Path("bands")
PLAN = Path("plan")


def load_curve(path):
    raw = json.loads(path.read_text())
    if isinstance(raw, dict):
        c = np.array([[r["z"], r["y"], r["x"]] for r in raw["control_points"]])
    else:
        c = np.array(raw)[:, ::-1]
    assert np.all(np.diff(c[:, 0]) > 0)
    return (c - 0.5) * 0.5


def plane(z, shape, tiles, data, params, offset, prev, nextplane, path):
    head = np.zeros(4, "i8")
    assert (
        prev.shape == tuple(shape[1:]) == nextplane.shape
        and prev.dtype == nextplane.dtype == np.uint64
    )
    assert (
        tiles.shape == (len(data), 4)
        and params.shape == (len(data), 3)
        and np.isfinite(params).all()
    )
    assert (
        tiles.dtype == np.int32
        and params.dtype == np.float32
        and (tiles[:, :3] >= 0).all()
    )
    control = lib.band16(
        z,
        *map(int, shape),
        len(data),
        ptr(tiles),
        ptr(data),
        ptr(params),
        int(offset),
        ptr(prev),
        ptr(nextplane),
        os.fsencode(path),
        ptr(head),
    )
    if control or path.stat().st_size != 32 + 16 * sum(head[1:]):
        raise RuntimeError(f"band emission {z}, {control}")
    return head


def inspect(path):
    with path.open("rb") as f:
        base, n, m, num_points = np.fromfile(f, "i8", 4)
        nodes = np.fromfile(f, NODE, n)
        edges = np.fromfile(f, EDGE, m)
        points = np.fromfile(f, POINT, num_points)
        assert f.tell() == path.stat().st_size == 32 + 16 * (n + m + num_points)
    return base, nodes, edges, points


def seen(last_row, processed):
    while True:
        try:
            progress = json.loads((ROOT / "progress.json").read_text())
        except FileNotFoundError:
            progress = dict(last=-1)
        if progress["last"] >= last_row or (ROOT / "complete.json").exists():
            break
        if Path("ingest.status").exists() and not (ROOT / "complete.json").exists():
            raise RuntimeError("Verify ingestion")
        time.sleep(2)
    # Progress advances after the writer has drained its entire queue.
    return np.array(
        [i for i in processed if (ROOT / f"tiles/t{i:07d}.bin").exists()], dtype="i4"
    )


def run(*, until=None):
    DEST.mkdir(exist_ok=True)
    spec = plan4.lattice()
    grid = plan4.load_rows(PLAN, spec)
    curve = load_curve(PLAN / "curve.json")
    shape = tuple((d + 1) // 2 for d in spec.volume)
    boundary = np.zeros(shape[1:], dtype="u8")
    scratch = np.empty_like(boundary)
    origin = grid[:, 3] // 2
    params = np.full((len(grid), 3), np.nan, "f4")
    flags = np.zeros(len(grid), "u1")
    start = time.monotonic()
    n = m = num_points = 0
    cache = {}

    def decode(i):
        z, y, x = grid[i, 3:6] // 2
        cy, cx = [np.interp(z + 47.5, curve[:, 0], curve[:, j]) for j in (1, 2)]
        return i, read((ROOT / f"tiles/t{i:07d}.bin").read_bytes(), (cy - y, cx - x))

    step = 64
    checkpoint = DEST / "progress.json"
    first = 0
    if checkpoint.exists():
        r = json.loads(checkpoint.read_text())
        first, n, m, num_points = r["next"], r["nodes"], r["edges"], r["points"]
        with np.load(DEST / f"context-{first}.npz") as data:
            params[:] = data["params"]
            flags[:] = data["flags"]
            boundary[:] = data["boundary"]
        record = r
    if until is not None and (until <= 0 or until % step or until >= shape[0]):
        raise ValueError(
            "Partial build must stop on a 64-cell boundary inside the scan"
        )
    for z in range(first, until or shape[0], step):
        stop = min(z + step, shape[0])
        # Include future neighbors in orientation and phase registration.
        window = np.flatnonzero((origin + 96 > z) & (origin < stop + 48))
        known = (
            seen(int(window[-1]) if len(window) else -1, window)
            if len(window)
            else window
        )
        use = known[origin[known] < stop]
        if (flags[window] == 1).sum() and not np.isin(
            window[flags[window] == 1], known
        ).all():
            raise RuntimeError("Lost active inputs")
        keep = set(known)
        for i in list(cache):
            if i not in keep:
                del cache[i]
        counts = [0, 0, 0]
        if len(known):
            if len(known) > 19700:
                raise RuntimeError("Review memory plan first")
            with ThreadPoolExecutor(5) as pool:
                for i, item in pool.map(decode, [i for i in known if i not in cache]):
                    cache[i] = item
            a, b, c = arrays(known, grid, cache)
            par = align(a, b, c, params[known])
            params[use] = par[origin[known] < stop]
            tiles, data, stats = (
                arrays(use, grid, cache) if len(use) else (a[:0], b[:0], c[:0])
            )
            counts = [
                len(use),
                int((params[use, 2] > 0).sum()),
                int((params[use, 0] > 0).sum()),
            ]
        else:
            tiles = np.empty((0, 4), "i4")
            data = np.empty(0, np.uintp)
        flags[use] = 1
        for zp in range(z, stop, 16):
            path = DEST / f"b{zp:05d}.bin"
            tmp = path.with_suffix(".tmp")
            head = plane(zp, shape, tiles, data, params[use], n, boundary, scratch, tmp)
            tmp.replace(path)
            boundary, scratch = scratch, boundary
            n += int(head[1])
            m += int(head[2])
            num_points += int(head[3])
        tmp = DEST / f"context-{stop}.npz"
        np.savez_compressed(
            tmp.with_suffix(".tmp.npz"), params=params, flags=flags, boundary=boundary
        )
        tmp.with_suffix(".tmp.npz").replace(tmp)
        record = dict(
            next=stop,
            nodes=n,
            edges=m,
            points=num_points,
            active=int(flags.sum()),
            band_tiles=counts,
            elapsed=round(time.monotonic() - start, 1),
        )
        atomic(checkpoint, record)
        (DEST / f"context-{z}.npz").unlink(missing_ok=True)
        if os.environ.get("ROLLING_FIELDS") == "1":
            # Retire transient fields after durable band checkpoint.

            for i in use[origin[use] + 96 <= stop]:
                (ROOT / f"tiles/t{i:07d}.bin").unlink(missing_ok=True)
            (ROOT / "retired").write_text(str(stop * 2))
        print("built", record, flush=True)
    if until is not None:
        return
    while not (ROOT / "complete.json").exists():
        if Path("ingest.status").exists():
            raise RuntimeError("No verified archive")
        time.sleep(5)
    meta = json.loads((ROOT / "verified/manifest.json").read_bytes())
    if np.flatnonzero(flags).tolist() != meta["active_ids"]:
        raise RuntimeError("Provisional IDs do not agree with sealed archive")
    record.update(
        source=json.loads((ROOT / "complete.json").read_bytes()),
        shape=shape,
        vote_sha=plan4.sha(Path(__file__).with_name("cells.cpp")),
        plan=plan4.sha(PLAN / "plan.json"),
    )
    atomic(DEST / "complete.json", record)


if __name__ == "__main__":
    run()
