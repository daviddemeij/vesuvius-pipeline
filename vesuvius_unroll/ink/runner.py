"""Reader V5 on a frozen measured surface. Each band has a durable checksum receipt."""

import io
import json
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..io import atomic, require, sha
from ..models import READER
from .mesh import NB, NX, NY, STEP, B, T, band, key, plan, read_grid

OUT = Path("reader")
START = time.monotonic()


def seconds():
    return round(time.monotonic() - START, 2)


def pack(**data):
    b = io.BytesIO()
    with zipfile.ZipFile(
        b, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as f:
        for name, a in data.items():
            with f.open(name + ".npy", "w") as stream:
                np.lib.format.write_array(stream, a, allow_pickle=False)
    return b.getvalue()


def compress(y, b, a):
    # Every supported pixel has its unthresholded linear Reader response.
    # Negative one is a distinct sentinel outside CT support.
    den = a[:, :, 2]
    ok = den > 0
    count = int(ok.sum())
    if not count:
        return dict(valid=0)
    np.maximum(den, 1e-10, out=den)
    prob = np.where(ok, a[:, :, 0] / den, -1).astype("<f2")
    ct = np.rint(a[:, :, 1] / den).clip(0, 255).astype("u1")
    s = prob.shape
    ct3 = ct.reshape(s[0] // 3, 3, s[1] // 3, 3).sum((1, 3), dtype="u2")
    ct3 = ((ct3 + 4) // 9).astype("u1")
    data = pack(linear=prob, ct3=ct3)
    name = key(y, b)
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return dict(valid=count, sha256=sha(path), bytes=len(data))


def weight():
    axis = np.exp(-0.5 * (np.linspace(-1, 1, 384, dtype="f4") / 0.38) ** 2)
    axis[:24] *= np.maximum(0.001, np.sin(np.linspace(0, np.pi / 2, 24)) ** 2)
    axis[-24:] = axis[:24][::-1]
    return np.maximum(1e-4, axis[:, None] * axis[None, :])[:, :, None]


def precision(y, override=None):
    if override is not None:
        return override, "native-fp16"
    if y < 3:
        return 4, "autocast-fp16"
    return (2 if y < 22 else 6), "native-fp16"


def run(weights, batch=None):
    import psutil
    import torch

    from .infer import Cache, predict, setup
    from .network import load_reader

    require(sha(weights) == READER, "Unexpected Reader weights")
    require(batch is None or 1 <= batch <= 8, "Expected batch 1 through 8")
    OUT.mkdir(exist_ok=True)
    layout = Path("layout")
    from ..plan import input_keys

    input_keys(Path("plan"))
    spec = json.loads((layout / "layout.json").read_bytes())
    pins = {
        str(Path(folder) / name): sha(layout / folder / name)
        for name in spec["chunks"]
        for folder in ("", "attachments", "strain")
    }
    ident = {
        "map": pins,
        "weights": READER,
        "batch": batch,
        "precision": "native-fp16" if batch else "release-20261229",
        "inventory": sha("plan/ct.json"),
    }
    check = OUT / "inputs.json"
    if check.exists():
        require(json.loads(check.read_bytes()) == ident, "Reader inputs changed")
    else:
        atomic(check, ident)
    start = 0
    while start < NY and (OUT / band(start)).exists():
        row = json.loads((OUT / band(start)).read_bytes())
        require(row["y"] == start and row["meta"]["inputs"] == sha(check), "Stale band")
        for f, info in row["files"].items():
            if info["valid"]:
                require(sha(OUT / f) == info["sha256"], "Damaged Reader band")
        start += 1
    if start == NY and (OUT / "complete.json").exists():
        return
    inv = {
        tuple(map(int, k.split("/"))): v
        for k, v in json.loads(Path("plan/ct.json").read_bytes()).items()
    }
    grid = read_grid(layout, pins)
    net = load_reader(weights).eval()
    kernel = setup()
    first = max(0, start - 1)
    bands = plan(grid, inv, first)
    required = [set(b[0][1]) if b else set() for b in bands]
    ram = psutil.virtual_memory().total > 41 * 1024**3
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    cap = min(
        max(map(len, required)) + 4,
        9200 if vram >= 35 else (5300 if vram >= 20 else 2600),
    )
    cache = Cache(inv, required, cap, ram)
    half = False
    meta = dict(
        inputs=sha(check),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        ram=ram,
        cap=cap,
        first=first,
        start=start,
        n_ct=len(cache.order),
    )
    print("ready", meta, seconds())
    atomic(OUT / "settings.json", meta)
    wt = weight()
    rows = {}
    prev = {}
    with ThreadPoolExecutor(2) as pool, torch.inference_mode():
        for j, parts in enumerate(bands):
            y = j + first
            bs, mode = precision(y, batch)
            if mode == "native-fp16" and not half:
                net.half()
                half = True
            amp = mode if half else torch.float16
            tick = time.monotonic()
            line = grid[y * T : y * T + 50]
            keys = required[j]
            cache.begin(j, keys)
            live, ids = parts[0] if parts else (np.array([], int), np.array([], int))
            ptr = cache.device(ids) if len(keys) <= cap else None
            print("row", y, "CT", len(keys), "tiles", len(live), "staged", seconds())
            hcarry = None
            files = {}
            pending = deque()
            count = 0

            def collect():
                name, task = pending.popleft()
                files[name] = task.result()

            for b in range(NB):
                z = b * B
                stop = min(z + B, NX)
                a = live[(live >= z) & (live < stop)]
                width = (stop - z) * STEP
                region = np.zeros((384, width + 96, 3), "f4")
                if hcarry is not None:
                    region[:, :96] += hcarry
                hcarry = None

                def score(indices, page):
                    nonlocal count
                    if not len(indices):
                        return
                    if page is None:
                        k0 = int(indices[0]) * T
                        sub = cache.needs(line[:, k0:], int(indices[-1]) * T - k0 + 50)
                        if len(sub) > cap:
                            require(len(indices) > 1, "Too many chunks per tile")
                            mid = len(indices) // 2
                            score(indices[:mid], None)
                            score(indices[mid:], None)
                            return
                        page = cache.device(sub)
                    # The prior band contributes only to the initial vertical overlap.
                    for i in range(0, len(indices), bs):
                        sel = indices[i : i + bs]
                        batch = [line[:, x * T : x * T + 50] for x in sel]
                        v = predict(net, kernel, page, batch, amp, trial=False)
                        for x, r in zip(sel, v):
                            off = (x - z) * STEP
                            region[:, off : off + 384] += r * wt
                        count += len(sel)

                score(a, ptr)
                if len(a) and a[-1] == stop - 1:
                    hcarry = region[:, width:].copy()
                if b in prev:
                    region[:96, :width] += prev.pop(b)
                if y + 1 < NY and np.any(region[STEP:, :width, 2] > 0):
                    prev[b] = region[STEP:, :width].copy()
                if y < start:
                    continue
                pending.append(
                    (key(y, b), pool.submit(compress, y, b, region[:STEP, :width]))
                )
                if len(pending) >= 3:
                    collect()
                if b % 6 == 5:
                    print("step", y, b, count, seconds())
            while pending:
                collect()
            require(count == len(live), "Missing tile")
            cache.end(j, keys)
            print(
                "row done",
                y,
                count,
                round(time.monotonic() - tick, 2),
                seconds(),
                cache.sent,
                torch.cuda.max_memory_allocated() // 2**20,
            )

            if y >= start:
                report = dict(
                    meta=dict(meta, amp=mode, bs=bs),
                    y=y,
                    files=files,
                    tiles=count,
                    elapsed=seconds(),
                    live=live.tolist(),
                )
                atomic(OUT / band(y), report)
    cache.finish()
    reports = [json.loads((OUT / band(i)).read_bytes()) for i in range(NY)]
    atomic(
        OUT / "complete.json",
        dict(
            inputs=sha(check),
            bands=[sha(OUT / band(i)) for i in range(NY)],
            tiles=sum(r["tiles"] for r in reports),
            valid=sum(f["valid"] for r in reports for f in r["files"].values()),
            seconds=seconds(),
        ),
    )
