"""One GET per present Zarr chunk. Keep its verified bytes until the last tile."""

import hashlib
import os
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import requests

from . import plan

URL = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/0/"
)
SESSION = threading.local()


def source_url(scan):
    if scan == plan.A:
        return (
            "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
            "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2/"
        )
    return URL


def fetch(key, expected, chunk, url=None):
    url = url or source_url(plan.current())
    local = os.environ.get("VESUVIUS_CT")
    cache = os.environ.get("VESUVIUS_CACHE")
    path = Path(local or cache or ".") / key
    if local or (cache and path.exists()):
        raw = path.read_bytes()
        if (
            len(raw) != chunk**3
            or hashlib.md5(raw, usedforsecurity=False).hexdigest() != expected
        ):
            raise ValueError(f"CT mismatch: {path}")
        return np.frombuffer(raw, dtype=np.uint8).reshape((chunk,) * 3)
    if not hasattr(SESSION, "http"):
        SESSION.http = requests.Session()
    for attempt in range(12):
        try:
            r = SESSION.http.get(url + key, timeout=(8, 45))
            r.raise_for_status()
            raw = r.content
            if (
                len(raw) != chunk**3
                or hashlib.md5(raw, usedforsecurity=False).hexdigest() != expected
            ):
                raise ValueError(f"Incorrect CT chunk {key}")
            if cache:
                import tempfile

                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                    out.write(raw)
                os.replace(out.name, path)
            return np.frombuffer(raw, dtype=np.uint8).reshape((chunk,) * 3)
        except (requests.RequestException, ValueError):
            if attempt == 11:
                raise
            time.sleep(min(2**attempt, 25))


def keys(sp, chunk):
    return product(
        *(
            range(o // chunk, (o + n - 1) // chunk + 1)
            for o, n in zip(sp.origin_zyx, sp.valid_shape_zyx, strict=True)
        )
    )


def read_tiles(specs, etags, *, workers=24, ahead=48, side=192, chunk=128, get=fetch):
    remaining = Counter(key for spec in specs for key in keys(spec, chunk))
    lookup = {tuple(map(int, k.split("/"))): v for k, v in etags.items()}
    active = {}
    pending = deque()
    with ThreadPoolExecutor(workers) as pool:

        def prefetch(sp):
            needed = []
            for key in keys(sp, chunk):
                if key not in lookup:
                    continue  # verified sparse inventory plus fill_value=0
                needed.append(key)
                if key not in active:
                    active[key] = pool.submit(
                        get, "/".join(map(str, key)), lookup[key], chunk
                    )
            pending.append((sp, needed))

        iterator = iter(specs)
        for _ in range(min(ahead, len(specs))):
            prefetch(next(iterator))
        while pending:
            sp, needed = pending.popleft()
            tile = np.zeros((side,) * 3, np.uint8)
            for key in needed:
                offset = [
                    i * chunk - o for i, o in zip(key, sp.origin_zyx, strict=True)
                ]
                span = list(zip(offset, sp.valid_shape_zyx, strict=True))
                dst = tuple(slice(max(0, d), min(n, d + chunk)) for d, n in span)
                src = tuple(slice(max(0, -d), min(n - d, chunk)) for d, n in span)
                tile[dst] = active[key].result()[src]
                remaining[key] -= 1
                if remaining[key] == 0:
                    active.pop(key)
            more = next(iterator, None)
            if more is not None:
                prefetch(more)
            yield sp, tile if tile.any() else None
    if active:
        raise ValueError("Incomplete CT scan")


def groups(samples, batch=4):
    """Preserve native nonempty batch membership and original skip decisions."""
    spans = []
    inputs = []
    for spec, tile in samples:
        spans.append((spec, tile is not None))
        if tile is not None:
            inputs.append(tile)
        if len(inputs) == batch or (len(spans) >= 256 and not inputs):
            yield spans, np.stack(inputs) if inputs else None
            spans = []
            inputs = []
    if spans:
        yield spans, np.stack(inputs) if inputs else None
