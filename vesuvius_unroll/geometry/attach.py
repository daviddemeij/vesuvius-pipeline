"""Reversible recovery of supported patches in contested 846B regions."""

import ctypes as C
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(".")

from ..io import atomic, require, sha


def compute(p, n, s):
    source = Path(__file__).with_suffix(".cpp")
    so = source.with_name("native_attach.so")
    if not so.exists() or so.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-fPIC",
                "-shared",
                str(source),
                "-o",
                str(so) + ".tmp",
            ],
            check=True,
        )
        Path(str(so) + ".tmp").replace(so)
    lib = C.CDLL(str(so.resolve()))
    require(
        p.shape == n.shape == (*s.shape, 3)
        and p.dtype == np.uint16
        and n.dtype == np.int8
        and s.dtype == np.uint8,
        "Invalid positions",
    )
    require(all(v.flags.c_contiguous for v in (p, n, s)), "Non-contiguous input")
    out = np.zeros_like(s)
    rc = lib.attach(*s.shape, *(C.c_void_p(a.ctypes.data) for a in (p, n, s, out)))
    require(rc == 0 and not ((out > 0) & (s != 2)).any(), "Invalid proposal")
    return out


def run(variant):
    root = ROOT / variant
    folder = root / "layout"
    dest = folder / "attachments"
    dest.mkdir(exist_ok=True)
    manifest = folder / "layout.json"

    def checked(f):
        return folder / f

    spec = json.loads(checked("layout.json").read_text())
    shape = spec["shape"]
    p = np.empty((*shape, 3), "u2")
    n = np.empty((*shape, 3), "i1")
    s = np.empty(shape, "u1")
    start = 0
    for f in spec["chunks"]:
        with np.load(checked(f)) as z:
            g = z["g"]
            cols = slice(start, start + g.shape[1])
            p[:, cols] = z["zyx"]
            n[:, cols] = z["normal"]
            s[:, cols] = (g >= 2) * (1 + z["two"])
            if "contact" in spec:
                # Never bring back a contact explicitly rejected by ordering.
                s[:, cols][z["suspect"] != 0] = 0
            start = cols.stop
    remaining = spec["overlap"] - spec.get("contact", {}).get("suspect", 0)
    require(
        start == shape[1] and np.count_nonzero(s == 2) == remaining,
        "Missing contested point",
    )
    out = compute(p, n, s)
    del n
    counts = np.bincount(out.ravel(), minlength=3).tolist()
    print(variant, counts, flush=True)
    files = {}
    for i, f in enumerate(spec["chunks"]):
        cols = slice(i * 2048, (i + 1) * 2048)
        np.savez_compressed(dest / f, proposal=out[:, cols])
        files[f] = sha(dest / f)
    source = Path(__file__)
    atomic(
        dest / "receipt.json",
        dict(
            files=files,
            counts=counts,
            geometry=sha(manifest),
            source=sha(source),
            native=sha(source.with_suffix(".cpp")),
        ),
    )
