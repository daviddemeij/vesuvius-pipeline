"""Evaluate the December 29 PHerc0846B release on the same scan grid as our layout."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from .. import plan
from ..geometry.measured import corrected as corrected
from ..geometry.measured import source_layout
from ..io import atomic, sha, require
from .compare import data, decompress, shape_score
from .proximity import exhaustive

SOURCE = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc0846B/segments/max-unroll-20261229/"
CENTER = "a29ec740a165bae66f4f3164843aa9685e3a5d115155b7a7c35d4bf6d5278795"
PINS = {
    "map/unroll.map.00": "bfcc58cb16fe9f5a90fb3bd1f142a6e419d204988bfd7b403d39b521c7bfddd2",
    "map/unroll.map.01": "501c6bb55d335c72f335d094474fcf936df7e0bb795d2a4efb9098b1c98582c1",
    "map/unroll.map.02": "0fe8638446fc8fa384a77ff1a376b1f9c1105ae2ff414cd86fcc0939b6d273ed",
    "map/unroll.map.03": "ce4a5e73cca638bb71a0157b21583adcb0fde562caff830232062ef41d0288ee",
}


def decode(f, shape, extra=()):
    """Read the map in its stored winding order. Coordinates are level-zero voxels."""
    header = json.loads(f.readline(8192))
    h, w = shape
    require(
        (header["h"], header["w"]) == shape and header["scale"] == 32.0,
        "Invalid map scale or size",
    )
    block = header["block"]
    require(block > 0 and len(header["xyz"]) == -(-w // block), "Invalid column spans")
    p = np.empty((h, w, 3), "f4")
    for j, length in enumerate(header["xyz"]):
        start = j * block
        count = min(block, w - start)
        plane = decompress(f.read(length), h * count * 12)
        q = plane.reshape(4, -1).T.copy().view("<i4").reshape(h, count, 3)
        np.cumsum(q, axis=0, out=q, dtype="i4")
        np.cumsum(q, axis=1, out=q, dtype="i4")
        # Signed fixed-point coordinates. Missing positions are masked by grade.
        p[:, start : start + count] = q.astype("f4") / 16 - 0.5
    layers = {}
    for key, size in header["maps"].items():
        if key in ("g", "two", *extra):
            require(key != "x", "Only full-resolution layers supported")
            layers[key] = decompress(f.read(size), h * w).reshape(h, w)
        else:
            f.seek(size, 1)
    require(f.tell() == f.seek(0, 2), "Trailing or missing bytes")
    solid = (layers.pop("g") >= 2) & (layers.pop("two") == 0)
    for start in range(0, h, 64):
        v = p[start : start + 64][solid[start : start + 64]]
        require(
            not np.any((v == -0.5).all(1)), "Missing coordinate on measured support"
        )
    return p, solid, layers


def reference(folder, extra=()):
    with io.BytesIO() as f:
        for path, pin in PINS.items():
            source = folder / path
            require(sha(source) == pin, "Changed reference " + path)
            with source.open("rb") as src:
                while chunk := src.read(4 << 20):
                    f.write(chunk)
        f.seek(0)
        return decode(f, (2259, 106426), extra)


def checked_layout(folder):
    return source_layout(folder, plan.B)


def ours(folder, *, viewer=False):
    spec = checked_layout(folder)
    if viewer:
        return corrected(folder, spec)
    pins = {k: sha(folder / k) for k in spec["chunks"]}
    return (*data(folder), pins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--public", type=Path)
    source.add_argument("--layout", type=Path)
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Evaluate corrected tifxyz positions on --layout",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "Use a fresh output")
    if args.public:
        require(not args.viewer, "Viewer coordinates require --layout")
        p, mask, _ = reference(args.public)
        pins = PINS
    else:
        p, mask, pins = ours(args.layout, viewer=args.viewer)
    result = shape_score(p, mask, plan.B)
    result.update(proximity=exhaustive(p, mask), shape=list(mask.shape), source=pins)
    atomic(args.out, result)
    print("verified", result["measured"], result["regular_cm2"])


if __name__ == "__main__":
    main()
