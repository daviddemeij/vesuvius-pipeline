"""Apply the public max geometry checks to observed, unambiguous support."""

import argparse
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from ..io import atomic, sha, require
from .compare import reference, data

FLAGS = (
    "OUT LONG SHORT NEEDLE DOUBLE CREASE RADIUS ZIGZAG CUT CLOSE "
    "PRESSED ORDER SIDE LEFT CORE"
).split()


def inputs(root, public, layout, scroll="PHerc1667", *, viewer=False):
    require(
        not viewer or (layout is not None and scroll == "PHerc0846B"),
        "Use --viewer with a PHerc0846B layout",
    )
    center = public / "centre-line-z-y-x.txt"
    if scroll == "PHerc0846B":
        from . import max846

        require(sha(center) == max846.CENTER, "Check the PHerc0846B centerline")
        if layout is None:
            p, solid, _ = max846.reference(public)
            pins = dict(max846.PINS)
        else:
            p, solid, pins = max846.ours(layout, viewer=viewer)
    elif layout is None:
        p, maps = reference(public)
        solid = (maps["g"] >= 2) & (maps["two"] == 0)
        p *= 2
        p -= 0.5
        pins = {"published": sha(public / "unroll.map.00")}
    else:
        p, solid = data(layout)
        pins = {k.name: sha(k) for k in sorted(layout.glob("map-*.npz"))}
    return prepare(root, p, solid, center, pins)


def prepare(root, p, solid, center, pins):
    """Write uniform-grade geocheck inputs without altering the source map."""
    pins = dict(pins)
    pins["center"] = sha(center)
    h, w = solid.shape
    # Uniform grade, no inpainted bridges or conflicting coordinates on either side.
    (root / "dim.txt").write_text(f"{h} {w} 0\n")
    (solid.astype("u1") * 2).tofile(root / "g.u8")
    # Keep temporary allocations bounded for 200+ million point maps.
    max_z = 0
    with (root / "xyz.i4").open("wb") as stream:
        for i in range(0, h, 32):
            part = p[i : i + 32].copy()
            part[~solid[i : i + 32]] = 0
            q = np.rint(part * 16).astype("<i4")
            require(np.max(np.abs(q / 16 - part)) <= 1 / 32, "Wrong coordinate frame")
            max_z = max(max_z, int(q[..., 0].max()))
            q.tofile(stream)
    curve = np.loadtxt(center, comments="#", ndmin=2)
    z = np.arange(int(max_z / 16) + 400)
    np.stack([np.interp(z, curve[:, 0], curve[:, k]) for k in (1, 2)], 1).astype(
        "<f4"
    ).tofile(root / "core.f4")
    np.tile(np.float32([8, 12]), (-(-h // 64) * -(-w // 64), 1)).tofile(
        root / "thick.f4"
    )
    return solid, pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument(
        "--scroll", choices=["PHerc1667", "PHerc0846B"], default="PHerc1667"
    )
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    require(not args.out.exists(), "Use a new report path")
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        mask, pins = inputs(
            folder, args.reference, args.layout, args.scroll, viewer=args.viewer
        )
        stats = check(folder, mask, pins, args.binary, args.threads)
        atomic(args.out, stats)
        print(stats["measured"], stats["counts"], stats["seconds"])


def check(folder, mask, pins, binary, threads):
    start = time.perf_counter()
    proc = subprocess.run(
        [binary.resolve(), folder, str(threads)],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    elapsed = time.perf_counter() - start
    flags = np.memmap(folder / "imp.u32", "<u4", "r", shape=mask.shape)[mask]
    hits = {k: int(np.count_nonzero(flags & (1 << i))) for i, k in enumerate(FLAGS)}
    return dict(
        measured=len(flags),
        counts=hits,
        long_or_short=int(np.count_nonzero(flags & 6)),
        shape=int(np.count_nonzero(flags & 511)),
        any_flag=int(np.count_nonzero(flags)),
        seconds=elapsed,
        threads=threads,
        output=proc.stdout.splitlines(),
        sources=pins,
        binary=sha(binary),
    )


if __name__ == "__main__":
    main()
