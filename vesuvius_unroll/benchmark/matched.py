"""Match measured surface points in the same scan before comparing local lengths."""

import argparse
import json
from pathlib import Path
import numpy as np
from ..io import atomic, require, sha
from . import max846, proximity

AXES = (("axial", "down"), ("across", "along"))


def pack(p, visible):
    require(
        p.shape == (*visible.shape, 3)
        and visible.ndim == 2
        and visible.dtype == bool
        and p.dtype == np.float32
        and visible.size < 2**31,
        "Invalid map or mask",
    )
    p, visible = (np.require(v, requirements=["C", "A"]) for v in (p, visible))
    idx = np.cumsum(visible, dtype="i4")
    n = int(idx[-1])
    ratios = np.zeros((n, 2), "f8")
    runs = np.zeros((n, 2), "u1")
    code = proximity.native().sheet_runs(
        *visible.shape,
        p.ctypes.data,
        visible.ctypes.data,
        idx.ctypes.data,
        n,
        ratios.ctypes.data,
        runs.ctypes.data,
    )
    require(code == 0, f"Invalid arc centers ({code})")
    del idx
    points = np.empty((n, 3), "f4")
    start = 0
    for i in range(0, len(p), 64):
        v = p[i : i + 64][visible[i : i + 64]]
        points[start : start + len(v)] = v
        start += len(v)
    require(start == n, "Count mismatch")
    return points, ratios, runs


def validate(data, expected):
    p, scale, runs = data
    require(len(p) == expected["measured"], "Changed coverage")
    for axis, (name, along) in enumerate(AXES):
        require(
            int(runs[:, axis].sum()) == expected["runs"][along]["regular"],
            "Continuity mismatch",
        )
        v = scale[:, axis]
        desc = expected["distortion"][name]
        n = int(np.count_nonzero(v))
        require(
            n == desc["n"] and np.count_nonzero(v > 1.25) / n == desc["over25"],
            "Distortion mismatch",
        )


def reciprocal(a, b):
    # All measured sites participate, including ones too close to a tear to
    # estimate distortion. This avoids seeking out a more favorable neighbor.
    ab = proximity.nearest6(b, a)
    ba = proximity.nearest6(a, b)
    out = dict(
        our_to_public=int(np.count_nonzero(ab >= 0)),
        public_to_our=int(np.count_nonzero(ba >= 0)),
    )
    sq = np.full(len(a), np.inf, "f4")
    for i in range(0, len(a), 1000000):
        ids = np.flatnonzero(ab[i : i + 1000000] >= 0) + i
        ids = ids[ba[ab[ids]] == ids]
        d = a[ids] - b[ab[ids]]
        sq[ids] = np.einsum("ij,ij->i", d, d)
    return ab, sq, out


def describe(v):
    require(len(v) > 0, "Empty support")
    med, p95 = np.quantile(v, [0.5, 0.95], overwrite_input=True)
    return dict(
        median=float(med - 1), p95=float(p95 - 1), tail=int((v > 1.25).sum()), n=len(v)
    )


def published_edits(ok, layers):
    """Count release annotations on precisely the sites used in our comparison."""
    out = {}
    for key in ("state", "moved", "imp"):
        layer = layers[key]
        require(layer.shape == ok.shape and layer.dtype == np.uint8, "Unexpected layer")
        counts = np.zeros(256, "i8")
        for i in range(0, len(ok), 64):
            part = slice(i, i + 64)
            counts += np.bincount(layer[part][ok[part]], minlength=256)
        out[key] = {str(i): int(counts[i]) for i in np.flatnonzero(counts)}
        if key == "moved":
            # Units of 1/16 voxel. 254 means further, 255 means no earlier point.
            out["over_075"] = int(counts[13:255].sum())
    return out


def paired(a, b, ab, sq, radius, *, split=False):
    ids = np.flatnonzero(sq <= radius**2).astype("i4")
    k = ab[ids]
    out = {"pairs": len(k)}
    for axis, (name, _) in enumerate(AXES):
        left = a[2][ids, axis]
        right = b[2][k, axis]
        cont = dict(
            ours=int(left.sum()),
            published=int(right.sum()),
            both=int((left & right).sum()),
        )
        x = a[1][ids, axis]
        y = b[1][k, axis]
        ok = (x > 0) & (y > 0)
        out[name] = dict(runs=cont, ours=describe(x[ok]), published=describe(y[ok]))
        if split:
            both = (left & right).astype(bool)
            require(not (both & ~ok).any(), "48-edge run without a valid central arc")
            for key, keep in (("complete48", both), ("other12", ok & ~both)):
                out[name][key] = (
                    dict(ours=describe(x[keep]), published=describe(y[keep]))
                    if keep.any()
                    else None
                )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("public_score", type=Path)
    parser.add_argument("our_score", type=Path)
    parser.add_argument("output", type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--viewer", action="store_true")
    inputs.add_argument(
        "--baked", action="store_true", help="Use a derivative and its baked audit"
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Count published edits and split the six-voxel sample by continuity",
    )
    args = parser.parse_args()
    require(not args.output.exists(), "Select a new output file")
    checks = [
        json.loads(path.read_bytes()) for path in (args.our_score, args.public_score)
    ]
    require(max846.PINS == checks[1]["source"], "Published input changed")
    if args.baked:
        receipt = checks[0]["receipt"]
        record = args.layout / "inputs.json"
        require(
            receipt["scroll"] == "PHerc0846B"
            and receipt == json.loads((args.layout.parent / "regrid.json").read_bytes())
            and receipt["layout"] == sha(record)
            and receipt["regrid"] == max846.checked_layout(args.layout).get("regrid"),
            "Different derivative",
        )
        p, ok, pins = max846.ours(args.layout, viewer=True)
        require(pins == json.loads(record.read_bytes()), "Derivative maps changed")
        checks[0] = checks[0]["shape"]
    else:
        p, ok, pins = max846.ours(args.layout, viewer=args.viewer)
        require(pins == checks[0]["source"], "Score inputs differ")
    ours = pack(p, ok)
    del p, ok
    validate(ours, checks[0])
    print("verified our measurements", flush=True)
    extra = ("state", "moved", "imp") if args.diagnostics else ()
    p, ok, layers = max846.reference(args.public, extra)
    edits = published_edits(ok, layers) if args.diagnostics else None
    del layers
    other = pack(p, ok)
    del p, ok
    validate(other, checks[1])
    print("verified published measurements", flush=True)
    ab, sq, result = reciprocal(ours[0], other[0])
    if edits is not None:
        result["edits"] = edits
    print(result, flush=True)
    result.update(public_score=sha(args.public_score), our_score=sha(args.our_score))
    for r in (6, 2, 4):
        result[str(r)] = paired(
            ours, other, ab, sq, r, split=args.diagnostics and r == 6
        )
        print(r, result[str(r)], flush=True)
        atomic(args.output, result)


if __name__ == "__main__":
    main()
