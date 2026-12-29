"""Compare verified PHerc1667 Reader bands in their recorded UV frame."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..io import atomic, require, sha
from ..models import READER
from ..plan import A


def read(path):
    return json.loads(path.read_bytes())


def inputs(root):
    reader = root / "reader"
    spec = read(root / "layout/layout.json")
    pins = read(root / "layout/inputs.json")
    model = read(reader / "inputs.json")
    receipt = read(reader / "complete.json")
    require(
        model.pop("map") == {k: v for k, v in pins.items() if k != "layout.json"}
        and pins["layout.json"] == sha(root / "layout/layout.json")
        and model["weights"] == READER
        and model["inventory"] == A.inventory
        and receipt["inputs"] == sha(reader / "inputs.json")
        and spec["pitch_cells"] == 4.0
        and tuple(spec["volume_zyx"]) == A.volume,
        "Expected verified PHerc1667 ink and ordered layout",
    )
    files = {}
    for y, h in enumerate(receipt["bands"]):
        f = reader / f"band-{y:02}.json"
        require(sha(f) == h, "Damaged band")
        r = read(f)
        require(
            r["y"] == y and r["meta"]["inputs"] == receipt["inputs"],
            "Unrelated band",
        )
        for name, rec in r["files"].items():
            if rec["valid"]:
                b = int(name.split("-")[-1].split(".")[0])
                require(name == f"band-{y:02}-{b:02}.npz", "Unexpected block")
                files[y, b] = (reader / name, rec)
    require(
        sum(rec["valid"] for _, rec in files.values()) == receipt["valid"] > 0,
        "Support changed",
    )
    return model, spec, files, receipt["valid"], sha(reader / "complete.json")


def load(item):
    path, rec = item
    require(sha(path) == rec["sha256"], "Damaged Reader texture")
    with np.load(path) as a:
        return a["linear"]


def pairs(first, second, delta, block=(288, 128 * 288)):
    """Second's origin in first's pixels. Both have the same 48px margin."""
    h, w = block
    dy, dx = delta

    @lru_cache(maxsize=10)
    def fetch(k):
        return load(second[k])

    for (row, col), item in sorted(first.items()):
        a = load(item)
        top = row * h - dy
        left = col * w - dx
        bottom, right = top + a.shape[0], left + a.shape[1]
        for j in range(top // h, (bottom - 1) // h + 1):
            for i in range(left // w, (right - 1) // w + 1):
                if (j, i) not in second:
                    continue
                b = fetch((j, i))
                y, x = j * h, i * w
                t, x0 = max(top, y), max(left, x)
                u, r = min(bottom, y + b.shape[0]), min(right, x + b.shape[1])
                if t < u and x0 < r:
                    yield (
                        a[t - top : u - top, x0 - left : r - left],
                        b[t - y : u - y, x0 - x : r - x],
                    )


def measure(regions, ref, run):
    n = 0
    sx = sy = sxx = syy = sxy = sae = 0.0
    for a, b in regions:
        valid = (a >= 0) & (b >= 0)
        x = a[valid].astype("f8")
        y = b[valid].astype("f8")
        n += x.size
        sx += x.sum()
        sy += y.sum()
        sxx += x @ x
        syy += y @ y
        sxy += x @ y
        sae += np.abs(x - y).sum()
    require(0 < n <= min(ref, run), "Invalid joint Reader support")
    vx, vy = sxx - sx * sx / n, syy - sy * sy / n
    corr = (sxy - sx * sy / n) / (vx * vy) ** 0.5 if min(vx, vy) > 0 else None
    return dict(
        reference_valid=ref,
        current_valid=run,
        joint=n,
        support_iou=n / (ref + run - n),
        mean_reference=sx / n,
        mean_current=sy / n,
        mae=sae / n,
        pearson=corr,
    )


def compare(reference, run):
    a, sa, fa, na, ha = inputs(reference)
    b, sb, fb, nb, hb = inputs(run)
    require(
        a == b and sa["order"] == sb["order"] and sa["position"] == sb["position"],
        "Different Reader settings or map convention",
    )
    # uv0 uses half-grid cells. One layout step is 4 cells or 8 Reader pixels.
    delta = (np.array(sb["uv0"]) - sa["uv0"])[::-1] * 2
    require(np.array_equal(delta, delta.astype(int)), "Subpixel UV translation")
    offset = delta.astype(int).tolist()
    report = measure(pairs(fa, fb, offset), na, nb)
    return dict(reference=ha, current=hb, origin_delta_yx=offset, **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "Choose a new report path")
    report = compare(args.reference, args.run)
    atomic(args.out, report)
    print(report)


if __name__ == "__main__":
    main()
