"""Refine the lower-loss merge, and record a resumable checkpoint at each radius."""

import json
import os
from pathlib import Path

import numpy as np

from ..io import atomic, require, sha
from .refine import relax
from .solve import DEST, SOL, assess, forest, loss


def run(stage=2, radii=(0, 1, 3), *, direct=False):
    base = json.loads((DEST / "complete.json").read_text())
    source = base["source"]
    require(
        source == json.loads(Path("capture/complete.json").read_text()),
        "Unexpected input",
    )
    root = Path("candidate")
    root.mkdir(exist_ok=True)
    nodes, edges = [
        np.load(SOL / (k + ".npy"), mmap_mode="r") for k in ("nodes", "edges")
    ]
    factor = int(os.getenv("WINDING_CROSS", "1"))
    mass = edges["w"].sum(dtype="f8")
    require(
        len(nodes) == base["nodes"] and len(edges) == base["edges"],
        "Graph counts changed",
    )
    main = SOL / f"tangent-{stage}.npy"
    require(
        len(json.loads((SOL / "tangent.json").read_text())) > stage,
        "Missing tangent pass",
    )
    y = np.load(main)
    current = float(loss(edges, y) / mass)
    aligned = float(loss(edges, np.load(SOL / "slabs-aligned.npy")) / mass)
    initial = (
        aligned if direct else float(loss(edges, np.load(SOL / "coarse.npy")) / mass)
    )
    series = json.loads((SOL / "tangent.json").read_text())[: stage + 1]
    require(
        abs(current - series[-1]["after"]) < 1.0e-7 and current < initial,
        "Check proposal",
    )
    info = dict(
        method="slab median and shifted spatial contractions",
        aligned=aligned,
        pieces=json.loads((SOL / "piece.json").read_text())[:4],
        tangent=series,
        proposal=current,
        proposal_hash=sha(main),
        local=[],
    )
    if direct:
        info["direct"] = True
    else:
        info["coarse"] = initial
    print("chosen", factor, initial, current, flush=True)
    for radius in radii:
        dest = root / f"pass{radius}.npy"
        receipt = dest.with_suffix(".json")
        if receipt.exists():
            r = json.loads(receipt.read_text())
            require(
                sha(dest) == r["sha"] and r["proposal"] == info["proposal_hash"],
                "Wrong checkpoint",
            )
            y = np.load(dest)
            record = r["result"]
        else:
            record = relax(y, edges, radii=(radius,), limit=12, dynamic=direct)
            np.save(dest, y)
            atomic(
                receipt,
                dict(result=record, sha=sha(dest), proposal=info["proposal_hash"]),
            )
        info["local"] += record
    # Connectivity depends only on the edge set. All components can be
    # obtained in linear scan order without recomputing the spanning forest.
    _, cc, _ = forest(len(nodes), edges, np.ones(len(edges), "?"))
    result = assess(nodes, edges, y, cc, root)
    require(result["missed"] <= current + 1.0e-9, "Worse result")
    result.update(source=source, stages=info, cross_weight=factor)
    print("finished", factor, result["missed"], result["main_range"], flush=True)
    atomic(root / "complete.json", result)


if __name__ == "__main__":
    run()
