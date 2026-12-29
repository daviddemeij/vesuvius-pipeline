"""Install a verified lower-loss solution for the pinned graph."""

import json
import os
import shutil
from pathlib import Path

import numpy as np

from ..plan import run_id
from ..io import atomic, require, sha
from .solve import SOL, loss


def accept():
    root = Path("candidate")
    check = json.loads((root / "complete.json").read_text())
    source = json.loads(Path("capture/complete.json").read_text())
    require(
        check["source"] == source
        and (
            source["run"] == run_id()
            or sha("capture/complete.json")
            in {
                "bfda248b72b91080c733f3fecf23f9966f281f30dd9d0c8c5dfe655f1a040c10",
                "ca8d799dee909736bc3d820c1c0b14300a74f72bebbca8dfc5c70d9b7340c23f",
            }
        ),
        "Source changed",
    )
    require(
        check["cross_weight"] == int(os.getenv("WINDING_CROSS", "1")), "Wrong graph"
    )
    e = np.load(SOL / "edges.npy", mmap_mode="r")
    y = np.load(root / "turn.npy")
    missed = loss(e, y) / e["w"].sum(dtype="f8")
    stages = check["stages"]
    baseline = stages["aligned"] if stages.get("direct") else stages["coarse"]
    require(
        abs(missed - check["missed"]) < 1e-8 and missed < baseline,
        "Unexpected objective",
    )
    require(
        len(e) == check["links"] and len(y) == check["patches"], "Graph size mismatch"
    )
    for f in ("turn.npy", "cc.npy", "grade.npy"):
        dest = SOL / f
        if not dest.exists():
            shutil.copyfile(root / f, dest)
        require(sha(dest) == sha(root / f), "Solution changed")
    atomic(SOL / "complete.json", check)
    print("verified warm solve", float(missed), flush=True)


if __name__ == "__main__":
    accept()
