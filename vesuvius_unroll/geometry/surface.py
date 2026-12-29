"""Read core and flagged overlap samples in native map order."""

import json

import numpy as np

from ..io import require, sha


def surfaces(folder, method="anchored"):
    meta = json.loads((folder / "layout.json").read_bytes())
    masks = json.loads((folder / "attachments/receipt.json").read_bytes())
    u = 0
    for name in meta["chunks"]:
        mask = folder / "attachments" / name
        require(sha(mask) == masks["files"][name], "Incorrect recovery mask")
        with np.load(folder / name) as a, np.load(mask) as b:
            extra = b["proposal"]
            keep = (a["g"] >= 2) & (a["two"] == 0)
            if method == "anchored":
                keep |= (extra > 0) & (extra <= 2)
            yield a["zyx"], keep, u, 0, False
            u += keep.shape[1]
    require(u == meta["shape"][1], "Invalid map width")
