"""Integrity checks for a fresh PHerc1667 run. No dependency on historical output files."""

import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

from .. import plan
from ..io import atomic, bind_layout, require, sha
from ..models import EMA, WSM, READER

# Nonzero CT windows in the original four-grid inventory, independent of GPU output.
ACTIVE = "b6b5d7e8257fe3df913d9a7cc6366c3817bf89a827fb9f95c6e3bae5887912b6"


def read(p):
    return json.loads(Path(p).read_bytes())


def capture():
    rows = plan.load_rows(Path("plan"), plan.A)
    source = read("capture/complete.json")
    ident = source["identity"]
    require(
        source["run"] == "four-grid-1667"
        and ident["weights"] in (WSM, EMA)
        and ident["grid"] == sha("plan/tiles.npy")
        and ident["end"] == source["tiles"] == len(rows),
        "Incomplete WSM capture or different model",
    )
    active = []
    last = None
    stop = 0
    digest = hashlib.sha256()
    for f in sorted(Path("capture/receipts").glob("*.json")):
        rec = read(f)
        require(
            rec["identity"] == ident
            and rec["previous"] == last
            and rec["start"] == stop < rec["end"],
            "Broken WSM receipt chain",
        )
        for i, h in rec["active"]:
            require(stop <= i < rec["end"] and len(h) == 64, "Invalid WSM receipt")
            active.append(i)
            digest.update(h.encode("ascii"))
        stop = rec["end"]
        last = sha(f)
    require(
        source["receipt"] == last
        and stop == len(rows)
        and len(active) == source["active"] == 45123,
        "Missing WSM batches",
    )
    manifest = "capture/verified/manifest.json"
    require(
        sha(manifest) == source["manifest"]
        and active == read(manifest)["active_ids"]
        and hashlib.sha256(
            json.dumps(active, separators=(",", ":")).encode()
        ).hexdigest()
        == ACTIVE,
        "Nonempty CT set changed",
    )
    return dict(
        candidates=stop,
        active=len(active),
        ap97_digest=digest.hexdigest(),
        weights=ident["weights"],
    )


def linear(path, shape, rec):
    require(
        sha(path) == rec["sha256"] and path.stat().st_size == rec["bytes"],
        "Damaged Reader output",
    )
    with np.load(path, allow_pickle=False) as data:
        a = data["linear"]
        ct = data["ct3"]
        require(
            a.dtype == np.dtype("<f2")
            and a.shape == shape
            and ct.dtype == np.uint8
            and ct.shape == tuple(d // 3 for d in shape),
            "Wrong ink dimensions",
        )
        require(
            np.all((a == -1) | ((a >= 0) & (a <= 1))), "Invalid linear probabilities"
        )
        keep = a >= 0
        n = int(keep.sum())
        require(n == rec["valid"], "Wrong Reader support")
        return n, float(a[keep].sum(dtype="f8"))


def reader():
    from ..ink import mesh

    folder = Path("reader")
    source = folder / "inputs.json"
    ident = read(source)
    finish = read(folder / "complete.json")
    pins = read("layout/inputs.json")
    require(
        ident["weights"] == READER
        and ident["inventory"] == plan.A.inventory
        and ident["map"] == {k: v for k, v in pins.items() if k != "layout.json"}
        and finish["inputs"] == sha(source)
        and len(finish["bands"]) == mesh.NY,
        "Unrelated Reader results",
    )
    keys = plan.input_keys(Path("plan"))
    grid = mesh.read_grid(Path("layout"), pins)
    bands = mesh.plan(grid, {tuple(k): True for k in keys})
    del grid
    count = tiles = 0
    total = 0.0
    for y, parts in enumerate(bands):
        f = folder / mesh.band(y)
        require(sha(f) == finish["bands"][y], "Reader band receipt changed")
        band = read(f)
        expected = parts[0][0].tolist() if parts else []
        require(
            band["y"] == y
            and band["meta"]["inputs"] == finish["inputs"]
            and band["live"] == expected
            and band["tiles"] == len(expected),
            "Missing Reader windows",
        )
        tiles += len(expected)
        for b in range(mesh.NB):
            name = mesh.key(y, b)
            rec = band["files"][name]
            if rec["valid"] == 0:
                require(not (folder / name).exists(), "Unexpected unsupported texture")
                continue
            width = min(mesh.B, mesh.NX - b * mesh.B) * mesh.STEP
            n, p = linear(folder / name, (mesh.STEP, width), rec)
            total += p
            count += n
    require(
        count == finish["valid"] > 0 and tiles == finish["tiles"] > 0,
        "Incomplete ink run",
    )
    return dict(
        bands=mesh.NY,
        windows=tiles,
        pixels=count,
        mean=total / count,
        weights=READER,
        receipt=sha(folder / "complete.json"),
    )


def audit(ink):
    result = capture()
    graph = read("bands/complete.json")
    turn = read("turns/complete.json")
    require(
        graph["plan"] == sha("plan/plan.json")
        and graph["source"] == read("capture/complete.json") == turn["source"]
        and graph["active"] == result["active"]
        and graph["next"] == (plan.A.volume[0] + 1) // 2
        and graph["nodes"] == turn["patches"]
        and graph["edges"] == turn["links"],
        "Unrelated graph or solve",
    )
    result["graph"] = {k: graph[k] for k in ("nodes", "edges", "points")}
    bind_layout()
    layout = read("layout/layout.json")
    ct = read("layout/ct.json")
    export = read("export/complete.json")
    require(
        layout["shape"] == export["shape"]
        and tuple(layout["volume_zyx"]) == plan.A.volume
        and ct["inventory"] == plan.A.inventory
        and ct["level"] == plan.A.level
        and ct["voxel_um"] == plan.A.pitch
        and export["ct"] == sha("export/ct.tif")
        and export["native"] == sha("export/surface-native.zip")
        and export["surface"] == sha("layout/strain/receipt.json"),
        "Different coordinate frame or output",
    )
    image = tifffile.imread("export/ct.tif")
    require(
        list(image.shape) == layout["shape"] and image.dtype == np.uint8,
        "Invalid overview",
    )
    for j, f in enumerate(layout["chunks"]):
        with np.load(Path("layout") / f.replace("map-", "ct-")) as data:
            require(
                np.array_equal(image[::-1, j * 2048 : (j + 1) * 2048], data["ct"]),
                "CT orientation or pixels changed",
            )
    result.update(
        shape=layout["shape"],
        layout=sha("layout/inputs.json"),
        surface=export["native"],
        ct=export["ct"],
    )
    if ink:
        result["reader"] = reader()
    atomic("integrity.json", result)
    print("Validated PHerc1667 run integrity", result)
