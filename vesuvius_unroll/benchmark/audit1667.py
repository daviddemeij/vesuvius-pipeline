"""Check fresh runs on both scans independently of historical output fingerprints."""

from contextlib import chdir
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

from .. import plan
from ..io import atomic, bind_layout, require, sha
from ..models import EMA, WSM, READER


def validate_surface(surface):
    """Match the installed symmetric surface to the current parent without changing either."""
    from ..geometry.measured import source_layout
    from ..geometry.regrid import Fit

    surface = Path(surface)
    require(surface.is_dir() and not surface.is_symlink(), "Missing or linked surface")
    plan.load_rows(Path("plan"))
    parent = source_layout(Path("layout"), plan.current())
    require("regrid" not in parent, "Expected original parent layout")
    pins = bind_layout(persist=False)
    schedule = sha("plan/plan.json")
    attachments = sha("layout/attachments/receipt.json")
    strain = sha("layout/strain/receipt.json")
    with chdir(surface):
        plan.load_rows(Path("plan"))
        bind_layout(persist=False)
        prior = read("layout/parent.json")
        receipt = read("regrid.json")
        spec = read("layout/layout.json").get("regrid")
        require(
            prior["layout"] == pins
            and prior["plan"] == schedule == sha("plan/plan.json")
            and prior["attachments"] == attachments
            and prior["strain"] == strain,
            "Surface belongs to a different parent",
        )
        require(
            spec is not None
            and spec == receipt["regrid"]
            and spec["settings"] == asdict(Fit())
            and spec["parent_shape"] == parent["shape"]
            and spec["input_sites"] == prior["observations"]
            and receipt["scroll"] == plan.scroll()
            and receipt["layout"] == sha("layout/inputs.json"),
            "Missing or different symmetric surface",
        )
    return receipt


def read(p):
    return json.loads(Path(p).read_bytes())


def capture():
    require(
        not Path("logs/graph-input.json").exists()
        and any(Path("capture/receipts").glob("*.json")),
        "Fresh WSM receipts required. A restored graph cannot verify a fresh run.",
    )
    rows = plan.load_rows(Path("plan"))
    source = read("capture/complete.json")
    ident = source.get("identity", {})
    require(
        source.get("run") == plan.run_id()
        and ident.get("format") == "AP97-v1"
        and ident["weights"] in (WSM, EMA)
        and ident["grid"] == sha("plan/tiles.npy")
        and ident["end"] == source["tiles"] == len(rows),
        "Incomplete WSM capture or different model",
    )
    # Streaming retires phase fields once the corresponding graph is durable.
    # Check every payload that remains in a non-streaming or resumed workspace.
    folder = Path("capture/tiles")
    retained = {path.name for path in folder.glob("t*.bin")}
    active = []
    last = None
    stop = 0
    digest = hashlib.sha256()
    for f in sorted(Path("capture/receipts").glob("*.json")):
        rec = read(f)
        require(
            rec["identity"] == ident
            and rec["previous"] == last
            and rec["start"] == stop < rec["end"] <= len(rows),
            "Broken WSM receipt chain",
        )
        for i, h in rec["active"]:
            require(
                type(i) is int
                and stop <= i < rec["end"]
                and (not active or i > active[-1])
                and len(h) == 64
                and len(bytes.fromhex(h)) == 32,
                "Invalid WSM receipt",
            )
            name = f"t{i:07d}.bin"
            if name in retained:
                require(sha(folder / name) == h, f"Damaged WSM field {name}")
                retained.remove(name)
            active.append(i)
            digest.update(h.encode("ascii"))
        stop = rec["end"]
        last = sha(f)
    require(not retained, "Unexpected WSM fields")
    require(
        source["receipt"] == last
        and stop == len(rows)
        and len(active) == source["active"],
        "Missing WSM batches",
    )
    manifest = "capture/verified/manifest.json"
    require(
        sha(manifest) == source["manifest"] and active == read(manifest)["active_ids"],
        "Nonempty CT set changed",
    )
    plan.verify_active(active)
    if plan.current() == plan.B:
        # The exact nonempty set is a property of the CT, independent of WSM precision.
        require(
            hashlib.sha256(
                json.dumps(active, separators=(",", ":")).encode()
            ).hexdigest()
            == "8f13eb7096287c526c8738d0d2ac86d944c405cf300bec0fa6b1bf658b045e65",
            "Nonempty 846B CT set changed",
        )
    return dict(
        run=source["run"],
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
        and ident["inventory"] == plan.current().inventory
        and ident["map"] == {k: v for k, v in pins.items() if k != "layout.json"}
        and finish["inputs"] == sha(source)
        and (mesh.H, mesh.W) == plan.layout_shape()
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
            and band["tiles"] == len(expected)
            and set(band["files"]) == {mesh.key(y, b) for b in range(mesh.NB)},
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


def graph_summary(active):
    graph = read("bands/complete.json")
    turn = read("turns/complete.json")
    shape = [(n + 1) // 2 for n in plan.current().volume]
    require(
        graph["plan"] == sha("plan/plan.json")
        and graph["source"] == read("capture/complete.json") == turn["source"]
        and graph["active"] == active
        and graph["shape"] == shape
        and graph["next"] == shape[0]
        and graph["nodes"] == turn["patches"]
        and graph["edges"] == turn["links"],
        "Unrelated graph or solve",
    )
    # Fresh graphs have one 32-byte header and three 16-byte record arrays per plane.
    totals = [0, 0, 0]
    for z in range(0, shape[0], 16):
        path = Path(f"bands/b{z:05d}.bin")
        base, *counts = np.fromfile(path, dtype="<i8", count=4).tolist()
        require(
            base == totals[0]
            and len(counts) == 3
            and min(counts) >= 0
            and path.stat().st_size == 32 + 16 * sum(counts),
            f"Invalid graph plane {path}",
        )
        totals = [a + b for a, b in zip(totals, counts, strict=True)]
    names = ("nodes", "edges", "points")
    require(totals == [graph[k] for k in names] and min(totals) > 0, "Incomplete graph")
    y = np.load("turns/turn.npy", mmap_mode="r")
    grade = np.load("turns/grade.npy", mmap_mode="r")
    require(
        y.shape == grade.shape == (totals[0],)
        and y.dtype == np.int32
        and grade.dtype == np.uint8
        and np.count_nonzero(grade) == turn["main_patches"] > 0
        and np.count_nonzero(grade == 3) == turn["trusted_patches"]
        and np.count_nonzero(grade == 2)
        == turn["main_patches"] - turn["trusted_patches"],
        "Incomplete turn solution",
    )
    main = y[grade > 0]
    require([main.min(), main.max()] == turn["main_range"], "Different turn range")
    return dict(zip(names, totals, strict=True))


def check_strips(export, *, require_hashes):
    """New exports pin each axis, metadata and quality mask. Old exports only list extents."""
    width = export["shape"][1]
    starts = range(0, width - 1, 4096)
    require(len(export["strips"]) == len(starts), "Incomplete TifXYZ export")
    for x, strip in zip(starts, export["strips"], strict=True):
        require(
            strip["u"] == x and strip["cols"] == min(4097, width - x),
            "Wrong TifXYZ strip bounds",
        )
        if not require_hashes and "files" not in strip:
            continue
        name = f"{plan.scroll()}-u{x:06d}.tifxyz"
        files = {f"{name}/{a}.tif" for a in "xyz"}
        files.update((f"{name}/meta.json", f"{name}.flags.tif"))
        require(set(strip.get("files", {})) == files, "Missing TifXYZ checksums")
        for path in files:
            require(
                sha(Path("export") / path) == strip["files"][path],
                f"Damaged TifXYZ output {path}",
            )


def rendered():
    scan = plan.current()
    layout = read("layout/layout.json")
    if "regrid" in layout:
        from ..geometry.texture import validate_ct

        validate_ct()
    ct = read("layout/ct.json")
    export = read("export/complete.json")
    files = [f.replace("map-", "ct-") for f in layout["chunks"]]
    require(
        layout["shape"] == export["shape"]
        and tuple(layout["volume_zyx"]) == scan.volume
        and layout["voxel_um"] == scan.pitch
        and ct["inventory"] == scan.inventory
        and ct["level"] == scan.level
        and ct["voxel_um"] == scan.pitch
        and ct["files"] == files
        and export["ct"] == sha("export/ct.tif")
        and export["native"] == sha("export/surface-native.zip")
        and export["surface"] == sha("layout/strain/receipt.json"),
        "Different coordinate frame or output",
    )
    check_strips(export, require_hashes="regrid" in layout)
    image = tifffile.imread("export/ct.tif")
    require(
        list(image.shape) == layout["shape"] and image.dtype == np.uint8,
        "Invalid overview",
    )
    for j, f in enumerate(files):
        with np.load(Path("layout") / f) as data:
            require(
                np.array_equal(image[::-1, j * 2048 : (j + 1) * 2048], data["ct"]),
                "CT orientation or pixels changed",
            )
    return dict(
        shape=layout["shape"],
        layout=sha("layout/inputs.json"),
        surface=export["native"],
        ct=export["ct"],
    )


def audit(ink, *, surface=None):
    """Start at the original run root. Render and Reader may live in a derived workspace."""
    report = Path("integrity.json")
    report.unlink(missing_ok=True)
    result = capture()
    result["graph"] = graph_summary(result["active"])
    if surface is None:
        bind_layout()
    else:
        validate_surface(surface)
        result["regrid"] = sha(Path(surface) / "regrid.json")
    with chdir(surface or "."):
        result.update(rendered())
        if ink:
            result["reader"] = reader()
    atomic(report, result)
    print("Validated", plan.scroll(), "run integrity", result)
    return result
