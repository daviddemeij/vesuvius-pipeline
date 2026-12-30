"""Strict, stage-specific comparison with the frozen 846B release and production graph."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import tifffile

from . import plan
from .fingerprints import arrays, packet, raw, tree
from .io import atomic, require, sha

REFERENCE = Path(__file__).with_name("scans") / "reference.json"
STAGES = ("plan", "predict", "build", "solve", "flatten", "render", "ink")


def read(path):
    return json.loads(Path(path).read_bytes())


def roll(hashes):
    return hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()


def verify(stage=None, ink=False):
    """--stage checks only that boundary. Otherwise require every upstream stage."""
    target = stage or ("ink" if ink else "render")
    stages = [stage] if stage else STAGES[: STAGES.index(target) + 1]
    ref = read(REFERENCE)
    report = Path("logs") / ("verify-" + (stage or "full") + ".json")
    report.unlink(missing_ok=True)
    results = {}
    failures = []

    def check(name, got, wanted):
        results[name] = got
        if got != wanted:
            failures.append(name)
            print("DIFFERENT", name, flush=True)

    for s in stages:
        if s == "plan":
            rows = plan.load_rows(Path("plan"))
            check("schedule", len(rows), 299136)
            check("plan", sha("plan/plan.json"), sha(REFERENCE.with_name("plan.json")))
        elif s == "predict":
            from .wsm.predict import EMA, WSM, resume

            c = read("capture/complete.json")
            ident = c.get("identity", {})
            require(
                ident.get("weights") in (WSM, EMA)
                and ident.get("grid") == sha("plan/tiles.npy"),
                "Missing fresh WSM provenance",
            )
            end, active, previous = resume(ident, plan.load_rows(Path("plan")))
            check("candidates", end, 299136)
            check("nonempty", len(active), 262343)
            active_hash = hashlib.sha256(
                json.dumps(active, separators=(",", ":")).encode()
            ).hexdigest()
            check(
                "active IDs",
                active_hash,
                "8f13eb7096287c526c8738d0d2ac86d944c405cf300bec0fa6b1bf658b045e65",
            )
            hashes = (
                h
                for f in sorted(Path("capture/receipts").glob("*.json"))
                for i, h in read(f)["active"]
            )
            check(
                "AP97 payloads",
                roll(hashes),
                "3a47afb93532fb9355682a06fe57d95d63cc192affaa36f383461fc8613d7164",
            )
            check("active_count", c["active"], len(active))
            check("tiles", c["tiles"], end)
            check("chain", previous, c["receipt"])
            path = "capture/verified/manifest.json"
            check("manifest", sha(path), c["manifest"])
            require(
                active == read(path)["active_ids"] and sorted(set(active)) == active,
                "Different active set",
            )
        elif s == "build":
            bands = read("bands/complete.json")
            require(
                bands["source"] == read("capture/complete.json"),
                "Capture identity changed",
            )
            check("graph plan", bands["plan"], sha("plan/plan.json"))
            for k, v in dict(
                nodes=20265585, edges=81251709, points=286296807, active=262343
            ).items():
                check(k, bands[k], v)
            root = Path("bands")
            if (root / "packed.json").exists():
                from .compact import planes

                digests = [pin for _, pin in planes(root)]
            else:
                digests = [sha(f) for f in sorted(root.glob("b?????.bin"))]
            check("planes", len(digests), 436)
            check("graph", roll(digests), ref["bands"])
        elif s == "solve":
            meta = read("turns/complete.json")
            check("main_range", meta["main_range"], [30, 111])
            for name, digest in ref["solver"].items():
                check(name, raw(name), digest)
        elif s == "flatten":
            layout = Path("layout")
            spec = read(layout / "layout.json")
            check("layout/shape", spec["shape"], [1804, 101329])
            names = [f"map-{x:06d}.npz" for x in range(0, 101329, 2048)]
            check("layout/chunks", spec["chunks"], names)
            for part, digest in ref["layout"].items():
                check("layout/" + part, tree(layout / part, names), digest)
        elif s == "render":
            files = [f"ct-{x:06d}.npz" for x in range(0, 101329, 2048)]
            check("ct", tree("layout", files), ref["ct"])
            export = Path("export")
            with tifffile.TiffFile(export / "ct.tif") as t:
                ct = t.asarray()
                check("ct_shape", list(ct.shape), [1804, 101329])
                for i, name in enumerate(files):
                    with np.load(Path("layout") / name) as z:
                        require(
                            np.array_equal(
                                z["ct"][::-1], ct[:, 2048 * i : 2048 * (i + 1)]
                            ),
                            f"CT mismatch {name}",
                        )
                del ct
            with zipfile.ZipFile(export / "surface-native.zip") as a:
                check(
                    "surface",
                    roll(packet(io.BytesIO(a.read(n))) for n in sorted(a.namelist())),
                    ref["native"],
                )
            for name, digest in ref["strips"].items():
                check(name, arrays({"image": tifffile.imread(export / name)}), digest)
        elif s == "ink":
            from .ink.mesh import NB, band, key
            from .ink.runner import READER

            root = Path("reader")
            info = read(root / "complete.json")
            require(
                sha(root / "inputs.json") == info["inputs"]
                and read(root / "inputs.json")["weights"] == READER,
                "Unknown Reader inputs",
            )
            check("Reader windows", info["tiles"], 91592)
            check("Reader support", info["valid"], 4988803345)
            check("Reader bands", len(info["bands"]), 51)
            for i, expected in enumerate(ref["reader"]):
                name = band(i)
                d = read(root / name)
                check(name, sha(root / name), info["bands"][i])
                require(
                    d["y"] == i and d["meta"]["inputs"] == info["inputs"], "Stale band"
                )
                files = d["files"]
                actual = roll(
                    sha(root / key(i, j)) if files[key(i, j)]["valid"] else "-"
                    for j in range(NB)
                )
                check(name + " payload", actual, expected["payload"])
                check(
                    name + " support",
                    sum(f["valid"] for f in files.values()),
                    expected["valid"],
                )
                check(name + " windows", d["tiles"], expected["tiles"])
        print("checked", s, "cumulative differences", len(failures), flush=True)
    atomic(
        report,
        dict(
            stages=stages,
            reference=sha(REFERENCE),
            results=results,
            differences=failures,
        ),
    )
    require(not failures, f"{len(failures)} differences. See {report}")
    return results
