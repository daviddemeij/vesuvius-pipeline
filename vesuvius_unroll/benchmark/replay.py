"""Recompute 1667 geometry from sealed four-grid votes, with no CT, ink or reference input."""

import argparse
import contextlib
import fcntl
import json
import shutil
import time
from pathlib import Path

from ..cli import settings
from ..compact import extract
from ..io import atomic, require, sha

INPUTS = {
    "compact/index.json": "90ae7c7a4a010eeb2c2bc201fd3f1b6b261217b2134f1447e0c5b414d01c9e3d",
    "bands/complete.json": "bcdc160ebd4671683f9049497e7aefad713b46ce47c2e0bd64b94e79df08f351",
    "plan/plan.json": "498dec4db2a7f8bc3291845aab20b446c267967d6ac38d9b295e1cdcf9d4eab5",
    "plan/curve.json": "8bdc05fb74b3950964a96324e55bd45e7feaa79d851a85d7b91e379eacade9d1",
}


def restore(source):
    for name, pin in INPUTS.items():
        require(sha(source / name) == pin, "Unexpected 1667 input " + name)
        if name.startswith("plan/"):
            Path("plan").mkdir(exist_ok=True)
            if Path(name).exists():
                require(
                    sha(name) == pin, "Another plan is already in this work directory"
                )
            else:
                shutil.copyfile(source / name, name)
    Path("bands").mkdir(exist_ok=True)
    Path("capture").mkdir(exist_ok=True)
    extract(source / "compact", INPUTS["compact/index.json"], 4635)
    doc = json.loads((source / "bands/complete.json").read_bytes())
    Path("capture/complete.json").write_text(
        json.dumps(doc["source"], sort_keys=True, separators=(",", ":"))
    )
    atomic("bands/complete.json", doc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Frozen compact, plan and bands directories"
    )
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument(
        "--ordered",
        action="store_true",
        help="Also fit the 1667-specific alternative on exactly the same turns",
    )
    args = parser.parse_args()
    settings()
    source = args.source.resolve(strict=True)
    args.work.mkdir(parents=True, exist_ok=True)
    with contextlib.chdir(args.work), open(".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        restore(source)
        restored = time.monotonic()
        from ..geometry import layout, solve

        if not Path("turns/complete.json").exists():
            solve.run()
        solved = time.monotonic()
        if not Path("layout/layout.json").exists():
            layout.run(
                screen=0.000055,
                intrinsic=False,
                iterations=300,
                cycles=8,
                stiffness=0.003,
                axial=True,
                conflict_cells=8.0,
            )
        report = Path("benchmark.json")
        if not report.exists():
            atomic(
                report,
                dict(
                    source=INPUTS,
                    restore=restored - start,
                    solve=solved - restored,
                    layout=time.monotonic() - solved,
                ),
            )
        if args.ordered and not Path("ordered/layout.json").exists():
            from ..geometry.contact import ordered

            start = time.monotonic()
            ordered()
            atomic("ordered/time.json", dict(seconds=time.monotonic() - start))


if __name__ == "__main__":
    main()
