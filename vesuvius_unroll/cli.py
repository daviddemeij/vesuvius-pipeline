"""Stage runner. Each output directory is one isolated, resumable reconstruction."""

import argparse
import contextlib
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import plan
from .io import atomic, require, sha
from .verify import STAGES


def children(commands):
    jobs = {}
    try:
        for name, cmd in commands.items():
            f = Path("logs") / (name + ".log")
            with f.open("ab") as log:
                jobs[name] = subprocess.Popen(
                    [sys.executable, "-u", "-m", *cmd],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        while jobs:
            for name, p in list(jobs.items()):
                if p.poll() is None:
                    continue
                if p.returncode:
                    raise RuntimeError(
                        f"{name} exited with {p.returncode}, see logs/{name}.log"
                    )
                del jobs[name]
            if jobs:
                # Return immediately when the only child is finished.
                if len(jobs) == 1:
                    next(iter(jobs.values())).wait()
                else:
                    time.sleep(0.1)
    finally:
        for p in jobs.values():
            if p.poll() is None:
                p.terminate()
        for p in jobs.values():
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def settings():
    for k in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLOSC_NTHREADS",
    ):
        os.environ[k] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", str(min(5, os.cpu_count() or 1)))
    os.environ.pop("ROLLING_FIELDS", None)
    os.environ.update(
        WINDING_ALIGNED="fast", WINDING_CROSS="1", PYTHONDONTWRITEBYTECODE="1"
    )
    if not __debug__:
        raise RuntimeError("The pipeline requires Python assertions enabled.")


def capture(args):
    from .wsm.predict import run

    run(args.wsm, args.backend, args.device, args.limit, args.workers, rolling=False)


def graph(args, predict=False):
    from .plan import prepare

    rows = prepare()
    if not predict:
        meta = json.loads(Path("capture/complete.json").read_bytes())
        require(
            meta["tiles"] == len(rows),
            "A limited pilot cannot be unrolled as a whole scan",
        )
    if predict and Path("capture/complete.json").exists():
        rec = json.loads(Path("capture/complete.json").read_bytes())
        require(
            rec.get("tiles") == len(rows) and rec.get("run") == plan.run_id(),
            "Start a fresh workspace for a different capture",
        )
    # Compile shared C++ libraries once before launching slab workers.
    from .geometry import solve  # noqa: F401

    tasks = {}
    if predict:
        os.environ["ROLLING_FIELDS"] = "1"
        tasks["predict"] = [
            "vesuvius_unroll.wsm.worker",
            str(args.wsm),
            args.backend,
            args.device,
            str(args.workers),
        ]
    if not Path("bands/complete.json").exists():
        tasks["build"] = ["vesuvius_unroll.geometry.build"]
    for i in range(0 if Path("bands/packed.json").exists() else args.slab_workers):
        tasks[f"slab-{i}"] = [
            "vesuvius_unroll.geometry.early",
            str(i),
            str(args.slab_workers),
        ]
    children(tasks)
    require(
        json.loads(Path("bands/complete.json").read_bytes())["source"]
        == json.loads(Path("capture/complete.json").read_bytes()),
        "Wrong prediction run",
    )


def execute(args):
    cmd = args.command
    if cmd == "restore":
        from .compact import restore846

        restore846(args.compact, args.reuse_slabs, read_packets=args.read_packets)
        return
    if cmd == "plan":
        from .plan import prepare

        print(len(prepare()), sha("plan/tiles.npy"))
        return
    if cmd == "predict":
        capture(args)
        return
    if cmd in ("run", "stream", "build"):
        graph(args, cmd != "build")
        if cmd != "run":
            return
    if cmd in ("run", "solve", "unroll"):
        if not Path("bands/complete.json").exists():
            graph(args)
        from .plan import prepare

        prepare()
        meta = json.loads(Path("bands/complete.json").read_bytes())
        require(
            meta["plan"] == sha("plan/plan.json")
            and meta["source"]
            == json.loads(Path("capture/complete.json").read_bytes()),
            "Wrong graph or capture",
        )
        if Path("turns/complete.json").exists():
            path = Path("turns/slabs.json")
            modes = (
                {
                    "dynamic" if row.get("solver") in (None, "bk") else row["solver"]
                    for row in json.loads(path.read_bytes())
                    if row.get("solver") != "empty"
                }
                if path.exists()
                else {"dynamic"}
            )
            require(
                modes <= {os.environ["WINDING_METHOD"]},
                "Different slab solver. Choose a new work directory to change solves.",
            )
        else:
            children({"solve": ["vesuvius_unroll.geometry.solve"]})
        if cmd == "solve":
            return
    if cmd in ("run", "unroll", "flatten"):
        from .plan import prepare

        prepare()
        meta = json.loads(Path("turns/complete.json").read_bytes())
        require(
            meta["source"]
            == json.loads(Path("bands/complete.json").read_bytes())["source"],
            "Different graph for these turns",
        )
        from .geometry import attach, layout, strain

        if not Path("layout/layout.json").exists():
            if plan.current() == plan.A:
                from .geometry.contact import ordered

                ordered(Path("layout"), fit=args.layout_fit)
            else:
                relax = args.layout_fit == "ldlt-relaxed"
                layout.run(
                    screen=0.000002 if relax else 0.000055,
                    intrinsic=False,
                    iterations=300,
                    cycles=10 if relax else 8,
                    stiffness=0.00035 if relax else 0.003,
                    axial=True,
                    conflict_cells=8.0,
                    direct=args.layout_fit != "release",
                    trace=relax,
                    stretch=plan.CALIBRATION_846 if relax else None,
                )
        from .geometry.contact import check_fit

        check_fit(json.loads(Path("layout/layout.json").read_bytes()), args.layout_fit)
        if not Path("layout/attachments/receipt.json").exists():
            attach.run(".")
        if not Path("layout/strain/receipt.json").exists():
            strain.run()
        if not args.legacy:
            # The projection and Reader modules capture the current layout size
            # on import. Bake separately so rendering always sees the final grid.
            if not SURFACE.exists():
                children({"surface": ["vesuvius_unroll.geometry.bake"]})
            if cmd != "run":
                from .benchmark.audit1667 import validate_surface

                validate_surface(SURFACE)
    if cmd in ("render", "ink", "run"):
        plan.prepare()
        if not args.legacy:
            from .benchmark.audit1667 import validate_surface

            validate_surface(SURFACE)
        with contextlib.chdir("." if args.legacy else SURFACE):
            render(args)
    if cmd == "verify":
        if args.stage or (args.legacy and plan.current() == plan.B):
            from .verify import verify

            verify(args.stage, args.ink)
        else:
            from .benchmark.audit1667 import audit

            audit(args.ink, surface=None if args.legacy else SURFACE)


def render(args):
    cmd = args.command
    if args.legacy:
        from .io import bind_layout

        bind_layout()
    if cmd in ("render", "run"):
        from .export import export
        from .geometry.texture import sample, validate_ct

        if not Path("layout/ct.json").exists():
            sample()
        if not args.legacy:
            validate_ct()
        export()
    if cmd == "ink" or (cmd == "run" and args.ink):
        from .ink.runner import run

        run(args.reader, args.batch)


SURFACE = Path("surface")
PROFILE = Path("pipeline.json")


def configure(args):
    """Select the measured four-grid recipe once, under the workspace lock."""
    spec = Path("layout/layout.json")
    layout = json.loads(spec.read_bytes()) if spec.exists() else {}
    require(
        "regrid" not in layout, "Pass the parent workspace to --work, above surface/"
    )
    saved = json.loads(PROFILE.read_bytes()) if PROFILE.is_file() else None
    if saved is not None:
        require(
            not args.legacy or saved["legacy"], "Choose a fresh workspace for --legacy"
        )
        args.legacy = saved["legacy"]
    elif spec.exists():
        # Workspaces made before profiles were introduced used the original layout.
        args.legacy = args.legacy or layout.get("metric_solver") != "ldlt"
    elif Path("turns/complete.json").exists():
        # Previous public solves predate the full-cut warm start.
        args.legacy = True

    fit = "ldlt-traced" if plan.current() == plan.A else "ldlt-relaxed"
    args.layout_fit = "release" if args.legacy else fit
    graph = Path("logs/graph-input.json")
    require(
        not graph.exists() or args.command not in ("run", "stream", "predict"),
        "Restored graph. Continue with unroll, render and ink, or start a fresh workspace for WSM.",
    )
    require(
        args.legacy or args.stage not in ("flatten", "render", "ink"),
        "These stage fingerprints are for the legacy 846B layout. Use verify without --stage for a fresh run.",
    )
    reuse = args.reuse_slabs or (
        graph.is_file() and json.loads(graph.read_bytes())["saved_slabs"]
    )
    args.slab_solver = "dynamic" if args.legacy or reuse else "coarse"
    if saved is not None:
        args.slab_solver = saved["slab_solver"]
        require(args.slab_solver in ("dynamic", "coarse"), "Invalid slab solver")
        require(
            not reuse or args.slab_solver == "dynamic",
            "Choose a fresh workspace to reuse archived slabs.",
        )
    if args.solve_workers is None:
        cap = 8 if plan.current() == plan.A else 5
        args.solve_workers = min(cap, os.cpu_count() or 1)
    os.environ["WINDING_METHOD"] = args.slab_solver
    os.environ["WINDING_SLAB_WORKERS"] = str(args.solve_workers)
    recipe = dict(
        version=1,
        scroll=plan.scroll(),
        legacy=args.legacy,
        slab_solver=args.slab_solver,
        layout_fit=args.layout_fit,
        surface="native" if args.legacy else "symmetric",
    )
    if saved is not None:
        require(saved == recipe, "Workspace belongs to another scan or recipe")
    if args.command in ("run", "unroll", "flatten") and not args.legacy:
        from .geometry.layout import native

        native(direct=True)
    if (
        saved is None
        and (
            args.legacy
            or args.command
            in ("restore", "stream", "build", "solve", "unroll", "flatten", "run")
        )
        and args.command not in ("verify", "ink", "render")
    ):
        atomic(PROFILE, recipe)


def main():
    settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "models",
            "restore",
            "plan",
            "predict",
            "stream",
            "build",
            "solve",
            "flatten",
            "unroll",
            "render",
            "ink",
            "run",
            "verify",
        ],
    )
    parser.add_argument("--scroll", default="PHerc0846B", choices=list(plan.SCROLLS))
    parser.add_argument(
        "--solve-workers",
        type=int,
        help="Parallel CPU solves. Defaults to at most 8 on 1667 and 5 on 846B.",
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Use the original solver and layout for a historical replay.",
    )
    parser.add_argument("--work", type=Path)
    parser.add_argument(
        "--compact",
        type=Path,
        help="Directory of 846B compact graph packets for restore",
    )
    parser.add_argument(
        "--reuse-slabs",
        action="store_true",
        help="Restore 23 verified historical slab solutions too",
    )
    parser.add_argument(
        "--ct",
        type=Path,
        help="Local directory of raw Zarr chunks at the selected level. Default: verified public S3 stream",
    )
    parser.add_argument(
        "--read-packets",
        action="store_true",
        help="Restore without expanding the 846B packets. Keep the packet directory in place.",
    )
    parser.add_argument("--wsm", type=Path, default=Path("models/wsm_v3.pt"))
    parser.add_argument("--reader", type=Path, default=Path("models/reader-v5.pt"))
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--backend", choices=["auto", "eager", "graph", "sm89", "sm80"], default="auto"
    )
    parser.add_argument(
        "--limit", type=int, help="Only for predict. Limit scheduled tiles for a pilot."
    )
    parser.add_argument("--ink", action="store_true")
    parser.add_argument(
        "--batch",
        type=int,
        choices=range(1, 9),
        help="Override historical Reader settings with a fixed native FP16 batch",
    )
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--slab-workers", type=int, choices=range(4), default=1)
    parser.add_argument(
        "--stage",
        choices=STAGES,
        help="Verify only this boundary, without asserting earlier stages ran.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        help="Cache verified CT chunks on disk for reuse across stages",
    )
    args = parser.parse_args()
    args.work = args.work or Path("runs") / args.scroll
    os.environ["VESUVIUS_SCROLL"] = args.scroll
    if args.solve_workers is not None and args.solve_workers < 1:
        parser.error("--solve-workers must be positive")
    if args.scroll == "PHerc1667":
        if args.command == "restore" or args.stage:
            parser.error(
                "restore and stage-specific release verification are for 846B only."
            )
        args.batch = args.batch or 6
    if args.cache:
        if args.ct:
            parser.error("Choose either --cache or --ct")
        os.environ["VESUVIUS_CACHE"] = str(args.cache.resolve() / args.scroll)
    if args.limit is not None and args.command != "predict":
        parser.error("--limit only applies to predict")
    if args.stage and args.command != "verify":
        parser.error("--stage is only for verify")
    if args.ink and args.command not in ("run", "verify", "models"):
        parser.error("--ink is only for run, verify or models")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.command == "restore" and not args.compact:
        parser.error("restore requires --compact")
    if args.command != "restore" and (
        args.compact or args.reuse_slabs or args.read_packets
    ):
        parser.error(
            "--compact, --read-packets and --reuse-slabs only apply to restore"
        )
    if args.compact:
        args.compact = args.compact.resolve(strict=True)
    if args.ct:
        os.environ["VESUVIUS_CT"] = str(args.ct.resolve(strict=True))
    args.wsm, args.reader = args.wsm.resolve(), args.reader.resolve()
    if args.command == "models":
        from .models import ATLAS, INK, READER, WSM, install

        install(args.wsm, ATLAS, WSM)
        if args.ink:
            install(args.reader, INK, READER)
        return
    if args.command in ("predict", "stream", "run") and not args.wsm.is_file():
        parser.error("WSM weights missing")
    if (
        args.command == "ink" or (args.ink and args.command == "run")
    ) and not args.reader.is_file():
        parser.error("Reader weights missing")
    args.work.mkdir(exist_ok=True, parents=True)
    with contextlib.chdir(args.work), open(".lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another process owns this workspace")
        Path("logs").mkdir(exist_ok=True)
        configure(args)
        started = time.monotonic()
        execute(args)
        atomic(
            Path("logs") / (args.command + ".json"),
            dict(
                seconds=time.monotonic() - started,
                command=args.command,
                python=sys.version.split()[0],
                threads=int(os.environ["OMP_NUM_THREADS"]),
                solve_workers=args.solve_workers,
                slab_solver=args.slab_solver,
                layout_fit=args.layout_fit,
                surface="native" if args.legacy else "symmetric",
            ),
        )
        print(
            "completed", args.command, round(time.monotonic() - started, 2), flush=True
        )


if __name__ == "__main__":
    main()
