"""One ordered four-grid pass. AP97 is the only field the winding solver consumes."""

import json
import os
import shutil
import subprocess
import time
from collections import deque, namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numcodecs import blosc

from .. import ct, plan
from ..io import atomic, require, sha
from ..models import EMA, WSM
from .archive import _save_phase_tile

Spec = namedtuple("Spec", "idx origin_zyx valid_shape_zyx")
ROOT = Path("capture")


def profile(backend, device):
    """Keep the original batch on CPU and native BF16 GPUs. T4 has FP16 tensor cores."""
    if device == "cpu":
        return 4, "fp32"
    import torch

    major, minor = torch.cuda.get_device_capability()
    if (major, minor) == (7, 5) and "T4" in torch.cuda.get_device_name().split():
        require(backend in ("auto", "graph", "eager"), "Unsupported T4 backend")
        return 2, "fp16"
    require(major >= 8 and torch.cuda.is_bf16_supported(), "WSM requires BF16 or T4")
    return 4, "bf16"


def predictor(weights, backend, device, first):
    import torch

    from .kernels.graph import Replay, projections
    from .vendor import model as atlas
    from .vendor.checkpoint import load_atlas_checkpoint

    torch.set_num_threads(1)
    gpu = device == "cuda"
    batch_size, precision = profile(backend, device)
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    if gpu:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    net, meta = load_atlas_checkpoint(weights, torch.device(device))
    require(
        net.ct_norm == "zscore_nonzero" and net.pooled_phasor_grid,
        "Expected WSM v3 EMA",
    )
    if not gpu:
        from .vendor.low_memory import enable_low_memory

        enable_low_memory(net, self_check=False)

    def eager(batch):
        x = torch.from_numpy(batch).to(device)
        with torch.no_grad(), torch.autocast(device, dtype=dtype, enabled=gpu):
            out = net(x[:, None])
        return {
            k: v.cpu().numpy() for k, v in projections((x > 0).float(), out).items()
        }

    info = dict(
        torch=str(torch.__version__),
        model=meta,
        device=torch.cuda.get_device_name() if gpu else "cpu",
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        engine="eager",
        precision=precision,
        batch_size=batch_size,
    )
    if not gpu or backend == "eager" or len(first) != batch_size:
        if not gpu:
            info["engine"] = "low_memory"

            def one_at_a_time(batch):
                outputs = [eager(x[None]) for x in batch]
                return {k: np.concatenate([a[k] for a in outputs]) for k in outputs[0]}

            return one_at_a_time, info
        return eager, info
    reference = eager(first)

    @torch.no_grad()
    def capture(name):
        if name in ("sm89", "sm80"):
            require(
                name == "sm%d%d" % torch.cuda.get_device_capability(),
                "GPU backend mismatch",
            )
            from .kernels.wsm2 import capture as fast

            graph = fast(net, atlas, first)
            graph.audit_lut(first)
        else:
            graph = Replay(net, atlas, first, dtype=dtype)
        got = graph(first)
        for k in reference:
            require(
                got[k].tobytes() == reference[k].tobytes(),
                f"Graph calibration mismatch in {k}",
            )
        return graph

    engines = (
        [backend]
        if backend != "auto"
        else (
            ["sm%d%d" % torch.cuda.get_device_capability(), "graph"]
            if torch.cuda.get_device_capability() in ((8, 0), (8, 9))
            and str(torch.__version__) == "2.5.1+cu124"
            else ["graph"]
        )
    )
    for name in engines:
        try:
            graph = capture(name)
            info.update(
                engine=name,
                calibrated_against="same-device eager",
                calibration_tiles=len(first),
            )
            return lambda x: graph(x) if len(x) == batch_size else eager(x), info
        except (
            ValueError,
            RuntimeError,
            ImportError,
            OSError,
            subprocess.CalledProcessError,
        ) as err:
            if backend != "auto":
                raise
            print(f"Skipping {name}: {err}", flush=True)
    return eager, info


def read_batches(rows, etags, start, end, workers, batch_size=4):
    specs = [
        Spec(i, tuple(r[3:6]), tuple(r[6:9]))
        for i, r in enumerate(rows[start:end].tolist(), start)
    ]
    yield from ct.groups(
        ct.read_tiles(specs, etags, workers=workers, ahead=160), batch=batch_size
    )


def threaded(batches):
    """Overlap downloading, decoding and filling the next CPU batch with CUDA execution."""
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(next, batches, None)
        while (item := future.result()) is not None:
            future = pool.submit(next, batches, None)
            yield item


def write(i, field, band, fg):
    require(fg.any() and np.isfinite(field).all(), "Invalid phase")
    path = ROOT / f"tiles/t{i:07d}.bin"
    _save_phase_tile(path, field, band, fg)
    return i, sha(path)


def resume(identity, rows):
    done = 0
    active = []
    previous = None
    retired = 0
    if Path("bands/progress.json").exists():
        retired = json.loads(Path("bands/progress.json").read_bytes())["next"]
    receipts = ROOT / "receipts"
    receipts.mkdir(exist_ok=True)
    for f in sorted(receipts.glob("*.json")):
        doc = json.loads(f.read_bytes())
        require(
            doc["identity"] == identity
            and doc["start"] == done
            and doc["previous"] == previous,
            "Checkpoint order, weights or scan changed",
        )
        for i, h in doc["active"]:
            path = ROOT / f"tiles/t{i:07d}.bin"
            if not (rows[i, 3] // 2 + 96 <= retired and not path.exists()):
                require(sha(path) == h, f"Field mismatch {i}")
            active.append(i)
        done = doc["end"]
        previous = sha(f)
    return done, active, previous


def run(weights, backend="auto", device="cuda", limit=None, workers=24, rolling=False):
    blosc.set_nthreads(1)
    rows = plan.prepare()
    digest = sha(weights)
    require(digest in (WSM, EMA), "Unknown WSM checkpoint")
    etags = json.loads(Path("plan/ct.json").read_bytes())
    (ROOT / "tiles").mkdir(parents=True, exist_ok=True)
    (ROOT / "verified").mkdir(exist_ok=True)
    end = len(rows) if limit is None else limit
    require(0 < end <= len(rows), "Invalid tile count")
    identity = dict(
        weights=digest,
        grid=sha("plan/tiles.npy"),
        device=device,
        backend=backend,
        end=end,
        format="AP97-v1",
    )
    start, active, previous = resume(identity, rows)
    if (ROOT / "complete.json").exists():
        require(
            json.loads((ROOT / "complete.json").read_bytes())["receipt"] == previous
            and start == end,
            "Invalid final receipt",
        )
        return
    tick = time.monotonic()
    cursor = start
    ready = []
    net = None
    info = {}
    pending = deque()

    def commit():
        nonlocal start, previous, ready
        while pending:
            ready.append(pending.popleft().result())
        record = ROOT / f"receipts/{start:07d}.json"
        atomic(
            record,
            dict(
                identity=identity,
                start=start,
                end=cursor,
                active=ready,
                previous=previous,
                runtime=info,
            ),
        )
        previous = sha(record)
        active.extend(i for i, _ in ready)
        progress = dict(
            last=cursor - 1,
            done=cursor,
            active=len(active),
            elapsed=round(time.monotonic() - tick, 2),
            free_gb=round(shutil.disk_usage(ROOT).free / 1e9, 1),
        )
        atomic(ROOT / "progress.json", progress)
        print("WSM", progress, flush=True)
        start = cursor
        ready = []

    with ThreadPoolExecutor(5) as pool:
        batch_size, _ = profile(backend, device)
        batches = read_batches(rows, etags, start, end, workers, batch_size)
        for spans, batch in threaded(batches):
            if batch is not None:
                if net is None:
                    net, info = predictor(weights, backend, device, batch)
                    print("Predictor", info, flush=True)
                pred = net(batch)
                j = 0
            for sp, occupied in spans:
                require(cursor == sp.idx, "Changed tile order")
                if occupied:
                    while len(pending) >= 16:
                        ready.append(pending.popleft().result())
                    pending.append(
                        pool.submit(
                            write,
                            cursor,
                            pred["phi_96"][j],
                            pred["band_96_u8"][j],
                            pred["fg_96"][j],
                        )
                    )
                    j += 1
                cursor += 1
            if cursor - start >= 512 or cursor == end:
                commit()
                if rolling and cursor < end:
                    while True:
                        p = Path("bands/progress.json")
                        z = json.loads(p.read_bytes())["next"] if p.exists() else 0
                        if rows[cursor - 1, 3] // 2 < z + 384:
                            break
                        time.sleep(2)
                require(
                    shutil.disk_usage(ROOT).free > 6 * 2**30, "Not enough scratch space"
                )
    require(cursor == end, "Incomplete capture")
    if end == len(rows):
        require(
            len(active) == (45123 if plan.current() == plan.A else 262343),
            "Different nonempty CT count",
        )
    atomic(ROOT / "verified/manifest.json", dict(active_ids=active))
    atomic(
        ROOT / "complete.json",
        dict(
            run=plan.run_id(),
            identity=identity,
            receipt=previous,
            tiles=end,
            active=len(active),
            manifest=sha(ROOT / "verified/manifest.json"),
        ),
    )
