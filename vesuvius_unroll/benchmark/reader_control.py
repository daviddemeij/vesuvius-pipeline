"""Re-ink preselected patches from a prior layout without consulting new ink."""

import json
from pathlib import Path
import numpy as np

from .. import plan
from ..io import require, sha, atomic
from ..models import READER


def select(dest):
    """Call in the older workspace with attachments and strain already frozen."""
    from ..ink import mesh
    from ..io import bind_layout

    bind_layout()
    folder = Path("layout")
    pins = json.loads((folder / "inputs.json").read_bytes())
    grid = mesh.read_grid(folder, pins)
    # Restrict to dense historical interiors. Sample systematically in row order.
    origins = []
    for y in range(mesh.NY):
        for x in range(mesh.NX):
            j, i = y * mesh.T, x * mesh.T
            if (grid["g"][j + 13 : j + 37, i + 13 : i + 37] > 0).mean() >= 0.95:
                origins.append((y, x))
    require(len(origins) >= 96, "Insufficient support")
    ids = np.asarray(origins)[np.linspace(0, len(origins) - 1, 96, dtype=int)]
    data = np.stack([grid[j : j + 50, i : i + 50] for j, i in (ids * mesh.T)])
    old = json.loads((folder / "layout.json").read_bytes())
    np.savez_compressed(
        dest,
        tiles=ids,
        patches=data,
        uv0=old["uv0"],
        identity=sha(folder / "inputs.json"),
        eligible=len(origins),
    )


def predict(patches, source, weights, out):
    import torch
    from ..ink.infer import setup, Cache, predict as run
    from ..ink.network import load_reader
    from ..ink import mesh

    require(
        sha(weights) == READER and plan.current() == plan.A, "Unexpected model or scan"
    )
    plan.input_keys(source, plan.A)
    inv = {
        tuple(map(int, k.split("/"))): v
        for k, v in json.loads((source / "ct.json").read_bytes()).items()
    }
    with np.load(patches, allow_pickle=False) as data:
        a = data["patches"]
        require(a.dtype == mesh.PACK and a.shape == (96, 50, 50), "Unexpected patches")
    groups = a.reshape(16, 6, 50, 50)
    scan = mesh.planner()
    have = np.zeros(mesh.GRID, "u1")
    have[tuple(np.array(list(inv)).T)] = 1
    required = []
    for batch in groups:
        bits = np.zeros_like(have)
        for patch in batch:
            mask = np.zeros_like(have)
            scan(50, 50, patch.ctypes.data, mask.ctypes.data)
            bits |= mask
        required.append(np.flatnonzero((bits & have).ravel()))
    cache = Cache(inv, required, max(map(len, required)) + 4)
    kernel = setup()
    net = load_reader(weights).half().eval()
    result = []
    with torch.inference_mode():
        for j, (batch, keys) in enumerate(zip(groups, required, strict=True)):
            cache.begin(j, set(keys))
            raw = run(net, kernel, cache.device(keys), batch, "native-fp16")
            # This 192-square core has no contributions from neighboring windows.
            center = raw[:, 96:288, 96:288, :]
            result.append(
                np.where(center[..., 2] > 0, center[..., 0], -1).astype("<f2")
            )
            cache.end(j, keys)
    cache.finish()
    np.savez_compressed(
        out, linear=np.concatenate(result), weights=READER, patches=sha(patches)
    )
    print("control", sha(out), flush=True)


def compare(patches, prior, dest):
    """Call in the fresh workspace, after completion of the full ink run."""
    from ..ink import mesh

    with np.load(patches) as a, np.load(prior) as b:
        require(
            str(b["patches"]) == sha(patches) and str(b["weights"]) == READER,
            "Unrelated Reader control",
        )
        xy = a["tiles"]
        ref = b["linear"].astype("f8")
        control = str(a["identity"])
        uv0 = a["uv0"]
        eligible = int(a["eligible"])
    spec = json.loads(Path("layout/layout.json").read_bytes())
    require(np.array_equal(uv0, spec["uv0"]), "Unregistered UV origin")
    target = np.full_like(ref, -1)
    for y, block in set((int(y), int(x // mesh.B)) for y, x in xy):
        file = Path("reader") / mesh.key(y, block)
        if file.exists():
            with np.load(file) as data:
                band = data["linear"]
            for i, (r, c) in enumerate(xy):
                if r == y and c // mesh.B == block:
                    s = int(c % mesh.B) * mesh.STEP
                    if s + 288 <= band.shape[1]:
                        target[i] = band[:, s : s + 288][96:288, 96:288]
    m = (ref >= 0) & (target >= 0)
    x, y = ref[m], target[m]
    require(len(x) > 0, "No joint Reader support")
    stats = dict(
        historical_layout=control,
        patches=sha(patches),
        weights=READER,
        old_surface_reinference=sha(prior),
        current=sha("reader/complete.json"),
        eligible_windows=eligible,
        sampled=len(xy),
        joint_windows=int(m.any(axis=(1, 2)).sum()),
        joint=len(x),
        reference_valid=int((ref >= 0).sum()),
        current_valid=int((target >= 0).sum()),
        support_iou=float(m.sum() / ((ref >= 0) | (target >= 0)).sum()),
        mae=float(np.abs(x - y).mean()),
        p95_abs=float(np.percentile(np.abs(x - y), 95)),
        pearson=float(np.corrcoef(x, y)[0, 1]),
        mean_reference=float(x.mean()),
        mean_current=float(y.mean()),
    )
    atomic(dest, stats)
    print(stats)
