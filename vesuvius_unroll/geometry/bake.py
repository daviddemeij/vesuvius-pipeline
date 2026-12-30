"""Create a separate, resampled layout for CT rendering and optional Reader.

Run inside the frozen parent workspace. All recovered data are derived from
the parent geometry alone. The field is stored separately so the inverse can
be replayed, and each map stripe contains its nearest source index.
"""

from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import asdict
import hashlib
from pathlib import Path
import tempfile
import time

import numpy as np

from .. import plan
from ..io import atomic, bind_layout, require, sha
from . import regrid
from .measured import corrected, source_layout


def pack(q, valid, ids, normals, flags, volume):
    """Quantize one stripe to the existing export and Reader format."""
    require(
        q.shape == (*valid.shape, 3) == normals.shape
        and ids.shape == valid.shape
        and valid.dtype == bool
        and normals.dtype == np.int8
        and ids.dtype == np.int32
        and flags.dtype == np.uint8
        and flags.ndim == 3
        and flags.shape[2] == 2,
        "Bad output arrays",
    )
    index = ids[valid]
    require(
        (ids[~valid] == -1).all()
        and (index >= 0).all()
        and (index < flags.shape[0] * flags.shape[1]).all(),
        "Bad parent ID",
    )
    tags = flags.reshape(-1, 2)[index]
    require(np.isin(tags[:, 0], [2, 3]).all(), "Invalid source grade")
    centers = q[valid]
    enc = np.rint((centers - 0.5) * 4)
    require(
        np.isfinite(enc).all()
        and (enc >= 0).all()
        and (enc < 65535).all()
        and (centers >= 0).all()
        and (centers < volume).all()
        and (enc * 0.25 + 0.5 < volume).all(),
        "Sample outside CT or encoding range",
    )
    length = np.linalg.norm(normals[valid].astype("f4"), axis=1)
    require((np.abs(length - 127) < 1).all(), "Invalid outward normal")
    pos = np.full(q.shape, 65535, "<u2")
    pos[valid] = enc.astype("<u2")
    attrs = np.zeros((*valid.shape, 2), "u1")
    attrs[valid] = tags
    return dict(
        zyx=pos,
        normal=normals,
        g=attrs[..., 0],
        strict_two=attrs[..., 1],
        two=np.zeros(valid.shape, "u1"),
        source_id=ids,
    )


def write_layout(folder, spec, pins, config, field, passes, shape, output, flags):
    folder.mkdir()
    attach, strain = [folder / p for p in ("attachments", "strain")]
    attach.mkdir()
    strain.mkdir()
    atomic(folder / "parent.json", pins)
    q, valid, ids, origin, normals = output
    np.savez_compressed(
        folder / "deformation.npz",
        forward_uv=field,
        origin_yx=origin,
        step=config.step,
        input_shape=shape,
    )
    maps, proposals, warps = {}, {}, {}
    hist = np.zeros(4, "i8")
    seen = np.zeros(flags.shape[:2], bool).ravel()

    def stripe(x):
        name = f"map-{x:06d}.npz"
        cut = np.s_[:, x : x + 2048]
        block = pack(
            q[cut], valid[cut], ids[cut], normals[cut], flags, plan.current().volume
        )
        m = valid[cut]
        np.savez_compressed(folder / name, **block)
        np.savez_compressed(attach / name, proposal=np.zeros(m.shape, "u1"))
        np.savez_compressed(strain / name, uv=np.zeros((*m.shape, 2), "i1"))
        return (
            name,
            sha(folder / name),
            sha(attach / name),
            sha(strain / name),
            np.bincount(block["g"].ravel(), minlength=4),
        )

    cuts = range(0, valid.shape[1], 2048)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for x, (name, map_hash, proposal_hash, warp_hash, counts) in zip(
            cuts, pool.map(stripe, cuts), strict=True
        ):
            maps[name] = map_hash
            proposals[name] = proposal_hash
            warps[name] = warp_hash
            hist += counts
            cut = np.s_[:, x : x + 2048]
            seen[ids[cut][valid[cut]]] = True
    info = dict(
        format="surface-regrid-v1",
        lattice=plan.lattice().version,
        settings=asdict(config),
        guard_passes=passes,
        kernel=sha(regrid.SOURCE),
        wrapper=sha(Path(__file__)),
        parent=sha(folder / "parent.json"),
        field=sha(folder / "deformation.npz"),
        maps=maps,
        origin_yx=origin,
        parent_shape=shape,
        input_sites=pins["observations"],
        distinct_origins=int(seen.sum()),
        resampled_sites=int(valid.sum()),
        inverse_sha256=hashlib.sha256(ids).hexdigest(),
        float_zyx_sha256=hashlib.sha256(q).hexdigest(),
        normal_sha256=hashlib.sha256(normals).hexdigest(),
    )
    meta = {k: spec[k] for k in ("volume_zyx", "voxel_um", "pitch_cells", "order")}
    meta.update(
        shape=valid.shape,
        chunks=list(maps),
        regrid=info,
        grades=hist.tolist(),
        grade="Nearest observed grade at each resampled site. Zero means missing.",
    )
    atomic(folder / "layout.json", meta)
    digest = sha(folder / "layout.json")
    atomic(
        attach / "receipt.json",
        dict(
            geometry=digest,
            files=proposals,
            method="No new attachment. Parent viewer corrections already applied.",
        ),
    )
    atomic(
        strain / "receipt.json",
        dict(
            unroll=digest,
            mask=sha(attach / "receipt.json"),
            files=warps,
            method="Zero shift after inverse resampling.",
        ),
    )
    return info


def bake():
    """Install the final surface atomically. The parent stays available for verification."""
    start = time.perf_counter()
    config = regrid.Fit()
    dest = Path.cwd() / "surface"
    require(not dest.exists() and not dest.is_symlink(), "Surface already exists")
    folder = Path("layout")
    spec = source_layout(folder, plan.current())
    require(
        "regrid" not in spec and tuple(spec["shape"]) == plan.layout_shape(),
        "Expected an original layout in the selected scan",
    )
    plan.load_rows(Path("plan"))
    parent = bind_layout(persist=False)
    p, m, files, normals, flags = corrected(folder, spec, attributes=True)
    require(parent == files, "Parent changed during read")
    pins = dict(
        layout=files,
        plan=sha("plan/plan.json"),
        observations=int(m.sum()),
        attachments=sha(folder / "attachments/receipt.json"),
        strain=sha(folder / "strain/receipt.json"),
    )
    m = np.ascontiguousarray(m)
    loaded = time.perf_counter()
    p = regrid.fair(p, m, after=False, config=config)
    field, passes = regrid.fit(p, m, config)
    stats = {}
    output = regrid.sample(p, m, field, config.step, normals=normals, diagnostics=stats)
    print("Normal checks", stats, flush=True)
    del p, normals
    output = (
        regrid.fair(output[0], output[1], after=True, config=config, diagnostics=stats),
        *output[1:],
    )
    sampled = time.perf_counter()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "result"
        path.mkdir()
        plan.prepare(path / "plan")
        require(sha(path / "plan/plan.json") == pins["plan"], "Unrelated schedule")
        info = write_layout(
            path / "layout", spec, pins, config, field, passes, m.shape, output, flags
        )
        with contextlib.chdir(path):
            bind_layout()
        require(
            bind_layout(persist=False) == parent
            and sha("plan/plan.json") == pins["plan"]
            and sha(folder / "attachments/receipt.json") == pins["attachments"]
            and sha(folder / "strain/receipt.json") == pins["strain"],
            "Parent changed during refit",
        )
        elapsed = time.perf_counter()
        summary = dict(
            normal_checks=stats,
            scroll=plan.scroll(),
            layout=sha(path / "layout/inputs.json"),
            seconds=dict(
                load=loaded - start,
                fit_and_sample=sampled - loaded,
                pack_and_verify=elapsed - sampled,
            ),
            regrid=info,
        )
        atomic(path / "regrid.json", summary)
        require(not dest.exists(), "Destination already exists")
        path.rename(dest)
    print(
        summary["scroll"],
        info["resampled_sites"],
        info["distinct_origins"],
        summary["seconds"],
        flush=True,
    )


if __name__ == "__main__":
    bake()
