"""Small and durable checkpoints for stage boundaries."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(data):
    return (
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )


def atomic(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as out:
        out.write(encode(data))
    os.replace(out.name, p)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bind_layout(*, persist=True):
    """Tie an existing CT/Reader workspace to its exact map and corrections."""
    from .plan import layout_shape

    folder = Path("layout")
    h, w = layout_shape()
    spec = json.loads((folder / "layout.json").read_bytes())
    require(
        spec["shape"] == [h, w] and spec["pitch_cells"] == 4.0,
        "Unexpected release grid",
    )
    require(
        spec["chunks"] == [f"map-{x:06d}.npz" for x in range(0, w, 2048)],
        "Incomplete geometry",
    )
    inputs = {
        str(Path(part) / name): sha(folder / part / name)
        for name in spec["chunks"]
        for part in ("", "attachments", "strain")
    }
    inputs["layout.json"] = sha(folder / "layout.json")
    if "regrid" in spec:
        info = spec["regrid"]
        require(
            sha(folder / "deformation.npz") == info["field"]
            and sha(folder / "parent.json") == info["parent"]
            and info["maps"] == {k: inputs[k] for k in spec["chunks"]},
            "Resampled geometry changed",
        )
    recovery = json.loads((folder / "attachments/receipt.json").read_bytes())
    warp = json.loads((folder / "strain/receipt.json").read_bytes())
    require(
        warp["unroll"] == recovery["geometry"] == inputs["layout.json"]
        and warp["mask"] == sha(folder / "attachments/receipt.json"),
        "Unrelated geometry corrections",
    )
    for sub, receipt in (("attachments", recovery), ("strain", warp)):
        for name in spec["chunks"]:
            require(
                receipt["files"][name] == inputs[sub + "/" + name],
                f"Stale {sub}/{name}",
            )
    path = folder / "inputs.json"
    if path.exists():
        require(
            json.loads(path.read_bytes()) == inputs,
            "Layout changed. Use a fresh workspace.",
        )
    elif persist:
        atomic(path, inputs)
    return inputs
