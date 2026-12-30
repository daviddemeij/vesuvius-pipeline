"""Read measured, unambiguous sheet coordinates in the original CT frame."""

import json

import numpy as np

from ..io import require, sha


def source_layout(folder, scan):
    """Only infer a missing CT frame for the fingerprinted 846B release."""
    from .. import plan

    spec = json.loads((folder / "layout.json").read_bytes())
    if "volume_zyx" not in spec and "voxel_um" not in spec and scan == plan.B:
        from ..fingerprints import tree
        from ..verify import REFERENCE

        known = json.loads(REFERENCE.read_bytes())["layout"]["."]
        require(
            spec["shape"] == [1804, 101329]
            and spec["chunks"] == [f"map-{x:06d}.npz" for x in range(0, 101329, 2048)]
            and tree(folder, spec["chunks"]) == known,
            "Unrecognized historical surface",
        )
        spec.update(volume_zyx=list(scan.volume), voxel_um=scan.pitch)
    require(
        spec.get("volume_zyx") == list(scan.volume)
        and spec.get("voxel_um") == scan.pitch,
        "Check CT frame",
    )
    return spec


def corrected(folder, spec, *, attributes=False):
    """Sample viewer coordinates with the same interpolator as the tifxyz export."""
    from ..export import DTYPE, project

    h, w = spec["shape"]
    grid = np.zeros((h + 2, w + 2), DTYPE)
    pins = {"layout.json": sha(folder / "layout.json")}
    require(
        spec["pitch_cells"] == 4.0
        and spec["chunks"] == [f"map-{x:06d}.npz" for x in range(0, w, 2048)],
        "Unexpected grid",
    )
    if attributes:
        normals = np.zeros((h, w, 3), "f4")
        flags = np.zeros((h, w, 2), "u1")
    for x, name in zip(range(0, w, 2048), spec["chunks"], strict=True):
        keys = [name, "attachments/" + name, "strain/" + name]
        pins.update({k: sha(folder / k) for k in keys})
        with (
            np.load(folder / name) as a,
            np.load(folder / keys[1]) as b,
            np.load(folder / keys[2]) as d,
        ):
            target = grid[1:-1, x + 1 : x + 1 + min(2048, w - x)]
            if attributes:
                out = flags[:, x : x + target.shape[1]]
                out[..., 0] = a["g"]
                out[..., 1] = a["strict_two"]
            native = a["g"] >= 2
            active = native & (a["two"] == 0)
            tentative = np.isin(b["proposal"], [1, 2])
            require(not (tentative & (~native | active)).any(), "Bad recovery")
            target["status"] = active.astype("u1") + tentative * 2
            target["zyx"] = a["zyx"]
            target["normal"] = a["normal"]
            target["shift"] = d["uv"]
            require(
                not target["shift"][target["status"] == 0].any(), "Warp outside support"
            )
    coords = np.zeros((h, w, 3), "f4")
    solid = grid["status"][1:-1, 1:-1] == 1
    # Tentative positions may support the interpolation exactly as in the
    # exported viewer, but only measured and undisputed centers are scored.
    for i in range(0, h, 4):
        ids = np.nonzero(solid[i : i + 4])
        y, x = ids[0] + i, ids[1]
        if len(y):
            zyx, norm = project(grid, x + 1, y + 1)
            require(np.isfinite(zyx).all(), "Lost a measured center in the projection")
            coords[y, x] = zyx
            if attributes:
                require(np.isfinite(norm).all(), "Invalid projected normals")
                normals[y, x] = norm
    if attributes:
        return coords, solid, pins, normals, flags
    return coords, solid, pins
