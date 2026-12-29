"""Read the pinned 846B and 1667 compact WSM graphs. No remote storage client needed."""

import hashlib
import json
from pathlib import Path

import numpy as np
from numcodecs import blosc

from .io import atomic, require, sha

INDEX846 = "4df530fe588d6c7c768c05945a3252720c0807057d74159e08241b515af45882"


def member_names(z, height):
    if z == -1:
        return ["bands/complete.json", "capture/complete.json"] + [
            f"{prefix}early/slabs-{i:02d}.npz"
            for prefix in ("", "triple/")
            for i in range(23)
        ]
    require(0 <= z < height and z % 160 == 0, "Invalid plane window")
    return [f"bands/b{p:05d}.bin" for p in range(z, min(height, z + 160), 16)]


def unpack(packet, z, height, reuse):
    header, body = packet.split(b"\n", 1)
    contents = json.loads(header)
    expected = member_names(z, height)
    require(set(contents) == set(expected), "Unexpected graph members")
    pos = 0
    for name in expected:
        count, pin = contents[name]
        data = body[pos : pos + count]
        pos += count
        if z >= 0:
            data = blosc.decompress(data)
            _, n, e, p = np.frombuffer(data, dtype="<i8", count=4)
            require(len(data) == 32 + 16 * (n + e + p), "Invalid plane")
        require(hashlib.sha256(data).hexdigest() == pin, name)
        if name.startswith("triple/") or (not reuse and name.startswith("early/")):
            continue
        file = Path(name)
        if file.exists():
            require(sha(file) == pin, "Refusing to overwrite " + name)
        else:
            file.parent.mkdir(exist_ok=True, parents=True)
            tmp = file.with_suffix(".partial")
            tmp.write_bytes(data)
            tmp.replace(file)
    require(len(body) == pos, "Trailing bytes")


def extract(folder, index_hash, height, *, reuse=False):
    index = folder / "index.json"
    require(sha(index) == index_hash, "Unexpected compact index")
    entries = json.loads(index.read_bytes())
    # Install the completion markers only after all the planes have been checked.
    for name, (z, size, digest) in sorted(entries.items()):
        packet = (folder / name).read_bytes()
        require(
            len(packet) == size and hashlib.sha256(packet).hexdigest() == digest, name
        )
        unpack(packet, z, height, reuse)
    require(
        len(list(Path("bands").glob("b*.bin"))) == (height + 15) // 16,
        "Incomplete graph",
    )


def restore846(source, reuse=False):
    from .plan import prepare

    require(
        not any(
            Path(p).exists()
            for p in [
                "capture/receipts",
                "bands/progress.json",
                "turns",
                "candidate",
                "layout",
                "reader",
            ]
        ),
        "Choose an empty workspace for a historical graph",
    )
    prepare()
    extract(source, INDEX846, 6963, reuse=reuse)
    atomic("logs/graph-input.json", dict(index=INDEX846, saved_slabs=reuse))
