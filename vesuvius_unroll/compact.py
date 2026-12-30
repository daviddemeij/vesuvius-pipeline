"""Read the pinned 846B and 1667 compact WSM graphs. No remote storage client needed."""

import hashlib
import json
import os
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


def members(packet, z, height):
    header, body = packet.split(b"\n", 1)
    contents = json.loads(header)
    expected = member_names(z, height)
    require(set(contents) == set(expected), "Unexpected graph members")
    pos = 0
    for name in expected:
        count, pin = contents[name]
        require(0 <= count <= len(body) - pos, "Bad packet length")
        data = body[pos : pos + count]
        pos += count
        if z >= 0:
            data = blosc.decompress(data)
            start, n, e, p = map(int, np.frombuffer(data, dtype="<i8", count=4))
            require(
                min(start, n, e, p) >= 0 and len(data) == 32 + 16 * (n + e + p),
                "Invalid plane",
            )
        require(hashlib.sha256(data).hexdigest() == pin, name)
        yield name, data, pin
    require(len(body) == pos, "Trailing bytes")


def unpack(packet, z, height, reuse):
    for name, data, pin in members(packet, z, height):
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


def packets(folder, index_hash, *, graphs_only=False):
    index = (folder / "index.json").read_bytes()
    require(hashlib.sha256(index).hexdigest() == index_hash, "Unexpected compact index")
    entries = json.loads(index)
    for name, (z, size, digest) in sorted(entries.items()):
        if graphs_only and z < 0:
            continue
        packet = (folder / name).read_bytes()
        require(
            len(packet) == size and hashlib.sha256(packet).hexdigest() == digest, name
        )
        yield z, packet


def extract(folder, index_hash, height, *, reuse=False):
    # Install the completion markers only after all the planes have been checked.
    for z, packet in packets(folder, index_hash):
        unpack(packet, z, height, reuse)
    require(
        len(list(Path("bands").glob("b*.bin"))) == (height + 15) // 16,
        "Incomplete graph",
    )


HEIGHT = 6963
TOTALS = (20265585, 81251709, 286296807)


def headers(root):
    """Return size hints for preallocation only. Recheck every decoded header at use."""
    meta = json.loads((root / "packed.json").read_bytes())
    require(
        meta["index"] == INDEX846 and not any(root.glob("b?????.bin")),
        "Ambiguous or unexpected packed graph",
    )
    sizes = np.array(meta["headers"], dtype="<i8")
    require(
        sizes.shape == ((HEIGHT + 15) // 16, 4)
        and sizes.min() >= 0
        and sizes.max() < 2**31
        and tuple(sizes[:, 1:].sum(0)) == TOTALS
        and np.array_equal(sizes[:, 0], np.cumsum(sizes[:, 1]) - sizes[:, 1]),
        "Invalid packed plane sizes",
    )
    return sizes


def planes(root):
    """Stream verified planes without writing an expanded copy of the graph."""
    meta = json.loads((root / "packed.json").read_bytes())
    counts = headers(root)
    folder = root / meta["packets"]
    j = 0
    for z, packet in packets(folder, INDEX846, graphs_only=True):
        for name, data, pin in members(packet, z, HEIGHT):
            require(
                j < len(counts)
                and name == f"bands/b{16 * j:05d}.bin"
                and np.array_equal(np.frombuffer(data, "<i8", 4), counts[j]),
                "Plane changed",
            )
            j += 1
            yield data, pin
    require(j == len(counts), "Incomplete graph")


def link846(folder, reuse):
    root = Path("bands")
    require(
        not root.exists()
        and not Path("capture").exists()
        and not Path("early").exists(),
        "Choose a fresh workspace for direct packet replay",
    )
    sizes = []
    for z, packet in packets(folder, INDEX846):
        if z == -1:
            atomic(
                root / "packed.json",
                dict(
                    index=INDEX846, packets=os.path.relpath(folder, root), headers=sizes
                ),
            )
            headers(root)
            unpack(packet, z, HEIGHT, reuse)
            return
        for name, data, _ in members(packet, z, HEIGHT):
            require(
                name == f"bands/b{len(sizes) * 16:05d}.bin", "Unexpected plane order"
            )
            sizes.append(np.frombuffer(data, "<i8", 4).tolist())
    raise ValueError("Missing completion packet")


def restore846(source, reuse=False, *, read_packets=False):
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
    if read_packets:
        link846(source, reuse)
    else:
        require(
            not Path("bands/packed.json").exists(), "Already using direct packet replay"
        )
        extract(source, INDEX846, HEIGHT, reuse=reuse)
    atomic(
        "logs/graph-input.json",
        dict(index=INDEX846, saved_slabs=reuse, read_packets=read_packets),
    )
