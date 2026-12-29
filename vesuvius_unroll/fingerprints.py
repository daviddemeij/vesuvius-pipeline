"""Lossless array checks independent of ZIP dates, compression and NPY header layout."""

import hashlib
from pathlib import Path

import numpy as np

from .io import encode


def arrays(data):
    h = hashlib.sha256()
    for name in sorted(data):
        a = np.ascontiguousarray(data[name])
        h.update(encode([name, a.dtype.str, a.shape]))
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def packet(path):
    with np.load(path, allow_pickle=False) as data:
        return arrays(data)


def raw(path):
    return hashlib.sha256(np.load(path, allow_pickle=False, mmap_mode="r")).hexdigest()


def tree(root, names):
    return arrays(
        {
            n: np.frombuffer(bytes.fromhex(packet(Path(root) / n)), dtype="u1")
            for n in names
        }
    )
