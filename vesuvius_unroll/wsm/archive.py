"""Villa AP97 data encoded with the production Blosc settings."""

import os
import struct
from pathlib import Path

import numpy as np
from numcodecs import Blosc

_SPILL_CODEC = {"cname": "zstd", "clevel": 1, "shuffle": 1}
_PHASE_TILE_MAGIC = b"AP97"


def compress_bytes(a, codec, itemsize=1):
    return Blosc(**codec).encode(np.ascontiguousarray(a))


def _save_phase_tile(
    path: Path,
    phi_96: np.ndarray,
    band_96: np.ndarray,
    fg_96: np.ndarray,
) -> None:
    """Write compact zstd-compressed 96^3 phase/band/fg tile atomically (15-bit per-tile range -> <5e-4 wrap err)."""
    p32 = np.ascontiguousarray(phi_96, dtype=np.float32)
    p_mean = float(p32.mean())
    p_span = max(float(np.abs(p32 - p_mean).max()), 1e-3)
    inv_scale = p_span / 32760.0
    q16 = np.clip(np.rint((p32 - p_mean) / inv_scale), -32760, 32760).astype(np.int16)
    bu8 = np.ascontiguousarray(band_96, dtype=np.uint8)
    fu8 = np.ascontiguousarray(fg_96, dtype=np.uint8)
    d, h, w = (int(v) for v in p32.shape)
    c_p = compress_bytes(q16, _SPILL_CODEC, itemsize=2)
    c_b = compress_bytes(bu8, _SPILL_CODEC, itemsize=1)
    c_f = compress_bytes(fu8, _SPILL_CODEC, itemsize=1)
    hdr = struct.pack(
        "<4sIIIffQQQ",
        _PHASE_TILE_MAGIC,
        d,
        h,
        w,
        p_mean,
        inv_scale,
        len(c_p),
        len(c_b),
        len(c_f),
    )
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(c_p)
        f.write(c_b)
        f.write(c_f)
    os.replace(tmp, path)
