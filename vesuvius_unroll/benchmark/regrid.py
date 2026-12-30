"""Support and provenance checks for resampled surfaces."""

import hashlib

import numpy as np

from ..io import require


def identity(a):
    return hashlib.sha256(a).hexdigest()


def occupancy(source_mask, ids):
    """Count distinct nearest measured origins separately from output pixels."""
    seen = np.zeros(source_mask.size, "?")
    for start in range(0, len(ids), 32):
        block = ids[start : start + 32]
        key = block[block >= 0]
        require((key < source_mask.size).all(), "Bad origin")
        seen[key] = True
    require(not (seen & ~source_mask.ravel()).any(), "Unmeasured origin")
    return int(seen.sum())


def supported_runs(p, ids, mask, steps=48):
    """Audit resampled runs against the original measured support.

    Require a path of measured source cells for each regular output edge.
    Trace nearest cells on the segment between endpoint IDs. A diagonal
    step must have at least one measured four-connected route. Conservatively
    reject jumps longer than eight cells on either axis. This diagnostic
    tests mask continuity, not whether an edge stays on the same winding.
    """
    out = {}
    source = mask.ravel()
    width = mask.shape[1]
    for axis, name in [(1, "along"), (0, "down")]:
        stops = 0
        total = count = 0
        points = np.swapaxes(p, axis, 1)
        grid = np.swapaxes(ids, axis, 1)
        rows = max(1, 1500000 // grid.shape[1])
        for i in range(0, len(grid), rows):
            block = grid[i : i + rows]
            d = np.diff(points[i : i + rows], axis=1)
            d2 = np.einsum("ijk,ijk->ij", d, d)
            a, b = block[:, :-1], block[:, 1:]
            good = (a >= 0) & (b >= 0) & (d2 > 16) & (d2 < 256)

            def windows():
                sums = np.pad(np.cumsum(good, axis=1, dtype="i4"), ((0, 0), (1, 0)))
                return int((sums[:, steps:] - sums[:, :-steps] == steps).sum())

            total += windows()
            delta = np.abs(a - b)
            # Directly adjacent source cells are already measured.
            check = (
                good
                & (delta != 0)
                & (delta != width)
                & ((delta != 1) | (a // width != b // width))
            )
            u, v = a[check], b[check]
            dy, dx = v // width - u // width, v % width - u % width
            length = np.maximum(abs(dy), abs(dx))
            keep = length <= 8
            prev = u
            for step in range(1, min(8, int(length.max(initial=0))) + 1):
                t = np.minimum(step, length)
                pos = (
                    u
                    + ((dy * t + length // 2) // length) * width
                    + (dx * t + length // 2) // length
                )
                keep &= source[pos] & (
                    source[prev // width * width + pos % width]
                    | source[pos // width * width + prev % width]
                )
                prev = pos
            stops += int((~keep).sum())
            good[check] = keep
            count += windows()
        out[name] = dict(regular=total, supported=count, rejected_edges=stops)
    return out
