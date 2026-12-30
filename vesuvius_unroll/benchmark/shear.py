"""Measure angular distortion on the same supported quads as the regular-area audit."""

import numpy as np
from ..io import require


def measure(p, ok):
    """Absolute departure from a right angle at each of the four corners, in degrees."""
    bins = np.zeros(9001, dtype="i8")
    n = 0

    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)

    for i in range(0, len(p) - 1, 16):
        m = ok[i : i + 17]
        a = p[i : i + 17]
        valid = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
        nw, ne, sw, se = (
            v[valid] for v in (a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:])
        )
        u, v, w, t = ne - se, sw - se, sw - nw, ne - nw
        lengths = [np.sqrt(dot(e, e)) for e in (u, v, w, t)]
        keep = dot(np.cross(u, v), np.cross(w, t)) > 0
        for ell in lengths:
            keep &= (ell > 4) & (ell < 16)
        n += int(keep.sum())
        for j, k in ((0, 1), (2, 3), (0, 3), (1, 2)):
            e = (u, v, w, t)
            cosine = np.abs(dot(e[j], e[k])[keep]) / (
                lengths[j][keep] * lengths[k][keep]
            )
            angles = np.degrees(np.arcsin(np.minimum(cosine, 1.0)))
            bins += np.bincount(np.rint(angles * 100).astype("i4"), minlength=len(bins))
    require(n > 0 and bins.sum() == n * 4, "Missing regular angle samples")
    q = (
        np.searchsorted(np.cumsum(bins), np.ceil(np.array([0.50, 0.95, 0.99]) * n * 4))
        / 100
    )
    return dict(quads=n, median=float(q[0]), p95=float(q[1]), p99=float(q[2]))
