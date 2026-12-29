"""Preserve converged slab interiors during the merge."""

import os

import numpy as np

from .solve import SOL, loss


def coordinate(nodes, windows):
    # Align each component to local winding numbers in the previous slab.
    # A weighted median minimizes the L1 discrepancy on a shared interval.
    out = np.zeros(len(nodes), "i4")
    tail = 0
    history = []
    for i, window in enumerate(windows):
        with np.load(window) as d:
            lo, hi = int(d["i0"]), int(d["i1"])
            now = d["turn"]
            groups = d["cc"]
        assert lo <= tail and tail <= hi
        count = tail - lo
        labels = int(groups.max()) + 1
        if count:
            mass = nodes["n"][lo:tail].astype("i8")
            delta = out[lo:tail] - now[:count]
            grp = groups[:count]
            order = np.lexsort((delta, grp))
            seq = grp[order]
            start = np.r_[0, np.flatnonzero(np.diff(seq)) + 1]
            prefix = np.r_[0, mass[order].cumsum()]
            mid = (prefix[start] + prefix[np.r_[start[1:], count]] + 1) // 2
            med = delta[order[np.searchsorted(prefix[1:], mid)]]
            main = np.bincount(grp, weights=mass).argmax()
            offsets = np.full(labels, med[np.searchsorted(seq[start], main)], "i4")
            offsets[seq[start]] = med
            now += offsets[groups]
            gap = abs(delta - offsets[grp])
            history.append(
                [
                    i,
                    count,
                    round(float(np.average(gap == 0, weights=mass)), 4),
                    round(float(np.average(gap, weights=mass)), 3),
                ]
            )
        mid = (tail + lo) // 2
        out[mid:hi] = now[mid - lo :]
        tail = hi
    assert len(out) == tail
    return out, history


def report(sol=SOL, kinds=("slabs", "blocks")):
    e = np.load(sol / "edges.npy", mmap_mode="r")
    v = np.load(sol / "nodes.npy", mmap_mode="r")
    total = e["w"].sum(dtype="f8")
    for kind in kinds:
        y, record = coordinate(v, sorted(sol.glob(kind + "-??.npz")))
        print(kind, int(y.min()), int(y.max()), loss(e, y) / total, record, flush=True)
        np.save(sol / (kind + "-aligned.npy"), y)


if __name__ == "__main__":
    report()


def contract_once(v, e, y, period, shift, max_steps=48, theta=None):
    """Contract satisfied links within one spatial grid. Start at the current solution.

    Repeatedly move whole connected pieces. All links between pieces contribute,
    including links crossing spatial cell boundaries. No new origins are fitted.
    """
    import time

    from .solve import forest, lib, ptr, unit

    t = time.monotonic()
    cell = np.zeros(len(y), "i4")
    for axis in range(3):
        q = np.floor((v["zyx"][:, axis] + shift) / period).astype("i4")
        assert q.max() < 512 and q.min() >= 0
        cell = cell * 512 + q
    same = np.empty(len(e), "?")
    mass = 0.0
    for i in range(0, len(e), 1500000):
        batch = e[i : i + 1500000]
        a, b = batch["a"], batch["b"]
        same[i : i + len(batch)] = (cell[a] == cell[b]) & (y[b] - y[a] == batch["k"])
        if theta is not None:
            # Let neighboring layers move separately. Their crossing links
            # still contribute to the cost, just as in the unfrozen solve.
            same[i : i + len(batch)] &= batch["k"] == np.rint(theta[a] - theta[b])
        mass += batch["w"].sum(dtype="f8")
    n, g, _ = forest(len(v), e, same)
    del cell, same
    tmp = e.copy()
    # Contract with y itself as the integer offset. The initial solution
    # on the coarse graph is therefore exactly zero at every vertex.
    m = lib.contract(len(e), ptr(tmp), ptr(g), ptr(y))
    small = tmp[:m].copy()
    del tmp
    delta = np.zeros(n, "i4")
    before = loss(e, y)
    frozen = before - loss(small, delta)
    print(
        "grid",
        period,
        shift,
        n,
        m,
        round(before / mass, 7),
        round(time.monotonic() - t, 1),
        flush=True,
    )
    fast = False
    if os.getenv("WINDING_ALIGNED") == "fast" and m:
        from .hub_cut import solve_contracted
        from .winding_cut import CutError

        try:
            delta, attempts = solve_contracted(n, small, max_steps, mass)
            fast = True
        except CutError as exc:
            print("retrying contracted solve with PyMaxflow", exc, flush=True)
    if not fast:
        for it in range(max_steps):
            gain, up = unit(delta, small, split=8192)
            if gain <= 0:
                break
            delta += up
            if it % 10 == 9:
                print(
                    "move",
                    it + 1,
                    round(gain / 1024 / mass, 8),
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
            if gain / 1024 / mass < 0.000002:
                break
        attempts = it + 1
    candidate = y + delta[g]
    after = loss(e, candidate)
    report = dict(
        tangential=theta is not None,
        period=period,
        shift=shift,
        nodes=int(n),
        edges=int(m),
        moves=attempts,
        changed=int((delta[g] != int(np.median(delta[g]))).sum()),
        before=float(before / mass),
        after=float(after / mass),
        coarse_loss=float((frozen + loss(small, delta)) / mass),
        seconds=round(time.monotonic() - t, 1),
    )
    if fast:
        report["solver"] = "dynamic-outside"
    print("result", report, flush=True)
    if after < before:
        y[:] = candidate
    return report


def improve(sol=SOL, schedule=((256, 0), (160, 80), (96, 0), (80, 40), (56, 12))):
    from ..io import atomic

    e = np.load(sol / "edges.npy", mmap_mode="r")
    v = np.load(sol / "nodes.npy", mmap_mode="r")
    y = np.load(sol / "slabs-aligned.npy")
    reports = []
    for j, (period, shift) in enumerate(schedule):
        report = contract_once(v, e, y, period, shift)
        reports.append(report)
        np.save(sol / f"piece-{j}.npy", y)
        atomic(sol / "piece.json", reports)
    return y
