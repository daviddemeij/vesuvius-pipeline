"""Reopen local changes around broken links after the multiscale merge.

A single shared outside variable pins all unselected sites relative to each
other. All links incident to the free sites, including the boundary, count.
Use only when a global fine solve would take too much memory or time.
"""

import time

import numpy as np


def residual_region(y, edges, depth):
    active = np.zeros(len(y), "?")
    blocks = range(0, len(edges), 1500000)
    for i in blocks:
        e = edges[i : i + 1500000]
        a, b = e["a"], e["b"]
        failed = y[b] - y[a] != e["k"]
        active[a[failed]] = True
        active[b[failed]] = True
    for _ in range(depth):
        updated = active.copy()
        for i in blocks:
            e = edges[i : i + 1500000]
            a, b = e["a"], e["b"]
            updated[b[active[a]]] = True
            updated[a[active[b]]] = True
        active = updated
    ids = np.cumsum(active, dtype="i4")
    ids[~active] = 0
    count = 0
    for i in blocks:
        e = edges[i : i + 1500000]
        count += np.count_nonzero(active[e["a"]] | active[e["b"]])
    graph = np.empty(count, edges.dtype)
    at = 0
    for i in blocks:
        e = edges[i : i + 1500000]
        es = e[active[e["a"]] | active[e["b"]]]
        a, b = es["a"], es["b"]
        es["k"] += y[a] - y[b]
        es["a"] = ids[a]
        es["b"] = ids[b]
        graph[at : at + len(es)] = es
        at += len(es)
    assert at == count
    return graph, ids


def relax(y, edges, radii=(0, 1, 3), limit=12, *, dynamic=False):
    from .solve import loss, unit

    # Boolean indexing of a read-only memmap can propagate the read-only
    # flag to a copy in NumPy 1.x. Only the newly selected links are edited.
    edges = np.asarray(edges)
    reports = []
    for depth in radii:
        t = time.monotonic()
        graph, ids = residual_region(y, edges, depth)
        if not len(graph):
            break
        d = np.zeros(int(ids.max()) + 1, "i4")
        initial = loss(graph, d)
        steps = None
        if dynamic:
            import warnings

            from .hub_cut import solve_local
            from .winding_cut import CutError

            try:
                d, steps = solve_local(len(d), graph, limit)
            except CutError as exc:
                warnings.warn(
                    f"Dynamic refinement failed ({exc}), retrying with PyMaxflow",
                    RuntimeWarning,
                    stacklevel=2,
                )
        fast = steps is not None
        if not fast:
            steps = []
            for _ in range(limit):
                gain, mask = unit(d, graph, split=1024)
                if gain == 0:
                    break
                d += mask
                steps.append(gain)
        final = loss(graph, d)
        count = 0
        if final < initial:
            d -= d[0]
            dy = d[ids]
            count = int(np.count_nonzero(dy))
            y += dy
        report = dict(
            radius=depth,
            free=len(d) - 1,
            links=len(graph),
            moves=len(steps),
            changed=count,
            before=round(initial, 3),
            after=round(min(final, initial), 3),
            seconds=round(time.monotonic() - t, 2),
        )
        if dynamic:
            report["solver"] = "dynamic-outside" if fast else "bk-split"
        reports.append(report)
        print("local refinement", report, flush=True)
        del graph, ids
    return reports
