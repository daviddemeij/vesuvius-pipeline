"""Fixed outside variable for exact local winding refinement."""

import numpy as np

from .winding_cut import DynamicCut


def solve_local(n, graph, limit, *, progress=None, stop=None):
    """Reuse the two cuts conditioned on node 0, starting at zero displacement."""
    y = np.zeros(n, "i4")
    gains = []
    cut = DynamicCut(outside=True)
    try:
        for i in range(limit):
            gain, up = cut(y, graph)
            if progress is not None:
                progress(i, gain, up)
            if gain == 0:
                break
            gains.append(gain)
            y += up
            if stop is not None and stop(gain):
                break
    finally:
        cut.close()
    return y, gains


def solve_contracted(n, graph, limit, mass):
    """Use a high-degree component as the outside node without pinning its turn."""
    degree = np.bincount(graph["a"], minlength=n) + np.bincount(graph["b"], minlength=n)
    hub = int(degree.argmax())
    order = np.arange(n, dtype="i4")
    order[0], order[hub] = hub, 0
    links = graph.copy()
    for key in ("a", "b"):
        links[key] = order[graph[key]]
    y, gains = solve_local(
        n, links, limit, stop=lambda gain: gain / 1024 / mass < 0.000002
    )
    # The existing report counts the last zero-gain attempt as a move.
    attempts = len(gains)
    if attempts < limit and (not gains or gains[-1] / 1024 / mass >= 0.000002):
        attempts += 1
    return y[order], attempts
