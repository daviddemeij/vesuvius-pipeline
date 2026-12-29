"""Refine joined sheets while leaving neighbors free to move separately."""

import numpy as np

from ..io import atomic
from .solve import SOL
from .stitch import contract_once


def run(sol=SOL, levels=5):
    v, e, theta = [
        np.load(sol / (name + ".npy"), mmap_mode="r")
        for name in ("nodes", "edges", "theta")
    ]
    y = np.load(sol / "piece-3.npy")
    reports = []
    for j, (period, shift) in enumerate(
        ((256, 128), (144, 0), (96, 36), (64, 32), (48, 0))[:levels]
    ):
        reports.append(contract_once(v, e, y, period, shift, theta=theta))
        np.save(sol / f"tangent-{j}.npy", y)
        atomic(sol / "tangent.json", reports)


if __name__ == "__main__":
    run()
