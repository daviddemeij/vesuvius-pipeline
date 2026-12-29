"""Private child of the stream coordinator, which owns the workspace lock."""

import sys
import time
from pathlib import Path

from ..cli import settings
from ..io import atomic


def main():
    settings()
    from .predict import run

    weights, backend, device, workers = sys.argv[1:]
    started = time.monotonic()
    run(Path(weights), backend, device, workers=int(workers), rolling=True)
    atomic("logs/predict.json", dict(seconds=time.monotonic() - started))


if __name__ == "__main__":
    main()
