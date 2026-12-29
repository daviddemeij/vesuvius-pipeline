"""Evaluate the matched WSM outputs against the unquantized WSM model on the same scan."""

import argparse
import json
from pathlib import Path
import numpy as np
from numcodecs import blosc

from vesuvius_unroll.benchmark.max_wsm import (
    plan,
    windows,
    patch,
    BOX,
    SHAPE,
    WSM,
    packed,
)
from vesuvius_unroll.io import sha, atomic, require
from vesuvius_unroll.wsm.kernels.graph import projections
from vesuvius_unroll.wsm.vendor.checkpoint import load_atlas_checkpoint
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    weights, output = args.weights, args.out
    require(
        sha(BOX) == json.loads(Path("input.json").read_bytes())["file"], "Wrong CT box"
    )
    require(sha(weights) == WSM, "Wrong weights")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    blosc.set_nthreads(1)
    model, meta = load_atlas_checkpoint(weights, torch.device("cuda"))
    model = model.float().eval()
    a = np.memmap(BOX, "u1", "r", shape=SHAPE)
    result = {k: [] for k in ("standalone", "runb1", "runb4", "bfloat1")}
    with torch.no_grad():
        for i, shift in enumerate(plan.OFFSETS, 1):
            for j, pos in windows(shift).items():
                x = torch.from_numpy(patch(a, pos).copy()[None]).cuda()
                pred = projections((x > 0).float(), model(x[:, None]))
                ph, b, fg = [
                    pred[k].float().cpu().numpy().reshape(-1)
                    for k in ("phi_96", "band_96_u8", "fg_96")
                ]
                m = fg > 0
                t = m & (b > 0.35 * 255)
                require(np.isfinite(ph).all() and t.sum() > 1000, "Invalid reference")
                for name, out in result.items():
                    p = Path(f"{name}-{i}")
                    file = f"t{j:07d}.bin"
                    if name == "standalone":
                        v, u, w = packed(p / "tiles" / file)
                    else:
                        raw = np.fromfile(p / file, "u1")
                        n = 96**3
                        require(len(raw) == 4 * n, "Unpack first")
                        v = raw[: 2 * n].view("<i2").astype("f4") / 2048
                        u, w = raw[2 * n : 3 * n], raw[3 * n :] > 0
                    require(np.array_equal(w, m), "Different foreground")

                    def score(s):
                        d = ph[t] - s * v[t]
                        e = np.abs(d - np.median(d))
                        return int((e > 0.5).sum()), float(np.median(e))

                    bad, median = min(score(1), score(-1))
                    out.append(
                        dict(
                            grid=i - 1,
                            tile=j,
                            high=int(t.sum()),
                            over_half=bad,
                            median=median,
                            band_mae=float(np.abs(b[m] - u[m]).mean() / 255),
                        )
                    )
                print(i, j, flush=True)
                atomic(
                    output,
                    dict(
                        torch=str(torch.__version__),
                        model=meta,
                        weights=WSM,
                        results=result,
                    ),
                )


if __name__ == "__main__":
    main()
