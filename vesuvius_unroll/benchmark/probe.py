"""Resample one frozen 50×50 control grid from public CT and replay Reader on CPU."""

import argparse
import ctypes
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .. import ct, plan
from ..ink import mesh
from ..io import atomic, require, sha
from ..models import READER

# Compile the same surface sampler as a serial host loop for verification.
HOST = """
#include <cmath>
#include <cstdlib>
using namespace std;
#define __device__
#define __global__
#define __float2int_rd(x) int(floorf(x))
#define __float2int_rn(x) int(nearbyintf(x))
#define atomicAdd(p,v) (*(p)+=(v))
struct float2 {float x,y;};
float2 make_float2(float x,float y){return {x,y};}
struct Dim {int x;};
static Dim blockIdx={0},blockDim={1},threadIdx={0};
"""
LOOP = """
extern "C" int render(const unsigned long long *ptr, const Cell* batch, U* out){
    int bad=0;
    for(threadIdx.x=0;threadIdx.x<384*384;threadIdx.x++)
        surface(ptr,batch,out,nullptr,&bad,1);
    return bad;
}
"""


def sample(grid, inv):
    require(
        grid.shape == (50, 50) and grid.dtype == mesh.PACK, "Bad Reader control window"
    )
    grid = np.ascontiguousarray(grid)
    mask = np.zeros(mesh.GRID, "u1")
    mesh.planner()(50, 50, grid.ctypes.data, mask.ctypes.data)
    keys = ["/".join(map(str, k)) for k in zip(*np.nonzero(mask))]
    keys = [key for key in keys if key in inv]
    require(bool(keys), "Empty Reader window")
    with ThreadPoolExecutor(12) as pool:
        chunks = list(pool.map(lambda key: ct.fetch(key, inv[key], 128), keys))
    ptr = np.zeros(mesh.GRID, "u8")
    for key, a in zip(keys, chunks):
        ptr[tuple(map(int, key.split("/")))] = a.ctypes.data
    stack = np.zeros((21, 384, 384), dtype="u1")
    src = Path(mesh.__file__).parent
    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "probe.so"
        source = (
            HOST
            + (src / "sample.cu").read_text()
            + (src / "surface.cu").read_text()
            + LOOP
        )
        subprocess.run(
            [
                "c++",
                "-x",
                "c++",
                "-",
                "-std=c++17",
                "-fPIC",
                "-shared",
                "-O3",
                "-o",
                str(target),
            ],
            input=source.encode(),
            check=True,
        )
        fn = ctypes.CDLL(str(target)).render
        fn.argtypes = [ctypes.c_void_p] * 3
        require(
            fn(ptr.ctypes.data, grid.ctypes.data, stack.ctypes.data) == 0,
            "Invalid strain inversion",
        )
    return stack, len(keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--reader", default=Path("models/reader-v5.pt"), type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ct", type=Path)
    args = parser.parse_args()
    require(not args.out.exists(), "Use a fresh report path")
    require(sha(args.reader) == READER, "Unexpected Reader checkpoint")
    if args.ct:
        os.environ["VESUVIUS_CT"] = str(args.ct.resolve(strict=True))
    import torch

    from ..ink.network import load_reader
    from ..ink.normalize import normalize

    torch.set_num_threads(3)
    with tempfile.TemporaryDirectory() as d:
        plan.prepare(Path(d))
        inv = json.loads((Path(d) / "ct.json").read_bytes())
    with torch.inference_mode(), np.load(args.probe, allow_pickle=False) as saved:
        stack, n = sample(saved["pins"], inv)
        diff = abs(stack.astype("i2") - saved["stack"])
        model = load_reader(args.reader, device="cpu")
        result = dict(
            probe=sha(args.probe),
            weights=READER,
            ct_chunks=n,
            voxels=stack.size,
            changed=int(np.count_nonzero(diff)),
            max_gray_delta=int(diff.max()),
        )
        for name, data in [("saved", saved["stack"]), ("resampled", stack)]:
            x = normalize(torch.from_numpy(data[None]).flip(-1))
            output, _ = model(x)
            linear = torch.sigmoid(output[0, 0]).flip(-1).numpy()
            delta = abs(linear - saved["linear"])
            result[name] = dict(
                normalization_max_abs=float(
                    abs(x[0, 0].numpy() - saved["normalized"]).max()
                ),
                linear_mae=float(delta.mean()),
                linear_max_abs=float(delta.max()),
                correlation=float(
                    np.corrcoef(linear.ravel(), saved["linear"].ravel())[0, 1]
                ),
            )
    atomic(args.out, result)
    print(result)


if __name__ == "__main__":
    main()
