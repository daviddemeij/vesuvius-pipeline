"""One CUDA launch for Q/K RMS, rotary embedding and all three attention pads."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch


@lru_cache(maxsize=1)
def _load():
    if str(
        torch.__version__
    ) != "2.5.1+cu124" or torch.cuda.get_device_capability() not in ((8, 0), (8, 9)):
        raise RuntimeError(
            "The RMS reduction assumes PyTorch 2.5.1+cu124 and SM80 or SM89"
        )
    with TemporaryDirectory() as d:
        path = Path(d) / "wsm2.so"
        subprocess.run(
            [
                "nvcc",
                "-O3",
                "-std=c++17",
                f"-arch=sm_{torch.cuda.get_device_capability()[0]}{torch.cuda.get_device_capability()[1]}",
                "-Xcompiler",
                "-fPIC",
                "--shared",
                "--fmad=false",
                str(Path(__file__).with_suffix(".cu")),
                "-o",
                str(path),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(path)).run_wsm2
    fn.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def assemble(x, rope, weights):
    if not (
        x.ndim == 3
        and x.shape[-1] == 1440
        and x.shape[1] > 5
        and x.is_cuda
        and x.is_contiguous()
        and x.dtype == torch.bfloat16
        and 0 < x.numel() < 2**31
        and len(rope) == len(weights) == 2
        and all(
            w.device == x.device
            and w.shape == (48,)
            and w.dtype == torch.float32
            and w.is_contiguous()
            for w in weights
        )
        and all(
            a.device == x.device
            and a.shape == (10, x.shape[1] - 5, 48)
            and a.dtype == torch.float32
            and a.is_contiguous()
            for a in rope
        )
    ):
        raise ValueError(
            "Requires WSM BF16 packed QKV, 5 prefix tokens and contiguous float32 weights and RoPE"
        )
    b, t, _ = x.shape
    with torch.cuda.device(x.device):
        out = tuple(
            torch.empty((b, 10, t, 64), device=x.device, dtype=x.dtype)
            for _ in range(3)
        )
        status = _load()(
            *(a.data_ptr() for a in (x, *rope, *weights, *out)),
            b,
            t,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"CUDA attention preparation failed with code {status}")
        return out
