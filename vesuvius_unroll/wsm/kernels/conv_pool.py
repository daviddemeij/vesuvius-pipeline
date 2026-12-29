"""Channels-last 2³ skip pooling in WSM's convolutional embedding."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _average(
    X, Y, C: tl.constexpr, W: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr
):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Pixel coordinates in the output, including batch in the high bits of z.
    p = pos // C
    x = p % (W // 2)
    y = (p // (W // 2)) % (H // 2)
    z = p // ((W // 2) * (H // 2))
    src = 2 * ((z * H + y) * W + x) * C + (pos % C)
    total = tl.full((BLOCK,), 0.0, tl.float32)
    for dz in tl.static_range(2):
        for dy in tl.static_range(2):
            for dx in tl.static_range(2):
                v = tl.load(X + src + ((dz * H + dy) * W + dx) * C)
                total += v.to(tl.float32)
    tl.store(Y + pos, total * 0.125)


def avg(x):
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 5
        and x.is_contiguous(memory_format=torch.channels_last_3d)
        and x.shape[1] in (32, 64, 128)
        and 0 < x.numel() < 2**31
        and x.numel() % 4096 == 0
        and all(n % 2 == 0 for n in x.shape[-3:])
    ):
        raise ValueError(f"Unexpected skip input {x.shape}, {x.stride()}, {x.dtype}")
    b, c, d, h, w = x.shape
    out = torch.empty(
        (b, c, d // 2, h // 2, w // 2),
        device=x.device,
        dtype=x.dtype,
        memory_format=torch.channels_last_3d,
    )
    with torch.cuda.device(x.device):
        _average[(out.numel() // 512,)](x, out, c, w, h, 512)
    return out


@contextmanager
def install(model):
    pools = [
        m
        for m in model.backbone.down_projection.modules()
        if isinstance(m, torch.nn.AvgPool3d)
    ]
    if not pools:
        raise ValueError("No matching WSM skip pools")
    with ExitStack() as stack:
        for m in pools:
            if not (
                (m.kernel_size == 2 or tuple(m.kernel_size) == (2, 2, 2))
                and (m.stride == 2 or tuple(m.stride) == (2, 2, 2))
                and (m.padding == 0 or tuple(m.padding) == (0, 0, 0))
                and not m.ceil_mode
                and m.divisor_override is None
            ):
                raise ValueError(f"Unexpected skip pool {m}")
            stack.enter_context(patch.object(m, "forward", avg))
        yield


@torch.no_grad()
def probe():
    torch.manual_seed(846)
    for c, n in ((32, 192), (64, 96), (128, 48)):
        x = torch.randn(4, n, n, n, c, device="cuda", dtype=torch.bfloat16).permute(
            0, 4, 1, 2, 3
        )
        layer = torch.nn.AvgPool3d(2, 2)
        ref = layer(x)
        got = avg(x)
        print(c, n, ref.stride(), got.stride(), flush=True)
        if not torch.equal(ref.view(torch.int16), got.view(torch.int16)):
            raise ValueError("Rejected. Different pooled values.")
        print("Exact pooled activations")
        for fn in (layer, avg):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(6):
                out = fn(x)
                del out
            end.record()
            torch.cuda.synchronize()
            print(fn.__class__.__name__, start.elapsed_time(end) / 6, "ms")


if __name__ == "__main__":
    probe()
