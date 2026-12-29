"""Channels-last WSM skip interleave with coalesced stores."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(Skip, CT, Output, BLOCK: tl.constexpr):
    # A contiguous run of output addresses crosses 33-wide pixel boundaries.
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = pos // 33
    is_ct = (pos % 33) == 32
    skip = tl.load(Skip + pos - row, mask=~is_ct, other=0.0)
    ct = tl.load(CT + row, mask=is_ct, other=0.0)
    tl.store(Output + pos, tl.where(is_ct, ct, skip))


def pack(skip, ct):
    if not (
        skip.shape == (4, 32, 192, 192, 192)
        and skip.is_cuda
        and skip.dtype == torch.bfloat16
        and skip.is_contiguous(memory_format=torch.channels_last_3d)
        and ct.shape == (4, 1, 192, 192, 192)
        and ct.device == skip.device
        and ct.dtype == skip.dtype
        and ct.is_contiguous()
    ):
        raise ValueError("Requires WSM 4×192³ BF16 skip and CT channel")
    out = torch.empty(
        (4, 33, 192, 192, 192),
        device=skip.device,
        dtype=skip.dtype,
        memory_format=torch.channels_last_3d,
    )
    block = 512
    assert out.numel() % block == 0
    with torch.cuda.device(skip.device):
        _pack[(out.numel() // block,)](skip, ct, out, block)
    return out


def channel_cat(original):
    def cat(tensors, dim=0, **kw):
        if (
            dim == 1
            and len(tensors) == 2
            and not kw
            and tensors[0].shape == (4, 32, 192, 192, 192)
            and tensors[1].shape == (4, 1, 192, 192, 192)
        ):
            return pack(*tensors)
        return original(tensors, dim=dim, **kw)

    return cat


@contextmanager
def install():
    from . import fused

    with patch.object(fused, "channel_cat", channel_cat):
        yield


@torch.no_grad()
def probe():
    from .fused import channel_cat as standard

    torch.manual_seed(846)
    x = torch.randn(4, 192, 192, 192, 32, dtype=torch.bfloat16, device="cuda").permute(
        0, 4, 1, 2, 3
    )
    y = torch.randn(4, 1, 192, 192, 192, dtype=torch.bfloat16, device="cuda")
    y[:, :, 0] = -0.0
    reference = standard(torch.cat)
    fast = channel_cat(torch.cat)
    a = reference((x, y), dim=1)
    b = fast((x, y), dim=1)
    if a.stride() != b.stride() or not torch.equal(
        a.view(torch.int16), b.view(torch.int16)
    ):
        raise ValueError("Different packed channel words or strides")
    print("Exact BF16 skip and output layout")
    del a, b
    for cat in (reference, fast):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            out = cat((x, y), dim=1)
            del out
        end.record()
        torch.cuda.synchronize()
        print(cat.__module__, start.elapsed_time(end) / 10, "ms")


if __name__ == "__main__":
    probe()
