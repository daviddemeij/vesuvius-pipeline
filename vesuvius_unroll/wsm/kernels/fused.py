"""4090-specific WSM graph with a fused rotary transform and coalesced transfers."""

from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .graph import Replay


@triton.jit
def _rotate(
    X,
    S,
    C,
    Y,
    N: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    PREFIX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Input and output have logical BHTD shape, physical BTHD order.
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pos < N
    col = pos % D
    head = (pos // D) % H
    time = (pos // (H * D)) % T
    offset = (head * (T - PREFIX) + time - PREFIX) * D + col
    rotated = pos + tl.where(col < D // 2, D // 2, -(D // 2))
    suffix = valid & (time >= PREFIX)
    a = tl.load(X + pos, mask=valid, other=0).to(tl.float32)
    b = tl.load(X + rotated, mask=valid, other=0).to(tl.float32)
    sin = tl.load(S + offset, mask=suffix, other=0.0)
    cos = tl.load(C + offset, mask=suffix, other=1.0)
    # Negation must flip the sign bit of padded +0. Triton may otherwise
    # simplify the signed-zero terms in the prefix rotation.
    sign = tl.where(col < D // 2, -2147483648, 0).to(tl.int32)
    signed = (sin.to(tl.int32, bitcast=True) ^ sign).to(tl.float32, bitcast=True)
    tl.store(Y + pos, a * cos + b * signed, mask=valid)


def rotary(x, rope, *, prefix_tokens=0):
    sin, cos = rope
    b, h, t, d = x.shape
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and d % 2 == 0
        and 0 <= prefix_tokens < t
        and x.numel() < 2**31
        and x.transpose(1, 2).is_contiguous()
        and all(
            a.device == x.device
            and a.dtype == torch.float32
            and a.is_contiguous()
            and a.shape == (h, t - prefix_tokens, d)
            for a in rope
        )
    ):
        raise ValueError("Requires WSM's BTHD layout and float32 per-head RoPE")
    out = torch.empty_like(x)
    block = 512
    # The original has two separately rounded FP32 products before addition.
    _rotate[(triton.cdiv(x.numel(), block),)](
        x,
        sin,
        cos,
        out,
        x.numel(),
        t,
        h,
        d,
        prefix_tokens,
        block,
        enable_fp_fusion=False,
    )
    return out


def channel_cat(original):
    """Keep the one-channel CT skip in channels-last order for the next 3D conv."""

    def cat(tensors, dim=0, **kw):
        if (
            dim == 1
            and len(tensors) == 2
            and not kw
            and tensors[0].shape == (4, 32, 192, 192, 192)
            and tensors[1].shape == (4, 1, 192, 192, 192)
            and tensors[0].is_contiguous(memory_format=torch.channels_last_3d)
        ):
            return original([t.permute(0, 2, 3, 4, 1) for t in tensors], dim=4).permute(
                0, 4, 1, 2, 3
            )
        return original(tensors, dim=dim, **kw)

    return cat


class FusedReplay(Replay):
    def __init__(self, model, atlas, batch):
        from vesuvius_unroll.wsm.vendor.dinovol_2.model import dinov2_eva as eva

        with (
            patch.object(eva, "apply_rotary_embedding", rotary),
            patch.object(torch, "cat", channel_cat(torch.cat)),
        ):
            super().__init__(model, atlas, batch)

    @torch.no_grad()
    def __call__(self, batch):
        self._copy(batch)
        self.graph.replay()
        # Allocate per call. NumPy retains these buffers if the caller queues
        # several batches for merging. The pinned allocator can reuse free ones.
        host = {
            key: torch.empty_like(v, device="cpu", pin_memory=True)
            for key, v in self.outputs.items()
        }
        for key, v in self.outputs.items():
            host[key].copy_(v, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return {key: v.numpy() for key, v in host.items()}
