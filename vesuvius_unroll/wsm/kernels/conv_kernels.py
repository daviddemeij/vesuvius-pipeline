"""Convolution output epilogues for the pinned Villa decoder on CUDA.

The grouped normalization and upsample launch parameters follow Villa 4aedfb25
(see ../wsm_fast/VILLA-LICENSE). Preserve its reduction trees and affine math.
"""

import torch
import triton
import triton.language as tl
from vesuvius_unroll.wsm.vendor import triton_kernels as villa


@triton.jit
def _finish(
    X,
    Y,
    Mean,
    Inv,
    Weight,
    Bias,
    Skip,
    Silu,
    N,
    C: tl.constexpr,
    G: tl.constexpr,
    CG: tl.constexpr,
    BN: tl.constexpr,
    BC: tl.constexpr,
    JOIN: tl.constexpr,
    RESIDUAL: tl.constexpr,
):
    b = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    c = tl.program_id(2) * BC + tl.arange(0, BC)
    mask = (n[:, None] < N) & (c[None, :] < C)
    group = b * G + c // CG
    mean = tl.load(Mean + group, mask=c < C, other=0.0)
    inv = tl.load(Inv + group, mask=c < C, other=1.0)
    w = tl.load(Weight + c, mask=c < C, other=1.0).to(tl.float32)
    bias = tl.load(Bias + c, mask=c < C, other=0.0).to(tl.float32)
    row = b.to(tl.int64) * N + n.to(tl.int64)
    index = row[:, None] * C + c[None, :]
    x = tl.load(X + index, mask=mask, other=0.0).to(tl.float32)
    y = (x - mean[None, :]) * inv[None, :] * w[None, :] + bias[None, :]
    if RESIDUAL:
        # Original Block rounds GN to BF16, adds the BF16 projection, rounds
        # again, then applies torch SiLU on the BF16 sum. Preserve each step.
        z = y.to(tl.bfloat16).to(tl.float32)
        r = tl.load(Skip + index, mask=mask, other=0.0).to(tl.float32)
        s = (z + r).to(tl.bfloat16)
        bits = s.to(tl.uint16, bitcast=True).to(tl.int32)
        result = tl.load(Silu + bits)
        tl.store(Y + index, result, mask=mask)
    else:
        z = (y * tl.sigmoid(y)).to(tl.bfloat16)
        if JOIN:
            tl.store(Y + row[:, None] * (2 * C) + C + c[None, :], z, mask=mask)
        else:
            # The Q projector consumes y.float() after BF16 normalization.
            tl.store(Y + index, z.to(tl.float32), mask=mask)


def _require_layout(x):
    if not (
        x.ndim == 5
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous(memory_format=torch.channels_last_3d)
        and x.shape[1] in (32, 64)
        and 0 < x.numel() < 2**31
    ):
        raise ValueError("Expected channels-last CUDA BF16 with 32 or 64 channels")


def normalize(x, gn, *, joined=None, residual=None, table=None):
    """Reuse the actual Villa reduction kernels. Only change the final write."""
    _require_layout(x)
    b, c, d, h, w = x.shape
    n = d * h * w
    groups = gn.num_groups
    if groups != 8 or not all(
        a.device == x.device
        and a.dtype == torch.float32
        and a.shape == (c,)
        and a.is_contiguous()
        for a in (gn.weight, gn.bias)
    ):
        raise ValueError("Unexpected decoder GroupNorm")
    if joined is not None:
        if residual is not None or not (
            joined.shape == (b, 2 * c, d, h, w)
            and joined.device == x.device
            and joined.dtype == x.dtype
            and joined.is_contiguous(memory_format=torch.channels_last_3d)
        ):
            raise ValueError("Invalid decoder join")
        out = joined
    elif residual is not None:
        _require_layout(residual)
        if (
            residual.shape != x.shape
            or residual.device != x.device
            or not (
                table is not None
                and table.shape == (65536,)
                and table.dtype == x.dtype
                and table.device == x.device
                and table.is_contiguous()
            )
        ):
            raise ValueError("Invalid residual or SiLU table")
        out = torch.empty_like(x)
    else:
        out = torch.empty_like(x, dtype=torch.float32)
    bc, gc, chunks, bs, bn = villa._gn_tile_params(c, n)
    ps = torch.empty((b, chunks, c), device=x.device, dtype=torch.float32)
    pq = torch.empty_like(ps)
    mean = torch.empty((b, groups), device=x.device, dtype=torch.float32)
    inv = torch.empty_like(mean)
    with torch.cuda.device(x.device):
        villa._gn_ndhwc_stats_kernel[(b, chunks, gc)](x, ps, pq, n, c, bs, bc, chunks)
        villa._gn_fwd_reduce_kernel[(b,)](
            ps,
            pq,
            mean,
            inv,
            n,
            chunks,
            c,
            groups,
            c // groups,
            float(gn.eps),
            triton.next_power_of_2(c),
        )
        _finish[(b, triton.cdiv(n, bn), gc)](
            x,
            out,
            mean,
            inv,
            gn.weight,
            gn.bias,
            residual,
            table,
            n,
            c,
            groups,
            c // groups,
            bn,
            bc,
            joined is not None,
            residual is not None,
        )
    return out


def join(up, skip, gn):
    """Write interpolated and normalized branches into a single NDHWC tensor."""
    _require_layout(up)
    _require_layout(skip)
    b, c, d, h, w = up.shape
    if skip.shape != (b, c, 2 * d, 2 * h, 2 * w) or skip.device != up.device:
        raise ValueError("Unexpected factor-two skip geometry")
    output = torch.empty(
        (b, 2 * c, 2 * d, 2 * h, 2 * w),
        device=up.device,
        dtype=up.dtype,
        memory_format=torch.channels_last_3d,
    )
    # The original upsample kernel takes explicit output strides. Both
    # channels-last views start at channel zero, the destination pitch doubles.
    sb, _, sd, sh, sw = up.stride()
    ob, _, od, oh, ow = output.stride()
    with torch.cuda.device(up.device):
        villa._trilinear_2x_ndhwc_fwd_tile_kernel[
            (b, 4 * d * h, triton.cdiv(2 * w, 16))
        ](up, output, d, h, w, c, sb, sd, sh, sw, ob, od, oh, ow, 16, c)
    return normalize(skip, gn, joined=output)
