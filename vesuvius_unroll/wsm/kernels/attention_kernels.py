"""Static inference kernels for the ten WSM v3 DINOvol blocks."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scaled_residual(X, Update, Gamma, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < N
    x = tl.load(X + idx, mask=valid, other=0).to(tl.float32)
    y = tl.load(Update + idx, mask=valid, other=0).to(tl.float32)
    scale = tl.load(Gamma + idx % 480)
    tl.store(Out + idx, x + scale * y, mask=valid)


def residual(x, update, gamma):
    if not (
        x.is_cuda
        and x.device == update.device == gamma.device
        and x.shape == update.shape
        and x.ndim == 3
        and x.shape[-1] == 480
        and gamma.shape == (480,)
        and gamma.dtype == torch.float32
        and x.dtype in (torch.float32, torch.bfloat16)
        and update.dtype in (torch.float32, torch.bfloat16)
        and 0 < x.numel() < 2**31
        and gamma.is_contiguous()
    ):
        raise ValueError("Requires WSM 480-channel residuals and FP32 layer scales")
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    block = 512
    # In eval mode DropPath is the identity. Force independent FP32 mul and add.
    _scaled_residual[(triton.cdiv(x.numel(), block),)](
        x.contiguous(),
        update.contiguous(),
        gamma,
        out,
        x.numel(),
        block,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _square_qk(X, Square, N: tl.constexpr, BLOCK: tl.constexpr):
    # Skip each V plane during the load. Avoid writing the expanded FP32 Q/K
    # tensors before writing their squares. The final axis remains width 48.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < N
    offset = idx + (idx // 960) * 480
    value = tl.load(X + offset, mask=valid, other=0.0).to(tl.float32)
    tl.store(Square + idx, value * value, mask=valid)


@triton.jit
def _normalize_rotate(
    X,
    Scale,
    Weight,
    Sin,
    Cos,
    Out,
    T: tl.constexpr,
    PREFIX: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Launch separately for Q and K. The source projection is BT3HD.
    # x is already offset to the appropriate Q/K plane. Scale is BT2H.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < N
    token = idx // 480
    head = (idx // 48) % 10
    col = idx % 48
    time = token % T
    offset = token * 1440 + idx % 480
    rotation = tl.where(col < 24, 24, -24)
    s = tl.load(Scale + token * 20 + head, mask=valid, other=0.0)
    a = tl.load(X + offset, mask=valid, other=0.0).to(tl.float32)
    b = tl.load(X + offset + rotation, mask=valid, other=0.0).to(tl.float32)
    ga = tl.load(Weight + col).to(tl.float32)
    gb = tl.load(Weight + col + rotation).to(tl.float32)
    # The original RMSNorm rounds to the projection dtype before RoPE.
    a = (a * s * ga).to(tl.bfloat16).to(tl.float32)
    b = (b * s * gb).to(tl.bfloat16).to(tl.float32)
    suffix = valid & (time >= PREFIX)
    angle = (head * (T - PREFIX) + time - PREFIX) * 48 + col
    sin = tl.load(Sin + angle, mask=suffix, other=0.0)
    cos = tl.load(Cos + angle, mask=suffix, other=1.0)
    # This includes negating padded +0 on prefix tokens.
    sign = tl.where(col < 24, -2147483648, 0).to(tl.int32)
    signed = (sin.to(tl.int32, bitcast=True) ^ sign).to(tl.float32, bitcast=True)
    tl.store(Out + idx, a * cos + b * signed, mask=valid)


def normalized_qk(qkv, rope, weights, prefix=5):
    """Preserve native PyTorch FP32 variance and rsqrt. Fuse only pointwise work."""
    b, t, features = qkv.shape
    sin, cos = rope
    if not (
        qkv.is_cuda
        and features == 1440
        and qkv.dtype == torch.bfloat16
        and 0 < qkv.numel() < 2**31
        and 0 <= prefix < t
        and qkv.is_contiguous()
        and len(weights) == 2
        and all(
            a.device == qkv.device
            and a.dtype == torch.float32
            and a.is_contiguous()
            and a.shape == (10, t - prefix, 48)
            for a in rope
        )
        and all(
            w.device == qkv.device and w.shape == (48,) and w.dtype == torch.float32
            for w in weights
        )
    ):
        raise ValueError(
            "Requires WSM BT3HD projections, per-head FP32 RoPE and RMS weights"
        )
    x = qkv.view(b, t, 3, 10, 48)
    # One row still spans the same 48 adjacent values as each native Q/K mean.
    block = 512
    squares = torch.empty((b, t, 2, 10, 48), dtype=torch.float32, device=qkv.device)
    _square_qk[(triton.cdiv(squares.numel(), block),)](
        qkv, squares, squares.numel(), block
    )
    with torch.amp.autocast(device_type="cuda", enabled=False):
        # PyTorch 2.5.1 RMSNorm converts eps to the original input dtype
        # (BF16) before adding it to the FP32 mean. A full FP32 epsilon
        # changes one K feature on the 846B batch starting at tile 8.
        eps_bf16 = 9.98377799987793e-7
        scale = torch.rsqrt(squares.mean(-1) + eps_bf16)
    del squares
    if not scale.is_contiguous():
        raise ValueError("Unexpected scale layout")
    result = []
    for i, w in enumerate(weights):
        out = torch.empty((b, t, 10, 48), dtype=qkv.dtype, device=qkv.device)
        _normalize_rotate[(triton.cdiv(out.numel(), block),)](
            x[:, :, i],
            scale[:, :, i],
            w.to(torch.bfloat16).contiguous(),
            sin,
            cos,
            out,
            t,
            prefix,
            out.numel(),
            block,
            enable_fp_fusion=False,
        )
        result.append(out.transpose(1, 2))
    return result[0], result[1], x[:, :, 2].transpose(1, 2)
