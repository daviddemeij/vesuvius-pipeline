"""Opt-in packed-graph experiments for WSM v3's full ten-head attention."""

from contextlib import ExitStack, contextmanager
import math
from unittest.mock import patch

import torch
from torch.nn import functional as F


def options() -> tuple[str, ...]:
    return ("residual", "layout", "pad", "fused", "dense", "wide")


def _layout(q, k, v, option):
    """Preserve every token and use the original 48-channel attention scale."""
    if option == "layout":
        # FlashAttention walks K/V along tokens within each head. Original
        # strides alternate heads in K and alternate all Q,K,V planes in V.
        return q, k.contiguous(), v.contiguous(), None
    if option == "pad":
        # Move the 16 zero columns from inside the flash kernel into its input.
        # Do not pad the token axis, which would change softmax denominators.
        return (*[F.pad(x, (0, 16)) for x in (q, k, v)], 1 / math.sqrt(48))
    raise ValueError(f"Unknown attention layout {option}")


def _flash(q, k, v, option):
    from torch.nn.attention import sdpa_kernel, SDPBackend

    if not (
        q.ndim == 4
        and q.shape == k.shape == v.shape
        and q.shape[1:] == (10, 13829, 48)
        and q.is_cuda
        and q.device == k.device == v.device
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
    ):
        raise ValueError("Requires WSM BF16 [batch,10,13829,48] CUDA attention")
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if option == "original":
            return F.scaled_dot_product_attention(q, k, v)
        q, k, v, scale = _layout(q, k, v, option)
        return F.scaled_dot_product_attention(q, k, v, scale=scale)[..., :48]


def _reordered(option):
    def forward(q, k, v, *, attn_mask=None, spatial_shape=None):
        if attn_mask is not None:
            raise ValueError("Expected unmasked full attention")
        return _flash(q, k, v, option)

    return forward


def _attention(attn):
    from .attention_kernels import normalized_qk

    def forward(x, rope=None, attn_mask=None, rope_shape=None):
        if rope is None or attn_mask is not None:
            raise ValueError("Expected per-head RoPE and unmasked full attention")
        q, k, v = normalized_qk(
            attn.qkv(x), rope, (attn.q_norm.weight, attn.k_norm.weight)
        )
        out = attn._attention(q, k, v, attn_mask=None, spatial_shape=rope_shape)
        out = out.transpose(1, 2).reshape(*x.shape)
        return attn.proj_drop(attn.proj(attn.norm(out)))

    return forward


def _block(block):
    from .attention_kernels import residual

    def forward(x, rope=None, attn_mask=None, rope_shape=None, rope_coords=None):
        if rope is None and block.rope_embed is not None:
            if rope_coords is not None:
                rope = block.rope_embed.get_embed_from_coords(rope_coords)
            else:
                rope = block.rope_embed.get_embed(rope_shape)
        update = block.attn(
            block.norm1(x), rope=rope, attn_mask=attn_mask, rope_shape=rope_shape
        )
        x = residual(x, update, block.gamma_1)
        return residual(x, block.mlp(block.norm2(x)), block.gamma_2)

    return forward


@contextmanager
def install(model, atlas, option):
    """Temporarily specialize only this model while PackedReplay captures it."""
    del atlas
    if option not in options():
        raise ValueError(f"Unknown WSM attention candidate {option}")
    if (
        model.training
        or model.vit_attention_mode != "full"
        or len(model.backbone.blocks) != 10
    ):
        raise ValueError("Requires WSM v3 full-attention eval checkpoint")
    layout = {"dense": "layout", "wide": "pad"}.get(option, option)
    with ExitStack() as stack:
        for block in model.backbone.blocks:
            a = block.attn
            if (
                block.training
                or a.training
                or len(block.axial_attns)
                or a.num_heads != 10
                or a.num_prefix_tokens != 5
                or not a.fused_attn
                or getattr(a, "inference_precision", "bf16") != "bf16"
            ):
                raise ValueError("Unsupported WSM attention mode")
            if layout in ("layout", "pad"):
                stack.enter_context(patch.object(a, "_attention", _reordered(layout)))
            if option in ("fused", "dense", "wide"):
                if (
                    a.qkv is None
                    or a.q_bias is not None
                    or any(norm.eps != 1e-6 for norm in (a.q_norm, a.k_norm))
                ):
                    raise ValueError(
                        "Expected packed bias-free QKV and RMSNorm eps=1e-6"
                    )
                stack.enter_context(patch.object(a, "forward", _attention(a)))
            if option in ("fused", "dense", "wide", "residual"):
                if (
                    block.gamma_1 is None
                    or block.gamma_2 is None
                    or block.drop_path1.training
                    or block.drop_path2.training
                ):
                    raise ValueError("Expected eval-only LayerScale residuals")
                stack.enter_context(patch.object(block, "forward", _block(block)))
        yield


