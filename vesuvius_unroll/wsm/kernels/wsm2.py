"""Opt-in WSM 4090 graph with a single QKV preparation kernel per block.

The reduction follows PyTorch 2.5.1's contiguous 48-wide FP32 mean:
https://github.com/pytorch/pytorch/blob/v2.5.1/aten/src/ATen/native/cuda/Reduce.cuh
The ten real inputs from the first warmup pass must match before graph capture.
The caller still compares all five WSM outputs of every batch against eager.
"""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from torch.nn import functional as F


def _reference(x, rope, weights):
    from .attention_kernels import normalized_qk

    return tuple(F.pad(v, (0, 16)) for v in normalized_qk(x, rope, weights))


def _check(actual, reference):
    for name, a, b in zip(("Q", "K", "V"), actual, reference, strict=True):
        if not (
            a.shape == b.shape
            and a.dtype == b.dtype == torch.bfloat16
            and a.stride() == b.stride()
            and a.device == b.device
            and torch.equal(a.view(torch.int16), b.view(torch.int16))
        ):
            raise ValueError(f"Different padded WSM {name} words or layout")


def _specialize(attn, audit):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from .wsm2_kernels import assemble

    checked = False

    def forward(x, rope=None, attn_mask=None, rope_shape=None):
        nonlocal checked
        if rope is None or attn_mask is not None or x.shape != (4, 13829, 480):
            raise ValueError("Expected fixed WSM full attention with RoPE")
        raw = attn.qkv(x)
        weights = (attn.q_norm.weight, attn.k_norm.weight)
        packed = assemble(raw, rope, weights)
        if not checked:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("WSM attention capture before preflight")
            _check(packed, _reference(raw, rope, weights))
            audit["checked"] += 1
            checked = True
        del raw
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = F.scaled_dot_product_attention(*packed, scale=1 / math.sqrt(48))[
                ..., :48
            ]
        out = out.transpose(1, 2).reshape(*x.shape)
        return attn.proj_drop(attn.proj(attn.norm(out)))

    return forward


@contextmanager
def install():
    """Scope the factory to one dedicated graph construction process."""
    from . import attention

    audit = dict(checked=0)
    with patch.object(attention, "_attention", lambda a: _specialize(a, audit)):
        yield audit


def capture(model, atlas, first, *, attention="wide", convolutions="pool"):
    from .kernel_bench import capture as preceding

    if (attention, convolutions) != ("wide", "pool"):
        raise ValueError("WSM2 extends only wide+pool")
    with install() as audit:
        predictor = preceding(
            model, atlas, first, attention=attention, convolutions=convolutions
        )
    if audit["checked"] != 10:
        raise ValueError("WSM attention preflight missed blocks")
    predictor.wsm2_checked = audit["checked"]
    return predictor


