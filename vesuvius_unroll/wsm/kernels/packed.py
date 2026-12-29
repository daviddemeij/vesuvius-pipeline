"""Experimental fixed-shape CUDA-only WSM normalization and gated MLP kernels."""

from contextlib import ExitStack
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .fused import FusedReplay


@triton.jit
def _moments(X, Stats, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * BLOCK + tl.arange(0, BLOCK)).to(tl.int32)
    tl.store(Stats + row, tl.sum((x != 0).to(tl.int32), 0))
    tl.store(Stats + ROWS + row, tl.sum(x, 0))
    tl.store(Stats + 2 * ROWS + row, tl.sum(x * x, 0))


@triton.jit
def _expand(X, Table, Out, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = row * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(X + i).to(tl.int32)
    tl.store(Out + i, tl.load(Table + (row // (WIDTH // BLOCK)) * 256 + idx))


def normalize_into(raw, out):
    if (
        raw.shape != (4, 192, 192, 192)
        or not raw.is_contiguous()
        or raw.dtype != torch.uint8
        or not raw.is_cuda
        or out.shape != raw.shape
        or out.dtype != torch.float32
        or not out.is_contiguous()
        or out.device != raw.device
    ):
        raise ValueError("Requires four 192 cubed raw tiles and matching float output")
    width, block = 192**3, 4096
    parts = torch.empty((3, 4, width // block), device=raw.device, dtype=torch.int32)
    rows = raw.numel() // block
    _moments[(rows,)](raw, parts, rows, block)
    count, total, square = parts.sum(dim=-1, dtype=torch.int64).unbind()
    # Even (192^3 * 255)^2 fits signed int64. Convert after subtraction.
    n = count.clamp_min(1)
    var = (n * square - total * total).double() / (n * n).double()
    mean = total.double() / n.double()
    scale = var.sqrt().clamp_min(1e-6)
    values = torch.arange(256, device=raw.device, dtype=torch.float64)
    table = ((values[None, :] - mean[:, None]) / scale[:, None]).float()
    table[:, 0] = 0
    _expand[(rows,)](raw, table, out, width, block)


@triton.jit
def _gated(X, Table, Y, WIDTH: tl.constexpr, LAST: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = idx + (idx // WIDTH) * WIDTH
    gate = tl.load(X + base + (WIDTH if LAST else 0))
    value = tl.load(X + base + (0 if LAST else WIDTH))
    bits = gate.to(tl.uint16, bitcast=True).to(tl.int32)
    a = tl.load(Table + bits)
    tl.store(Y + idx, a.to(tl.float32) * value.to(tl.float32))


def gated(x, table, last):
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape == (4, 13829, 6912)
        and table.shape == (65536,)
        and table.is_contiguous()
        and table.device == x.device
        and table.dtype == x.dtype
    ):
        raise ValueError("Requires WSM BF16 packed gate inputs")
    out = torch.empty((4, 13829, 3456), device=x.device, dtype=x.dtype)
    # 3456 is divisible by 128. No tail or cross-row accesses.
    block = 128
    _gated[(out.numel() // block,)](x, table, out, 3456, last, block, num_warps=1)
    return out


def packed_forward(mlp, table):
    if (
        mlp.training
        or mlp.chunk_dim not in (-1, 2)
        or not isinstance(mlp.act, torch.nn.SiLU)
    ):
        raise ValueError("Requires WSM evaluation SiLU gate")

    def forward(x):
        y = gated(mlp.fc1(x), table, mlp.gate_last)
        return mlp.drop2(mlp.fc2(mlp.norm(mlp.drop1(y))))

    return forward


class PackedReplay(FusedReplay):
    def __init__(self, model, atlas, batch):
        # Exhaustive table evaluated by the same PyTorch BF16 operator.
        values = (
            torch.arange(65536, device="cuda", dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16)
        )
        self.silu = torch.nn.functional.silu(values)
        with ExitStack() as stack:
            for block in model.backbone.blocks:
                m = block.mlp
                stack.enter_context(
                    patch.object(m, "forward", packed_forward(m, self.silu))
                )
            super().__init__(model, atlas, batch)

    @torch.no_grad()
    def _copy(self, batch):
        import numpy as np

        if (
            batch.shape != tuple(self.raw.shape)
            or batch.dtype != np.uint8
            or not batch.flags.c_contiguous
        ):
            raise ValueError("Unexpected packed WSM input")
        self.raw.copy_(torch.from_numpy(batch))
        normalize_into(self.raw, self.input)

    @torch.no_grad()
    def audit_lut(self, batch):
        self._copy(batch)
        stock = self.atlas.normalize_ct(self.raw[:, None], mode="zscore_nonzero")[:, 0]
        if not torch.equal(self.input.view(torch.int32), stock.view(torch.int32)):
            raise ValueError("Packed normalization mismatch")
