"""Isolated CUDA graph construction for the WSM v3 convolution candidates."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch


def options():
    return ("joins", "residual", "combined", "direct", "pool")


def _decoder(dec, atlas, join):
    def forward(ct_std, tokens, skips, *, use_ckpt=False, phase_only=False):
        if use_ckpt or phase_only or dec.decoder_96_only:
            raise ValueError("The convolution path requires full WSM v3 inference")
        y24 = dec.bottom2(dec.bottom1(dec.tokens_proj(tokens)))
        up = atlas.trilinear_upsample_3d(dec.proj_24(y24), skips[2].shape[-3:])
        y48 = dec.block_48(torch.cat((up, dec.skip2_proj(skips[2])), dim=1))
        del up
        y96 = dec.block_96(
            join(dec.proj_48(y48), dec.skip1_proj[0](skips[1]), dec.skip1_proj[1])
        )
        # PackedReplay's existing channel_cat handles the CT input.
        s0 = dec.skip0_proj[0](torch.cat((skips[0], ct_std.to(skips[0].dtype)), dim=1))
        joined = join(dec.proj_96(y96), s0, dec.skip0_proj[1])
        del s0
        feat = dec.block_192(joined)
        return y24, y48, y96, feat

    return forward


def _block(block, kernels):
    def forward(x):
        gn = block.norm_first
        y = kernels.villa.group_norm_3d(
            block.first(x), gn.num_groups, gn.weight, gn.bias, gn.eps, apply_silu=True
        )
        z = block.second(y)
        del y
        # Generate the lookup in the graph so it remains valid after install exits.
        values = (
            torch.arange(65536, device=x.device, dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16)
        )
        table = torch.nn.functional.silu(values)
        return kernels.normalize(
            z, block.norm_second, residual=block.skip(x), table=table
        )

    return forward


def _project_q(head, normalize):
    def forward(x):
        z = normalize(head[0](x), head[1])
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return head[3](z)

    return forward


@contextmanager
def install(model, atlas, option):
    """Wrap PackedReplay construction. Restore all modified forwards afterwards."""
    if option not in options():
        raise ValueError(f"Unknown convolution option {option!r}")
    if model.training or not model._channels_last_3d or model.decoder_96_only:
        raise ValueError("Requires the channels-last full-resolution WSM eval model")
    from . import conv_kernels as kernels

    dec = model.decoder
    with ExitStack() as stack:
        if option == "pool":
            from . import conv_pool

            stack.enter_context(conv_pool.install(model))
        if option in ("pool", "direct"):
            from . import conv_direct

            stack.enter_context(conv_direct.install())
            option = "combined"
        if option in ("joins", "combined"):
            stack.enter_context(
                patch.object(dec, "forward", _decoder(dec, atlas, kernels.join))
            )
        if option in ("residual", "combined"):
            head = model.heads["Q"]
            if not head.fp32_out:
                raise ValueError("Q head must use the original FP32 projection")
            for block in (dec.block_96, dec.block_192):
                stack.enter_context(
                    patch.object(block, "forward", _block(block, kernels))
                )
            stack.enter_context(
                patch.object(head, "forward", _project_q(head, kernels.normalize))
            )
        yield
