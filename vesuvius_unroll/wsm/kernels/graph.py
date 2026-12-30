"""Fixed-shape CUDA replay for WSM v3, phase, band and foreground only."""

from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import avg_pool3d

from .native import Normalizer

SIDE = 192


def lookup(raw, tables):
    """Expand one float32 table per CT tile. Preserve zero as background."""
    return tables.gather(1, raw.reshape(len(raw), -1).long()).view_as(raw)


def projections(fg, out):
    """Device-only counterpart of the pinned pooled-phasor predict_tile_batch branch."""
    band = out["band"].float().sigmoid()
    phi = (out["base_96"].float() + out["phasor_delta_96"].float())[:, 0]

    count = avg_pool3d(fg[:, None], 2, 2)
    return {

        "band_96_u8": (avg_pool3d(band, 2, 2)[:, 0] * 255.0)
        .round()
        .clamp(0.0, 255.0)
        .to(torch.uint8),
        "fg_96": count[:, 0] > 0.0,

        "phi_96": phi,
    }


class Replay:
    """One model, stream and reusable buffer set per single-threaded GPU worker.

    Only construction temporarily replaces normalize_ct, in an isolated worker.
    CUDA replay keeps the original CT for the phasor head. No output caching.
    """

    @torch.no_grad()
    def __init__(self, model, atlas, batch, *, use_lut=False, dtype=torch.bfloat16):
        if (
            model.training
            or model.ct_norm != "zscore_nonzero"
            or not model.pooled_phasor_grid
        ):
            raise ValueError("Requires the pinned WSM v3 eval model")
        self.atlas = atlas
        self.lut = Normalizer() if use_lut else None
        size = 2 if dtype == torch.float16 else 4
        self.raw = torch.empty(
            (size, SIDE, SIDE, SIDE), dtype=torch.uint8, device="cuda"
        )
        self.input = torch.empty(
            (size, 256) if use_lut else self.raw.shape,
            dtype=torch.float32,
            device="cuda",
        )
        self._copy(batch)

        def forward():
            normalized = lookup(self.raw, self.input) if use_lut else self.input

            # The historical nonzero masking extracts a variable number of
            # values and synchronizes the host, so leave it outside capture.
            def prepared(ct, mode, eps=1e-6):
                if (
                    mode != "zscore_nonzero"
                    or eps != 1e-6
                    or ct.shape != normalized[:, None].shape
                ):
                    raise ValueError("Unexpected normalization")
                return normalized[:, None]

            fg = (self.raw > 0).float()
            with (
                patch.object(atlas, "normalize_ct", prepared),
                torch.amp.autocast(device_type="cuda", dtype=dtype),
            ):
                # The public eager path remains the independent calibration.
                result = model(self.raw[:, None], ap97_only=True)
            return projections(fg, result)

        # All kernels, including Triton and cuDNN initialization, run on the
        # side stream before the capture. Graph-owned storage stays live.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                forward()
        s.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=s):
            self.outputs = forward()
        torch.cuda.current_stream().wait_stream(s)

    @torch.no_grad()
    def _copy(self, batch):
        if (
            batch.shape != tuple(self.raw.shape)
            or batch.dtype != np.uint8
            or not batch.flags.c_contiguous
        ):
            raise ValueError(f"Requires contiguous uint8 CT {tuple(self.raw.shape)}")
        self.raw.copy_(torch.from_numpy(batch))
        if self.lut is None:
            self.input.copy_(
                self.atlas.normalize_ct(self.raw[:, None], mode="zscore_nonzero")[:, 0]
            )
        else:
            self.input.copy_(torch.from_numpy(self.lut.tables(batch)))

    @torch.no_grad()
    def audit_lut(self, batch):
        """Untimed comparison before accepting a new CUDA normalization path."""
        if self.lut is None:
            raise ValueError("No LUT configured")
        self._copy(batch)
        candidate = lookup(self.raw, self.input)
        stock = self.atlas.normalize_ct(self.raw[:, None], mode="zscore_nonzero")[:, 0]
        if not torch.equal(candidate.view(torch.int32), stock.view(torch.int32)):
            raise ValueError("CUDA normalization bit mismatch")

    @torch.no_grad()
    def __call__(self, batch):
        self._copy(batch)
        self.graph.replay()
        return {k: value.cpu().numpy() for k, value in self.outputs.items()}
