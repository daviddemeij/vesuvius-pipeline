"""CPU parity for both WSM implementations. Set WSM_TEST_CHECKPOINT for real weights."""

import hashlib
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "timm", "einops")),
    "needs the WSM extra",
)
class HeadParity(unittest.TestCase):
    def test_exact_pooled_fields(self):
        import torch
        from vesuvius_unroll.io import sha
        from vesuvius_unroll.models import WSM, EMA
        from vesuvius_unroll.wsm.kernels.graph import projections
        from vesuvius_unroll.wsm.vendor import model, cpu_model, checkpoint, low_memory

        weights = os.environ.get("WSM_TEST_CHECKPOINT")
        if weights:
            self.assertIn(sha(Path(weights)), (EMA, WSM))
        side = 64 if weights else 32
        state = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, state)
        torch.set_num_threads(min(2, os.cpu_count() or 1))
        x = torch.randint(
            20,
            210,
            (1, 1, side, side, side),
            dtype=torch.uint8,
            generator=torch.Generator().manual_seed(1667),
        )
        x[..., : side // 4 + 1] = 0

        @torch.no_grad()
        def verify(network, short):
            out = network(x, ap97_only=short)
            if short:
                self.assertEqual(set(out), {"base_96", "phasor_delta_96", "band"})
            else:
                self.assertIn("Q", out)
                self.assertIn("phi_192", out)
            return {
                name: hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()
                for name, value in projections((x[:, 0] > 0).float(), out).items()
            }

        for architecture in [model.AtlasV9Model, cpu_model.AtlasV9Model]:
            # Exercise the CUDA model's Python path without needing a GPU.
            # Real CUDA graphs must separately match a full eager pass.
            with (
                self.subTest(model=architecture.__module__),
                torch.random.fork_rng(devices=[]),
            ):
                if weights:
                    with patch.object(cpu_model, "AtlasV9Model", architecture):
                        net, _ = checkpoint.load_atlas_checkpoint(
                            weights, torch.device("cpu")
                        )
                else:
                    torch.default_generator.manual_seed(1667)
                    net = architecture(
                        init_backbone="none", pooled_phasor_grid=16
                    ).eval()
                if architecture is not model.AtlasV9Model:
                    low_memory.enable_low_memory(net, self_check=False)
                with torch.no_grad(), self.assertRaises(ValueError):
                    net(x, phase_only=True, ap97_only=True)
                expected = verify(net, False)
                with patch.object(
                    net.heads["Q"], "forward", side_effect=AssertionError
                ):
                    self.assertEqual(verify(net, True), expected)
                del net
