import unittest
from unittest.mock import Mock, patch

import numpy as np

from vesuvius_unroll.benchmark import ink_pair, overlap


class AgreementTests(unittest.TestCase):
    def test_ct_join_uses_unrestricted_nearest_neighbors(self):
        source = np.zeros((1, 9, 3), "f4")
        source[0, ::4, 0] = [127, 383, 639]
        valid = np.ones(source.shape[:2], dtype=bool)
        target = source.copy()
        target[0, ::4, 0] += [1, 7, 1]
        regions = overlap.distance((source, valid), (target, valid), join=256)[
            "z_bands"
        ]
        self.assertEqual([r["within_six"] for r in regions], [1, 0, 1])

    def test_max_window_and_mask_edges(self):
        from vesuvius_unroll.benchmark.max_count import retained, summary

        mask = np.zeros((12, 12, 12), bool)
        mask.flat[:9] = True
        self.assertTrue(retained([0, 0, 0], mask))
        self.assertFalse(retained([1, 1, 1], mask))
        boxes = np.zeros((3, 6), "i4")
        boxes[:, -1] = [0, 1, 1]
        rows = summary(boxes, np.array([192**3, 7077, 7078]))
        self.assertEqual(rows, [dict(slab=0, candidate=3, coarse=2, active=1)])

    def test_native_precision_and_batch(self):
        from vesuvius_unroll.wsm.predict import profile

        self.assertEqual(profile("auto", "cpu"), (4, "fp32"))
        torch = Mock()
        gpu = torch.cuda
        gpu.is_bf16_supported.return_value = (
            True  # Includes emulation on recent PyTorch
        )
        with patch.dict("sys.modules", {"torch": torch}):
            gpu.get_device_capability.return_value = (7, 5)
            gpu.get_device_name.return_value = "Tesla T4"
            self.assertEqual(profile("auto", "cuda"), (2, "fp16"))
            with self.assertRaises(ValueError):
                profile("sm80", "cuda")
            gpu.get_device_name.return_value = "other"
            with self.assertRaises(ValueError):
                profile("auto", "cuda")
            gpu.get_device_capability.return_value = (8, 9)
            self.assertEqual(profile("auto", "cuda"), (4, "bf16"))

    def test_ct_distance_ignores_packing_and_missing_positions(self):
        points = np.zeros((1, 5, 3), "f4")
        points[0, 4, 0] = 7
        first = (points, np.array([[True, False, False, False, True]]))
        second = (points[:, ::-1], np.array([[True, False, False, False, False]]))
        a = overlap.distance(first, second)
        self.assertEqual((a["queries"], a["within_one"], a["within_six"]), (2, 1, 1))
        self.assertEqual(overlap.distance(second, first)["within_one"], 1)

    def test_block_translation_and_partial_edges(self):
        def blocks(m):
            return {
                (j // 3, i // 4): m[j : j + 3, i : i + 4]
                for j in range(0, len(m), 3)
                for i in range(0, m.shape[1], 4)
            }

        a = np.arange(10 * 11).reshape(10, 11) / 128
        b = a[1:, 3:].copy()
        b[4, 4] = -1
        with patch.object(ink_pair, "load", lambda item: item):
            for x, y, d in ((a, b, (1, 3)), (b, a, (-1, -3))):
                regions = ink_pair.pairs(blocks(x), blocks(y), d, (3, 4))
                r = ink_pair.measure(regions, int((x >= 0).sum()), int((y >= 0).sum()))
                self.assertEqual(r["joint"], b.size - 1)
                self.assertAlmostEqual(r["support_iou"], (b.size - 1) / a.size)
                self.assertEqual(r["mae"], 0)
                self.assertAlmostEqual(r["pearson"], 1)

    def test_joint_only(self):
        regions = [(np.array([-1, 0, 1, 1]), np.array([0, 1, 0, -1]))]
        r = ink_pair.measure(regions, 3, 3)
        self.assertEqual((r["mae"], r["pearson"], r["support_iou"]), (1, -1, 0.5))
        with self.assertRaises(ValueError):
            ink_pair.measure([], 1, 1)

    def test_matched_max_windows(self):
        from vesuvius_unroll.benchmark.max_wsm import plan, windows, SIZE, SHAPE

        all_points = set()
        for shift in plan.OFFSETS:
            grid = windows(shift)
            self.assertEqual(len(grid), 32)
            for p in grid.values():
                self.assertTrue(all(0 <= i <= n - SIZE for i, n in zip(p, SHAPE)))
                self.assertTrue(all((i - j) % 154 == 0 for i, j in zip(p, shift)))
                all_points.add(tuple(p))
        self.assertEqual(len(all_points), 128)

    def test_weighted_error_is_independent_of_global_turn(self):
        from vesuvius_unroll.geometry.solve import loss, EDGE

        edges = np.array([(0, 1, 1, 3.0), (0, 2, 1, 2.0), (1, 2, 1, 1.0)], dtype=EDGE)
        y = np.array([3, 4, 4], dtype="i4")
        self.assertEqual(loss(edges, y), 1.0)
        self.assertEqual(loss(edges, y + 5), 1.0)
        self.assertEqual(loss(edges, y[::-1]), 9.0)
