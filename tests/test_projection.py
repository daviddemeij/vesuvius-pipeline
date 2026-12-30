"""Bit-exact CPU projection at measured and tentative lattice centers."""

import os
import unittest
from unittest.mock import patch

import numpy as np

with patch.dict(os.environ, VESUVIUS_SCROLL="PHerc0846B"):
    from vesuvius_unroll import export


def lattice(height, width, seed):
    rng = np.random.default_rng(seed)
    grid = np.zeros((height, width), export.DTYPE)
    y, x = np.indices(grid.shape)
    grid["zyx"] = np.stack([y * 28, x * 28, y + x], axis=-1)
    grid["normal"] = rng.integers(-127, 128, (*grid.shape, 3))
    grid["shift"] = rng.integers(-30, 31, (*grid.shape, 2))
    grid["status"] = 1
    return grid


class TestProjection(unittest.TestCase):
    def assert_exact(self, grid, x, y):
        expected = export._project_numpy(grid, x, y)
        with patch.object(export, "_project_numpy", side_effect=AssertionError):
            result = export.project(grid, x, y)
        for actual, ref in zip(result, expected, strict=True):
            self.assertEqual(actual.dtype, np.float32)
            self.assertEqual(actual.shape, ref.shape)
            # Covers NaNs, signed zeros, normals and the last bit of positions.
            self.assertEqual(actual.tobytes(), ref.tobytes())
        return result

    def test_strided_queries_holes_normals_and_recoveries(self):
        grid = lattice(172, 212, 846)
        grid["status"][::3] = 2
        grid["status"][::7, 1::9] = 0
        grid["zyx"][grid["status"] == 0] = 65535
        grid["normal"][::8] = 0
        grid["shift"][::5] = 0
        grid["shift"][::11] = (43, 0)
        grid["shift"][::13] = (0, -43)
        y, x = np.indices((170, 210), dtype="i4") + 1
        zyx, _ = self.assert_exact(grid, x[:, ::-1], y[:, ::-1])
        self.assertTrue(np.isnan(zyx).any())
        self.assertTrue(np.isfinite(zyx).any())

    def test_batch_wide_stopping(self):
        # The last center needs more Newton steps than the first 8192.
        # Independently stopping the blocks would change the first normal.
        grid = lattice(3, 7, 23)
        x = np.ones(8193, dtype=np.int64)
        x[-1] = 5
        y = np.ones_like(x)
        _, together = self.assert_exact(grid, x, y)
        _, alone = self.assert_exact(grid, x[:1], y[:1])
        self.assertNotEqual(alone[0].tobytes(), together[0].tobytes())

    def test_rejection_thresholds(self):
        grid = lattice(5, 6, 1667)
        grid["shift"] = (-32, -32)
        grid["normal"] = (0, 0, 127)
        grid["zyx"] = 0
        x = y = np.array([2])
        for offset in (72, 73):
            # A change of 1 in the stored quarter-voxel coordinates switches
            # an axial or diagonal neighbor across the exact distance limit.
            grid["zyx"][2, 3] = (offset, 0, 0)
            grid["zyx"][3, 3] = (offset, 72, 0)
            self.assert_exact(grid, x, y)
        grid["normal"][3, 2, 2] = -127
        self.assert_exact(grid, x, y)

    def test_fallbacks(self):
        grid = lattice(7, 8, 1667)
        x = np.array([2, 1, 4], "u2")
        y = np.array([3, 1, 2], "u2")
        reference = export._project_numpy
        with patch.object(export, "_center_kernel", return_value=None):
            fallback = export.project(grid, x, y)
        for a, b in zip(fallback, reference(grid, x, y), strict=True):
            self.assertEqual(a.tobytes(), b.tobytes())
        with patch.object(export, "_project_numpy", wraps=reference) as slow:
            export.project(grid[:, ::-1], x, y)
            export.project(grid, x + 0.125, y)
            export.project(grid, x[:1], y)
            grid["shift"] = (48, 0)
            export.project(grid, x, y)
            with self.assertRaisesRegex(ValueError, "one-cell halo"):
                export.project(grid, x * 0, y)
            self.assertEqual(slow.call_count, 5)
