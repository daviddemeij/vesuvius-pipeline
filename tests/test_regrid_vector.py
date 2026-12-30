"""Verify that the NEON sweeps preserve every bit of a symmetric geometry fit."""

from pathlib import Path
import platform
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from vesuvius_unroll.geometry import regrid


def warped_strip(width):
    y, x = np.indices((43, width), dtype="f4")
    points = np.stack(
        (
            7.7 * y + 0.3 * x - 180,
            5 * np.sin(y / 4) + 2 * np.cos(x / 3),
            8.5 * x + 1.5 * np.sin(y / 3) - 200,
        ),
        axis=-1,
    )
    # Ragged sides, a hole, and a discontinuity across otherwise valid sites.
    mask = (x >= y % 4) & (x < width - y % 5)
    mask[9:17, 7:14] = False
    mask[23::3, 5::9] = False
    points[20:, width // 2 :, 1] += 60
    points[~mask] = [-0.0, -1.0, np.nan]
    return points, mask


def symmetric(library, points, mask):
    cfg = regrid.Fit()
    with patch.object(regrid, "native", return_value=library):
        pre = regrid.fair(points, mask, after=False)
        field, passes = regrid.fit(pre, mask, cfg)
        xyz, valid, ids, origin = regrid.sample(pre, mask, field, cfg.step)
        post = regrid.fair(xyz, valid, after=True)
    return pre, field, xyz, valid, ids, post, passes, origin


@unittest.skipUnless(
    sys.byteorder == "little" and platform.machine().lower() in {"arm64", "aarch64"},
    "NEON regrid kernels require little-endian AArch64",
)
class VectorParityTests(unittest.TestCase):
    def test_symmetric_matches_scalar_including_masked_bytes(self):
        native = regrid.native()
        with tempfile.TemporaryDirectory() as work:
            src = Path(work) / "scalar.cpp"
            src.write_bytes(b"#define VESUVIUS_SCALAR\n" + regrid.SOURCE.read_bytes())
            with patch.object(regrid, "SOURCE", src):
                # Compile with the same flags without replacing the cached library.
                scalar = regrid.native.__wrapped__()
        self.assertIsNot(native, scalar)

        # Exercise both colors at vector boundaries and the scalar remainder.
        for width in (33, 37, 65, 71, 79, 87):
            with self.subTest(width=width):
                points, mask = warped_strip(width)
                expected = symmetric(scalar, points.copy(), mask.copy())
                actual = symmetric(native, points.copy(), mask.copy())
                pre, field, xyz, valid, ids, post, passes, origin = actual
                self.assertTrue(np.any(pre[mask] != points[mask]))
                np.testing.assert_array_equal(
                    pre[~mask].view("u1"), points[~mask].view("u1")
                )
                self.assertGreater(float(np.abs(field).max()), 0.1)
                self.assertTrue(np.any(post[valid] != xyz[valid]))
                np.testing.assert_array_equal(ids >= 0, valid)
                self.assertTrue(mask.ravel()[ids[valid]].all())
                self.assertEqual((passes, origin), expected[6:])
                # Byte views retain NaN payloads and the sign of zero.
                for a, b in zip(actual[:6], expected[:6], strict=True):
                    self.assertEqual(a.dtype, b.dtype)
                    np.testing.assert_array_equal(a.view("u1"), b.view("u1"))
