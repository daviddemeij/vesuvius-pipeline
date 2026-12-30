"""Integration controls for resampled layouts before loading any scan or GPU."""

from pathlib import Path
import contextlib
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from vesuvius_unroll import plan
from vesuvius_unroll.geometry import bake, regrid
from vesuvius_unroll.io import bind_layout


def grid(h=14, w=29):
    y, x = np.indices((h, w), dtype="f4")
    p = np.stack([20 + 8 * y, np.full_like(x, 7), 20 + 8 * x], axis=-1)
    m = np.ones((h, w), bool)
    n = np.zeros_like(p)
    n[..., 1] = 1
    flags = np.zeros((h, w, 2), "u1")
    flags[..., 0] = 3
    return p, m, n, flags


class BakeTests(unittest.TestCase):
    def test_signed_normals_and_occlusion(self):
        p, m, n, flags = grid()
        n[:, 12:] *= -1
        p[:, 12:, 1] += 5
        m[4, 6] = False
        f, _ = regrid.fit(p, m)
        f[:] = (0.25, 0)
        q, valid, ids, (oy, ox), normal = regrid.sample(
            p, m, f, regrid.Fit().step, normals=n
        )
        self.assertTrue(valid[4 - oy, 12 - ox])
        self.assertFalse(valid[4 - oy, 6 - ox])
        self.assertEqual(q[4 - oy, 12 - ox, 1], 12)
        np.testing.assert_array_equal(normal[4 - oy, 12 - ox], [0, -127, 0])
        np.testing.assert_array_equal(normal[4 - oy, 11 - ox], [0, 127, 0])
        np.testing.assert_array_equal(normal[~valid], 0)
        tags = bake.pack(q, valid, ids, normal, flags, plan.A.volume)
        np.testing.assert_array_equal(tags["g"], valid * 3)
        # A positive 0.25-cell translation puts the first output column
        # outside the field, which has no support before the first knot.
        self.assertFalse(valid[:, -ox].any())
        expected = m.copy()
        expected[:, 0] = False
        np.testing.assert_array_equal(
            tags["source_id"][valid], np.flatnonzero(expected)
        )
        np.testing.assert_array_equal(tags["zyx"][~valid], 65535)
        n[1, 2] = 0
        with self.assertRaisesRegex(ValueError, "unit normals"):
            regrid.sample(p, m, f, regrid.Fit().step, normals=n)

    def test_crease_uses_actual_position_and_normal(self):
        p, m, n, _ = grid()
        n[4, 5] = (0, 0, 1)
        n[5, 4] = (0, 0, -1)
        n[5, 5] = (1, 0, 0)
        f, _ = regrid.fit(p, m)
        f[:] = (-0.49, -0.49)
        stats = {}
        q, valid, _, (oy, ox), normal = regrid.sample(
            p, m, f, regrid.Fit().step, normals=n, diagnostics=stats
        )
        self.assertGreater(stats["nearest_fallbacks"], 0)
        self.assertTrue(valid[4 - oy, 4 - ox])
        np.testing.assert_array_equal(q[4 - oy, 4 - ox], p[4, 4])
        np.testing.assert_array_equal(normal[4 - oy, 4 - ox], [0, 127, 0])

    def test_refuse_out_of_range(self):
        p, m, n, flags = grid()
        ids = np.arange(m.size, dtype="i4").reshape(m.shape)
        normals = (127 * n).astype("i1")
        flags[2, 3, 0] = 1
        with self.assertRaisesRegex(ValueError, "grade"):
            bake.pack(p, m, ids, normals, flags, plan.B.volume)
        flags[2, 3, 0] = 3
        p[2, 3, 2] = 18000
        with self.assertRaisesRegex(ValueError, "range"):
            bake.pack(p, m, ids, normals, flags, plan.B.volume)

    def test_identity_across_stripes_and_receipts(self):
        for scroll in ("PHerc0846B", "PHerc1667"):
            with (
                tempfile.TemporaryDirectory() as work,
                contextlib.chdir(work),
                patch.dict(os.environ, VESUVIUS_SCROLL=scroll, VESUVIUS_GRID="four"),
            ):
                p, m, n, flags = grid(5, 2056)
                # Break the long synthetic row into planar pieces within
                # both CT frames. The seam at column 2048 stays intact.
                p[..., 2] %= 3200
                m[1, 2047] = False
                flags[1, 2048] = [2, 1]
                cfg = regrid.Fit()
                field, passes = regrid.fit(p, m, cfg)
                result = regrid.sample(p, m, field, cfg.step, normals=n)
                spec = dict(
                    volume_zyx=plan.current().volume,
                    voxel_um=plan.current().pitch,
                    pitch_cells=4.0,
                    order="rows increasing z",
                )
                folder = Path("layout")
                info = bake.write_layout(
                    folder,
                    spec,
                    dict(observations=int(m.sum())),
                    cfg,
                    field,
                    passes,
                    m.shape,
                    result,
                    flags,
                )
                self.assertEqual(info["distinct_origins"], m.sum())
                self.assertEqual(plan.layout_shape(), result[1].shape)
                pins = bind_layout(persist=False)
                self.assertFalse((folder / "inputs.json").exists())
                self.assertEqual(pins, bind_layout())
                self.assertEqual(
                    pins, json.loads((folder / "inputs.json").read_bytes())
                )
                with np.load(folder / "map-002048.npz") as data:
                    self.assertEqual(data["g"][2, 0], 0)
                    self.assertEqual(data["g"][2, 1], 2)
                    self.assertEqual(data["strict_two"][2, 1], 1)
                    self.assertEqual(data["source_id"][2, 1], 2056 + 2048)
                with patch.dict(
                    os.environ,
                    VESUVIUS_SCROLL="PHerc0846B"
                    if scroll == "PHerc1667"
                    else "PHerc1667",
                ):
                    with self.assertRaises(ValueError):
                        plan.layout_shape()
                (folder / "deformation.npz").write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "Resampled"):
                    bind_layout()
