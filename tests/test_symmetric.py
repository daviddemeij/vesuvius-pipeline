"""Controls for the second fit and its no-new-cuts crease correction."""

from dataclasses import replace
import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from vesuvius_unroll import plan, verify
from vesuvius_unroll.benchmark import matched, max846
from vesuvius_unroll.geometry import regrid
from vesuvius_unroll.geometry.measured import source_layout
from vesuvius_unroll.io import atomic, sha


def sheet(h=3, w=3):
    y, x = np.indices((h, w), dtype="f4")
    return np.stack((8 * y, np.full_like(x, 40), 8 * x), axis=-1), np.ones((h, w), bool)


def adjust(p, m, work):
    return regrid.native().ridge(
        *m.shape, p.ctypes.data, m.ctypes.data, work.ctypes.data, 3.5
    )


class SymmetricTest(unittest.TestCase):
    def test_exact_plane_and_repeat(self):
        p, m = sheet(35, 51)
        fit = regrid.Fit()
        q = regrid.fair(p, m, after=False, config=fit)
        field, n = regrid.fit(q, m, fit)
        self.assertEqual(n, 0)
        np.testing.assert_array_equal(field, 0)
        xyz, mask, ids, _ = regrid.sample(q, m, field, fit.step)
        stats = {}
        result = regrid.fair(xyz, mask, after=True, config=fit, diagnostics=stats)
        self.assertEqual(stats["crease_moves"], 0)
        np.testing.assert_array_equal(ids[mask], np.arange(m.size))
        np.testing.assert_allclose(result[mask], p[m], atol=1e-5)
        with self.assertRaises(ValueError):
            replace(fit, robust=False).validate()

    def test_repair_reversed_cell_before_sampling(self):
        p, m = sheet(24, 30)
        displacement = np.zeros((13, 16, 2), "f4")
        displacement[6, 8] = [5, -4]
        native = regrid.native()
        n = native.guard_symmetric(13, 16, 2.0, displacement.ctypes.data, 0.16)
        self.assertGreater(n, 0)
        u = np.diff(displacement, axis=1) + [2, 0]
        v = np.diff(displacement, axis=0) + [0, 2]
        for x in (u[:-1, :], u[1:, :]):
            for y in (v[:, :-1], v[:, 1:]):
                jac = x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]
                self.assertGreaterEqual(float(jac.min()), 0.16 * 4 - 1e-5)
        _, valid, ids, _ = regrid.sample(p, m, displacement, 2)
        np.testing.assert_array_equal(valid, ids >= 0)

    def test_correction_is_bounded_and_improves_a_planar_kink(self):
        p, m = sheet()
        p[1, 1] += [2.5, 0, 4.35]
        q = p.copy()
        self.assertEqual(adjust(p, m, q), 1)
        self.assertLess(
            np.linalg.norm(q[1, 1] - [8, 40, 8]), np.linalg.norm(p[1, 1] - [8, 40, 8])
        )
        self.assertLessEqual(np.linalg.norm(q[1, 1] - p[1, 1]), 2)
        np.testing.assert_array_equal(p[..., 1], q[..., 1])
        edge = m.copy()
        edge[1, 1] = False
        np.testing.assert_array_equal(p[edge], q[edge])

    def test_hard_cuts_are_not_closed(self):
        for length in (0.0, 3.9, 4.0, 16.0, 17.7):
            p, m = sheet()
            p[1, 2, 2] = 8 + length
            q = p.copy()
            self.assertEqual(adjust(p, m, q), 0)
            np.testing.assert_array_equal(p, q)

    def test_cut_on_perimeter_or_missing_diagonal(self):
        p, m = sheet()
        p[1, 1] += [2.5, 0, 4.35]
        for missing in (False, True):
            source = p.copy()
            if missing:
                m[0, 0] = False
            else:
                source[0, 0, 2] -= 10
            q = p.copy()
            self.assertEqual(adjust(source, m, q), 0)
            np.testing.assert_array_equal(q, p)

    def test_holes_determinism_and_normals(self):
        p, m = sheet(58, 79)
        p[..., 1] += np.sin(p[..., 2] / 30) * 8
        p[..., 2] *= 1.1
        m[18:23, 30:42] = False
        p[~m] = np.nan
        cfg = regrid.Fit()
        a = regrid.fair(p, m, after=False, config=cfg)
        field, n = regrid.fit(a, m, cfg)
        again, count = regrid.fit(a, m, cfg)
        np.testing.assert_array_equal(again, field)
        self.assertEqual(count, n)
        normals = np.zeros_like(p)
        normals[..., 1] = 1
        xyz, valid, ids, _, encoded = regrid.sample(
            a, m, field, cfg.step, normals=normals
        )
        self.assertTrue(m.ravel()[ids[valid]].all())
        self.assertTrue(np.isfinite(xyz[valid]).all())
        np.testing.assert_array_equal(encoded[..., 1][valid], 127)

    def test_frame_inference_requires_the_exact_historical_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layout.json"
            spec = dict(
                shape=[1804, 101329],
                chunks=[f"map-{x:06d}.npz" for x in range(0, 101329, 2048)],
            )
            path.write_text(json.dumps(spec))
            known = json.loads(verify.REFERENCE.read_bytes())["layout"]["."]
            with patch("vesuvius_unroll.fingerprints.tree", return_value=known) as tree:
                result = source_layout(path.parent, plan.B)
                self.assertEqual(result["volume_zyx"], list(plan.B.volume))
                self.assertEqual(json.loads(path.read_bytes()), spec)
                tree.return_value = "wrong"
                with self.assertRaisesRegex(ValueError, "historical"):
                    source_layout(path.parent, plan.B)
                with self.assertRaisesRegex(ValueError, "CT frame"):
                    source_layout(path.parent, plan.A)
                path.write_text(json.dumps(dict(spec, voxel_um=plan.B.pitch)))
                with self.assertRaisesRegex(ValueError, "CT frame"):
                    source_layout(path.parent, plan.B)

    def test_pairing_rejects_stale_encoded_report_and_changed_maps(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            folder = Path("layout")
            atomic(folder / "inputs.json", {"map": "expected"})
            receipt = dict(
                scroll="PHerc0846B",
                layout=sha(folder / "inputs.json"),
                regrid={"id": 1},
            )
            atomic("audit.json", dict(receipt=receipt))
            atomic("public.json", dict(source=max846.PINS))
            atomic("regrid.json", dict(receipt, scroll="PHerc1667"))
            args = [
                "matched",
                "reference",
                "layout",
                "public.json",
                "audit.json",
                "pairs.json",
                "--baked",
            ]
            with (
                patch("sys.argv", args),
                patch.object(max846, "checked_layout", return_value=receipt),
                patch.object(
                    max846, "ours", return_value=(None, None, {"map": "changed"})
                ),
            ):
                with self.assertRaisesRegex(ValueError, "Different derivative"):
                    matched.main()
                atomic("regrid.json", receipt)
                with self.assertRaisesRegex(ValueError, "maps changed"):
                    matched.main()
            self.assertFalse(Path("pairs.json").exists())
