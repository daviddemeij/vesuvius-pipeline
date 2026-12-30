"""Small independent controls for surface flattening and the inverse map."""

from dataclasses import replace
import unittest

import numpy as np

from vesuvius_unroll.geometry import regrid
from vesuvius_unroll.benchmark.regrid import occupancy, supported_runs
from vesuvius_unroll.benchmark.shear import measure


def flat(h, w):
    y, x = np.indices((h, w), dtype="f4")
    return np.stack((16 + 8 * y, np.full_like(y, 10), 8 * x + 24), axis=-1)


class RegridTests(unittest.TestCase):
    def setUp(self):
        self.p = flat(41, 58)
        self.m = np.ones(self.p.shape[:2], dtype=bool)

    def test_identity_across_invalid_sites_and_partial_blocks(self):
        self.m[12:22, 8:29] = False
        self.p[~self.m] = np.nan
        f, passes = regrid.fit(self.p, self.m)
        np.testing.assert_array_equal(f, 0)
        self.assertEqual(passes, 0)
        q, valid, source, (y, x) = regrid.sample(self.p, self.m, f, regrid.Fit().step)
        self.assertEqual((y, x), (-1, -1))
        np.testing.assert_array_equal(source[valid], np.flatnonzero(self.m))
        np.testing.assert_array_equal(source[~valid], -1)
        np.testing.assert_array_equal(q[valid], self.p[self.m])
        self.assertEqual(occupancy(self.m, source), self.m.sum())

    def test_shared_edge_has_one_owner_for_sub_ulp_displacements(self):
        # With cell-relative rounding the first mask silently lost three
        # points and the second triggered two claims for the same pixel.
        p = flat(5, 5)
        m = np.ones(p.shape[:2], dtype=bool)
        for shifts in ([0, 1], [10, -11]):
            f = np.zeros((4, 4, 2), "f4")
            f[1, :2, 1] = np.asarray(shifts) * 2.0**-55
            for field in (f, f.transpose(1, 0, 2)[..., ::-1]):
                q, valid, source, _ = regrid.sample(p, m, field, 2)
                np.testing.assert_array_equal(source[valid], np.arange(25))
                np.testing.assert_array_equal(q[valid], p[m])

    def test_affine_inverse_and_translation(self):
        # A non-integral horizontal translation plus a stretch in U.
        f = np.zeros((11 + 1, 15 + 1, 2), "f4")
        f[:, :, 0] = 0.125 * (np.arange(16) * 4) + 1.25
        f[:, :, 1] = -2.0
        q, valid, source, (y, x) = regrid.sample(self.p, self.m, f, 4)
        iy, ix = np.nonzero(valid)
        sy = iy + y + 2
        sx = (ix + x - 1.25) / 1.125
        np.testing.assert_array_equal(source[valid], sy * 58 + np.floor(sx + 0.5))
        np.testing.assert_allclose(q[valid, 0], 16 + 8 * sy, atol=1e-4)
        np.testing.assert_allclose(q[valid, 2], 24 + 8 * sx, atol=1e-4)
        self.assertLess(occupancy(self.m, source), valid.sum())

    def test_small_sheet_fit_and_repeat(self):
        p = self.p.copy()
        p[..., 2] *= 1.15
        f, _ = regrid.fit(p, self.m)
        self.assertTrue(np.array_equal(f, regrid.fit(p, self.m)[0]))
        q, m, ids, _ = regrid.sample(p, self.m, f, regrid.Fit().step)
        ok = m[:, 1:] & m[:, :-1]
        lengths = np.linalg.norm(np.diff(q, axis=1)[ok], axis=1)
        self.assertLess(np.median(np.abs(lengths / 8 - 1)), 0.01)
        self.assertGreater(m.sum(), self.m.sum())
        self.assertLessEqual(occupancy(self.m, ids), self.m.sum())

    def test_cut_does_not_blend(self):
        self.p[:, 26:, 1] += 100
        f = np.zeros((12, 16, 2), "f4")
        f[..., 0] = 0.25
        q, valid, _, _ = regrid.sample(self.p, self.m, f, 4)
        np.testing.assert_array_equal(np.unique(q[valid, 1]), [10, 110])

    def test_symmetric_keeps_mask_and_cuts(self):
        original = self.p.copy()
        original[:, 25:, 1] += 90
        original[15, 20, 1] += 1.5
        mask = self.m.copy()
        mask[30, 20] = False
        original[30, 20] = np.nan
        for after, cap in ((False, 0.7), (True, 0.25)):
            q = regrid.fair(original, mask, after=after)
            self.assertTrue(np.isnan(q[30, 20]).all())
            np.testing.assert_array_equal(q[:, 24:26], original[:, 24:26])
            self.assertTrue(np.isfinite(q[mask]).all())
            self.assertLessEqual(
                abs(float(q[15, 20, 1] - original[15, 20, 1])), cap + 1e-5
            )
            self.assertLess(q[15, 20, 1], original[15, 20, 1])
            np.testing.assert_array_equal(q, regrid.fair(original, mask, after=after))

    def test_symmetric_plane_is_fixed_and_stretch_improves(self):
        spec = regrid.Fit()
        for after in (False, True):
            np.testing.assert_allclose(
                regrid.fair(self.p, self.m, after=after), self.p, atol=1e-5
            )
        p = self.p.copy()
        p[..., 2] *= 1.12
        first = regrid.fair(p, self.m, after=False)
        field, _ = regrid.fit(first, self.m, spec)
        np.testing.assert_array_equal(field, regrid.fit(first, self.m, spec)[0])
        q, ok, ids, _ = regrid.sample(first, self.m, field, spec.step)
        last = regrid.fair(q, ok, after=True)
        self.assertTrue(self.m.ravel()[ids[ok]].all())
        valid = ok[:, :-1] & ok[:, 1:]
        lengths = np.linalg.norm(np.diff(last, axis=1)[valid], axis=1)
        self.assertLess(np.median(np.abs(lengths / 8 - 1)), 0.02)

    def test_half_tie_and_nearest_support(self):
        f = np.zeros((12, 16, 2), "f4")
        for offset, col in (
            (np.nextafter(np.float32(-0.5), np.float32(0)), 3),
            (-0.5, 4),
        ):
            f[..., 0] = offset
            _, valid, source, (y, x) = regrid.sample(self.p, self.m, f, 4)
            self.assertTrue(valid[3 - y, 3 - x])
            self.assertEqual(source[3 - y, 3 - x], 3 * 58 + col)

    def test_bad_far_corner_does_not_blend(self):
        # A diagonal inside the radius can be on a different layer, or
        # fold through the other two vertices with all four sides regular.
        f = np.full((12, 16, 2), -0.25, "f4")
        for offset in ((8, 15, 8), (1, 5, 1)):
            self.p[11, 11] = self.p[10, 10] + offset
            q, m, _, (y, x) = regrid.sample(self.p, self.m, f, 4)
            self.assertTrue(m[10 - y, 10 - x])
            self.assertEqual(q[10 - y, 10 - x, 1], 10)

    def test_compression_across_a_hole(self):
        source = np.ones((3, 10), bool)
        ids = np.arange(30, dtype="i4").reshape(3, 10)[:, [0, 1, 2, 3, 5, 6, 7]]
        q = flat(3, 10)[:, [0, 1, 2, 3, 5, 6, 7]]
        q[..., 2] *= 0.75
        self.assertEqual(supported_runs(q, ids, source, 6)["along"]["supported"], 3)
        source[1, 4] = False
        self.assertEqual(
            supported_runs(q, ids, source, 6)["along"],
            dict(regular=3, supported=2, rejected_edges=1),
        )
        source[:] = False
        source[0, 0] = source[1, 1] = True
        diagonal = np.array([[0, 11]], dtype="i4")
        self.assertEqual(
            supported_runs(q[:1, :2], diagonal, source, 1)["along"]["supported"], 0
        )
        source[0, 1] = True
        self.assertEqual(
            supported_runs(q[:1, :2], diagonal, source, 1)["along"]["supported"], 1
        )

    def test_shear_and_strict_edges(self):
        self.assertEqual(measure(self.p, self.m)["p99"], 0)
        # Every row step makes a 60-degree angle with the horizontal.
        self.p[..., 2] += self.p[..., 0] / np.sqrt(3.0)
        self.m[16, 10] = False
        self.assertEqual(
            measure(self.p, self.m), dict(quads=40 * 57 - 4, median=30, p95=30, p99=30)
        )
        p = flat(2, 2)
        for side in (4, 16):
            p[:, 1, 2] = p[:, 0, 2] + side
            with self.assertRaisesRegex(ValueError, "Missing regular"):
                measure(p, np.ones((2, 2), bool))

    def test_refuse_fold_and_bad_input(self):
        f = np.zeros((12, 16, 2), "f4")
        f[5, 6, 0] = 5
        with self.assertRaisesRegex(ValueError, "determinant"):
            regrid.sample(self.p, self.m, f, 4)
        passes = regrid.native().guard_symmetric(12, 16, 4.0, f.ctypes.data, 0.16)
        self.assertGreater(passes, 0)
        regrid.sample(self.p, self.m, f, 4)
        f[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            regrid.sample(self.p, self.m, f, 4)
        with self.assertRaises(ValueError):
            regrid.fit(self.p, self.m, replace(regrid.Fit(), step=0))
        self.p[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            regrid.fit(self.p, self.m)

    def test_strided_observations_and_extrema(self):
        p = self.p[::-1, ::-1]
        m = self.m[::-1, ::-1]
        for value in (np.nan, np.inf, -np.inf, 32768, -32768):
            p[23, 16, 1] = value
            with self.assertRaisesRegex(ValueError, "source positions"):
                regrid.check(p, m)
            m[23, 16] = False
            xyz, mask = regrid.check(p, m)
            self.assertTrue(xyz.flags.c_contiguous and mask.flags.c_contiguous)
            m[23, 16] = True
        p[23, 16, 1] = np.nextafter(np.float32(32768), np.float32(0))
        f = np.zeros((12, 16, 2), "f4")[:, ::-1]
        for axis in (0, 1):
            for value in (np.nan, np.inf, -np.inf, 200000, -200000):
                f[6, 9, axis] = value
                with self.assertRaisesRegex(ValueError, "displacement"):
                    regrid.sample(p, m, f, 4)
                f[6, 9, axis] = 0

    def test_parallel_rows_count_all_opposed_normals(self):
        h, w = 289, 129
        p = flat(h, w)
        m = np.ones((h, w), bool)
        n = np.zeros_like(p)
        n[..., 1] = 1 - 2 * ((np.arange(w) // 16) % 2)
        f = np.zeros((146, 66, 2), "f4")
        f[..., 0] = 0.25
        for _ in range(3):
            stats = {}
            q, v, ids, origin, normals = regrid.sample(
                p, m, f, 2, normals=n, diagnostics=stats
            )
            # At each stripe boundary the sample would blend opposite normals.
            # Retain exactly the nearest measured center instead.
            self.assertEqual(stats, dict(opposite_neighbors=h * 8, nearest_fallbacks=0))
            self.assertEqual(origin, (-1, -1))
            self.assertEqual(int(v.sum()), h * (w - 1))
            np.testing.assert_array_equal(
                ids[v], np.arange(h * w).reshape(h, w)[:, 1:].ravel()
            )
            np.testing.assert_array_equal(normals[v], (127 * n[:, 1:]).reshape(-1, 3))
            np.testing.assert_array_equal(q[1 : h + 1, 17 : w + 1 : 16], p[:, 16::16])

    def test_global_overlap(self):
        # Wrap a coarse rectangular strip more than once around a circle.
        # All local Jacobians are positive but the outer perimeter crosses.
        j, i = np.indices((12, 16), dtype="f4")
        a = i * 0.5
        f = np.stack(
            ((28 - j) * np.cos(a) - i * 4, (28 - j) * np.sin(a) - j * 4), axis=2
        )
        with self.assertRaisesRegex(ValueError, "boundary"):
            regrid.sample(self.p, self.m, f, 4)
