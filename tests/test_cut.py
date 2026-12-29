import unittest

import numpy as np

from vesuvius_unroll.geometry.hub_cut import solve_local
from vesuvius_unroll.geometry.reference_cut import unit
from vesuvius_unroll.geometry.winding_cut import EDGE, CutError


class OutsideCutTest(unittest.TestCase):
    def compare(self, n, e, split):
        y = np.zeros(n, "i4")
        expected = []

        def verify(i, gain, up):
            change, mask = unit(y, e, split=split)
            self.assertEqual(gain, change)
            np.testing.assert_array_equal(up, mask)
            if gain > 0:
                expected.append(change)
                y[:] += mask

        actual, steps = solve_local(n, e, 12, progress=verify)
        np.testing.assert_array_equal(actual, y)
        self.assertEqual(steps, expected)

    def test_tied_and_disconnected(self):
        edges = np.array([(0, i, 0, 1.0) for i in range(1, 270)], EDGE)
        self.compare(300, edges, 16)

    def test_many_spokes(self):
        rng = np.random.default_rng(42)
        for size in (43, 107, 3210):
            edges = np.empty(4 * size, EDGE)
            edges["a"] = rng.integers(0, size, len(edges))
            edges["a"][:size] = 0
            edges["b"] = (edges["a"] + rng.integers(1, size, len(edges))) % size
            edges["k"] = rng.integers(-9, 10, len(edges))
            edges["k"][:size] = 0
            edges["w"] = rng.choice([1 / 8192, 0.5, 1.5, 5, 21.13, 112.0], len(edges))
            before = edges.copy()
            self.compare(size, edges, 16)
            self.compare(size, edges, 1024)
            np.testing.assert_array_equal(before, edges)

    def test_reject_large_capacity(self):
        e = np.array([(0, i, 0, 1000000.0) for i in range(1, 20)], EDGE)
        with self.assertRaises(CutError):
            solve_local(20, e, 4)

    def test_conditioned_trajectories(self):
        from vesuvius_unroll.geometry.winding_cut import DynamicCut

        rng = np.random.default_rng(863)
        sides = set()
        for _ in range(128):
            n = int(rng.integers(2, 45))
            e = np.empty(int(rng.integers(1, 200)), EDGE)
            e["a"] = rng.integers(0, n, len(e))
            e["a"][::3] = 0
            e["b"] = (e["a"] + rng.integers(1, n, len(e))) % n
            e["k"] = rng.integers(-7, 8, len(e))
            e["w"] = rng.choice([0.001, 0.5, 1, 1.5, 2, 5], len(e))
            y = rng.integers(-4, 5, n, dtype="i4")
            cut = DynamicCut(outside=True)
            try:
                for _ in range(12):
                    gain, move = unit(y, e, split=2)
                    actual, got = cut(y, e)
                    self.assertEqual(gain, actual)
                    np.testing.assert_array_equal(move, got)
                    if not gain:
                        break
                    sides.add(int(got[0]))
                    y += got
            finally:
                cut.close()
        self.assertEqual(sides, {0, 1})

    def test_relax_and_fallback(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from vesuvius_unroll.geometry.refine import relax

        e = np.array(
            [(i, i + 1, 0, 1.0) for i in range(51)]
            + [(i, i + 2, 3, 11.0) for i in range(15)],
            EDGE,
        )
        e.flags.writeable = False
        ref = np.zeros(52, "i4")
        fast, fallback = ref.copy(), ref.copy()
        with redirect_stdout(StringIO()):
            relax(ref, e)
            r = relax(fast, e, dynamic=True)
            with patch(
                "vesuvius_unroll.geometry.hub_cut.solve_local",
                side_effect=CutError("test"),
            ):
                with self.assertWarnsRegex(RuntimeWarning, "retrying"):
                    f = relax(fallback, e, dynamic=True)
        self.assertTrue(np.any(ref))
        self.assertEqual(r[0]["solver"], "dynamic-outside")
        self.assertEqual(f[0]["solver"], "bk-split")
        np.testing.assert_array_equal(ref, fast)
        np.testing.assert_array_equal(ref, fallback)
