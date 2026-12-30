import unittest

import numpy as np

from vesuvius_unroll.geometry.hub_cut import solve_local
from vesuvius_unroll.geometry.reference_cut import unit
from vesuvius_unroll.geometry.winding_cut import EDGE, CutError


class SlabCutTest(unittest.TestCase):
    def test_coarse_ties_islands_and_cut_limit(self):
        from vesuvius_unroll.geometry.solve import descent
        from vesuvius_unroll.geometry.winding_cut import DynamicCut

        # Many independent tiny integer graphs trigger contraction and
        # exercise conflicting chords, ties and completely isolated vertices.
        rng = np.random.default_rng(20261230)
        n = 12000
        solver = DynamicCut()
        self.addCleanup(solver.close)
        for width in (3, 5, 12):
            e = np.empty(n * 2, EDGE)
            e["a"] = rng.integers(0, n, len(e))
            e["b"] = (
                e["a"] // width * width
                + (e["a"] + rng.integers(1, width, len(e))) % width
            )
            e["k"] = rng.integers(-2, 3, len(e))
            e["w"] = rng.integers(1, 4, len(e))
            start = rng.integers(-3, 4, n, dtype=np.int32)
            expected = start.copy()
            descent(expected, e)
            y = start.copy()
            solver.solve(y, e, 128, method="coarse")
            np.testing.assert_array_equal(y, expected)
        e = np.array([(0, 1, 4, 1)], EDGE)
        y = np.array([4, 0], dtype="i4")
        for limit in (0, 1):
            with self.assertRaisesRegex(CutError, "cut limit"):
                solver.solve(y, e, limit, method="coarse")
            np.testing.assert_array_equal(y, [4, 0])

    def test_coarse_known_optimum_and_invalid_input(self):
        from vesuvius_unroll.geometry.winding_cut import DynamicCut

        # Thousands of short motifs joined by stronger links. Each motif has a
        # weak inconsistent chord. Its best possible cost is the chord weight.
        n = 12000
        truth = np.arange(n, dtype="i4") // 7
        chain = np.zeros(n - 1, EDGE)
        chain["a"] = np.arange(n - 1)
        chain["b"] = chain["a"] + 1
        chain["k"] = np.diff(truth)
        chain["w"] = 4
        chord = np.zeros(n // 4, EDGE)
        chord["a"] = np.arange(0, n, 4)
        chord["b"] = chord["a"] + 2
        chord["k"] = truth[chord["b"]] - truth[chord["a"]] + 1
        chord["w"] = 0.125
        e = np.concatenate((chain, chord))
        p = np.zeros((n, 3), "f4")
        p[:, 0] = np.arange(n)
        before = truth.copy()
        before[n // 2 :] += 3
        solver = DynamicCut()
        self.addCleanup(solver.close)
        for positions in (None, p):
            y = before.copy()
            solver.solve(y, e, 128, method="coarse", positions=positions)
            np.testing.assert_array_equal(y, truth + 3)
        e["w"][0] = np.nan
        y = before.copy()
        with self.assertRaisesRegex(CutError, "weight"):
            solver.solve(y, e, 128, method="coarse", positions=p)
        np.testing.assert_array_equal(y, before)

    def test_slab_solver_controls(self):
        from unittest.mock import patch

        from vesuvius_unroll.geometry.solve import slab_descent

        e = np.array([(0, 1, 4, 1)], EDGE)
        y = np.array([4, 0], dtype="i4")
        with patch.dict("os.environ", WINDING_SLAB_SOLVER="auto"):
            for name in ("spatial", "multilevel"):
                with self.assertRaisesRegex(ValueError, "Unknown slab solver"):
                    slab_descent(y, e, method=name)
            with self.assertRaisesRegex(ValueError, "native batch"):
                slab_descent(y, e, method="coarse", progress=lambda step: None)
        with patch.dict("os.environ", WINDING_SLAB_SOLVER="bk"):
            with self.assertRaisesRegex(ValueError, "native batch"):
                slab_descent(y, e, method="coarse")
            np.testing.assert_array_equal(y, [4, 0])
            self.assertEqual(slab_descent(y, e)[1], "bk")
            np.testing.assert_array_equal(y, [4, 8])

    def test_batch_and_callback_against_rebuilt_cuts(self):
        from unittest.mock import patch

        from vesuvius_unroll.geometry.solve import descent, slab_descent

        rng = np.random.default_rng(1667)
        for i in range(72):
            n = int(rng.integers(2, 60))
            e = np.empty(int(rng.integers(1, 200)), EDGE)
            e["a"] = rng.integers(0, n, len(e))
            e["b"] = (e["a"] + rng.integers(1, n, len(e))) % n
            e["k"] = rng.integers(-5, 6, len(e))
            e["w"] = rng.integers(1, 17, len(e)) / 8
            e.flags.writeable = False
            start = rng.integers(-4, 5, n, dtype=np.int32)
            expected = start.copy()
            limit = (0, 1, 4, 96)[i % 4]
            reference = descent(expected, e, limit)
            callbacks = []
            with patch.dict("os.environ", WINDING_SLAB_SOLVER="dynamic"):
                positions = (
                    np.random.default_rng(i)
                    .uniform(0, 16384, size=(n, 4))
                    .astype("f4")[:, :3]
                )
                positions[:2] = 0  # equal keys and a noncontiguous input
                spatial = start.copy()
                gains, mode = slab_descent(spatial, e, limit, positions=positions)
                self.assertEqual(mode, "dynamic")
                self.assertEqual(gains, reference)
                np.testing.assert_array_equal(spatial, expected)
                for callback in (None, callbacks.append):
                    actual = start.copy()
                    trace, mode = slab_descent(actual, e, limit, callback)
                    self.assertEqual(mode, "dynamic")
                    self.assertEqual(trace, reference)
                    np.testing.assert_array_equal(actual, expected)
            self.assertEqual(callbacks, list(range(1, len(reference) + 1)))

    def test_invalid_or_changed_graph(self):
        from vesuvius_unroll.geometry.winding_cut import DynamicCut

        y = np.array([0, 0], "i4")
        e = np.array([(0, 2, 2, 1)], EDGE)
        solver = DynamicCut()
        try:
            p = np.zeros((2, 3), "f4")
            for bad in [p[:1], p.astype("f8"), p + np.nan, p - 1, p + 16384, p]:
                with self.assertRaises(CutError):
                    solver.solve(y, e, 10, positions=bad)
                np.testing.assert_array_equal(y, [0, 0])
            with self.assertRaisesRegex(CutError, "invalid edge"):
                solver.solve(y, e, 10)
            np.testing.assert_array_equal(y, [0, 0])
            e["b"] = 1
            gain, move = solver(y, e)
            self.assertGreater(gain, 0)
            y += move
            e["w"] *= 2
            with self.assertRaisesRegex(CutError, "changed graph"):
                solver(y, e)
        finally:
            solver.close()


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
