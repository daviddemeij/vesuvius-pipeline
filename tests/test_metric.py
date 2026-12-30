import contextlib
import ctypes
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vesuvius_unroll.geometry import layout, solve
from vesuvius_unroll.geometry.contact import check_fit, outside_contact
from vesuvius_unroll.geometry.winding_cut import EDGE


class MeasuredSheetTrace(unittest.TestCase):
    def test_relaxed_fit_uses_only_846b_scales_and_parameters(self):
        from vesuvius_unroll import plan

        spec = dict(
            metric_solver="ldlt",
            volume_zyx=list(plan.B.volume),
            stretch_uv=list(plan.CALIBRATION_846),
            trace_fit=plan.TRACE846,
            spacing_fit=plan.BALANCE846,
            axial_distance=True,
            screen=0.000002,
            cycles=10,
            stiffness=0.00035,
            pitch_cells=4.0,
            shape=[2044, 103764],
        )
        check_fit(spec, "ldlt-relaxed")
        for mode in ("ldlt", "ldlt-traced", "ldlt-calibrated", "ldlt-balanced"):
            with self.assertRaises(ValueError):
                check_fit(spec, mode)
        with (
            tempfile.TemporaryDirectory() as temp,
            contextlib.chdir(temp),
            patch.dict(os.environ, VESUVIUS_SCROLL="PHerc0846B"),
        ):
            Path("layout").mkdir()
            path = Path("layout/layout.json")
            path.write_text(json.dumps(spec))
            self.assertEqual(list(plan.layout_shape()), spec["shape"])
            for change in (
                dict(screen=0.000055),
                dict(stiffness=0.003),
                dict(cycles=8),
                dict(volume_zyx=list(plan.A.volume)),
                dict(stretch_uv=[1.016, 1.013]),
                dict(trace_fit=None),
                dict(spacing_fit=None),
            ):
                bad = dict(spec, **change)
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    plan.layout_shape()
                with self.assertRaises(ValueError):
                    check_fit(bad, "ldlt-relaxed")

    def test_846b_keeps_unscaled_basis(self):
        from vesuvius_unroll.geometry.contact import TRACE846
        from vesuvius_unroll import plan

        spec = dict(
            metric_solver="ldlt", volume_zyx=list(plan.B.volume), trace_fit=TRACE846
        )
        check_fit(spec, "ldlt-traced")
        for mode in ("ldlt", "ldlt-balanced", "ldlt-calibrated"):
            with self.assertRaises(ValueError):
                check_fit(spec, mode)
        spec["volume_zyx"] = list(plan.A.volume)
        with self.assertRaises(ValueError):
            check_fit(spec, "ldlt-traced")

    def setUp(self):
        from vesuvius_unroll.geometry.contact import trace_choices

        self.choose = trace_choices
        mask = np.ones((17, 25), bool)
        mask[4:-4, 4:-4] = False
        self.mask = mask
        image = np.zeros(mask.shape, layout.PIX)
        r, c = np.indices(mask.shape)
        image["pos"] = np.stack((r * 4 + 30, c * 4 + 30, np.full_like(r, 55)), axis=-1)
        image["normal"][..., 2] = 127
        image["weight"] = 1
        image["grade"] = 3
        image["conflict"] = ~mask
        self.image = image
        self.halo = np.zeros_like(mask)

    def options(self, slots, count):
        out = np.zeros((count, 4), dtype=layout.PIX)
        out[:, 0] = self.image[slots >= 0]
        out[:, 1] = out[:, 0]
        out["pos"][:, 0, 2] += 12
        out["weight"][:, 0] = 3
        return out

    def test_follow_connected_sheet_over_heavier_displaced_layer(self):
        before = self.image.copy()
        cells, values = self.choose(self.image, self.mask, self.halo, self.options)
        np.testing.assert_array_equal(cells, np.flatnonzero(~self.mask))
        np.testing.assert_array_equal(values["pos"], before["pos"][~self.mask])
        np.testing.assert_array_equal(before, self.image)

    def test_trace_across_parallel_strip_boundaries(self):
        # With over 50k disputes this exercises the parallel path. All
        # anchors lie at the top or bottom, forcing propagation across
        # strips. A disconnected center row has no supported observations.
        y, x = np.indices((193, 288))
        observed = (y == 0) | (y == 192)
        edge = np.zeros_like(observed)
        image = np.zeros(x.shape, layout.PIX)
        image["pos"] = np.stack((4 * y + 10, 4 * x + 10, x * 0 + 55), axis=-1)
        image["normal"][..., 2] = 127
        image["weight"] = 1
        image["grade"] = 3
        image["conflict"] = ~observed
        self.image = image

        def disconnected(slots, count):
            out = self.options(slots, count)
            out["weight"][slots[96], :] = 0
            return out

        expect = ~observed & (y != 96)
        for _ in range(2):
            ids, selected = self.choose(image, observed, edge, disconnected)
            np.testing.assert_array_equal(ids, np.flatnonzero(expect))
            np.testing.assert_array_equal(selected["pos"], image["pos"][expect])

    def test_refuse_ties_missing_anchors_and_unobserved_bridges(self):
        def tied(slots, count):
            out = self.options(slots, count)
            out[:, 0] = out[:, 1]
            return out

        for halo, options in (
            (self.halo, tied),
            (self.mask, self.options),
        ):
            cells, _ = self.choose(self.image, self.mask, halo, options)
            self.assertEqual(len(cells), 0)

        def island(slots, count):
            out = self.options(slots, count)
            out["weight"][:] = 0
            out["weight"][slots[6:11, 8:16], 1] = 1
            return out

        cells, _ = self.choose(self.image, self.mask, self.halo, island)
        self.assertEqual(len(cells), 0)

    def test_reject_malformed_candidate_array(self):
        with self.assertRaisesRegex(ValueError, "candidate buffer"):
            self.choose(
                self.image,
                self.mask,
                self.halo,
                lambda slots, n: np.zeros((n, 3), layout.PIX),
            )


class ParallelSlabs(unittest.TestCase):
    def test_vote_order_and_alignment(self):
        graph = np.array(
            [
                (0, 1, 0, 1),
                (0, 2, 0, 5),
                (1, 2, 1, 3),
                (2, 3, 0, 4),
                (1, 3, 0, 1),
                (1, 4, 0, 5),
                (3, 4, -1, 2),
                (4, 5, 0, 6),
            ],
            EDGE,
        )
        index = np.array([[j, n, 0] for j, n in enumerate((0, 0, 1, 3, 5, 7, 8))])
        parts = [(0, 48), (16, 80), (32, 96), (0, 16)]
        graph.flags.writeable = False
        with tempfile.TemporaryDirectory() as temp, contextlib.chdir(temp):
            votes = []
            for workers in (1, 3):
                folder = Path(str(workers))
                folder.mkdir()
                with (
                    patch.dict(os.environ, WINDING_SLAB_WORKERS=str(workers)),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    votes.append(solve.stage(parts, index, graph, "slabs", folder))
                rows = json.loads((folder / "slabs.json").read_bytes())
                self.assertEqual([row["lo"] for row in rows], [0, 16, 32])
            self.assertTrue((votes[0] < 0).any())
            np.testing.assert_array_equal(*votes)
            for file in Path("1").glob("*.npz"):
                with np.load(file) as a, np.load(Path("3") / file.name) as b:
                    for key in a.files:
                        np.testing.assert_array_equal(a[key], b[key])

    def test_weights_and_stable_ties(self):
        # Competing parallel edges have different offsets. Their order
        # matters even where many edges share a weight.
        n = 400
        rng = np.random.default_rng(864)
        edges = np.empty(50000, EDGE)
        edges["a"] = 0
        edges["b"] = rng.integers(1, n, size=len(edges))
        edges["k"] = rng.integers(-100, 100, size=len(edges))
        edges["w"] = rng.integers(1, 16, size=len(edges)) / 16
        edges["w"][::17] = np.exp2(rng.integers(-16, 12, size=len(edges[::17])))
        expected = np.zeros(n, dtype="i4")
        for b in range(1, n):
            g = edges[edges["b"] == b]
            expected[b] = g["k"][g["w"].argmax()]
        count, _, y = solve.forest(n, edges)
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(y - y[0], expected)


class MetricTest(unittest.TestCase):
    def test_846_spacing_is_bounded_even_at_tight_gaps(self):
        from vesuvius_unroll.geometry.contact import native_contact

        # Exercise the native 846B settings on a small subvolume.
        p = np.zeros((2, 185, 3), "u2")
        n = np.zeros_like(p, "i1")
        p[:, 2] = [80, 80, 80]
        p[:, 180] = [80, 80, 96]
        n[:, :, 2] = 100
        valid = np.zeros(p.shape[:2], "u1")
        valid[0, [2, 180]] = 1
        q = p.copy()
        ptr = layout.ptr
        result = native_contact().balance_scan(
            ptr(p), ptr(n), ptr(valid), *valid.shape, 64, 64, 64, ptr(q), 1
        )
        self.assertEqual(result, 0)
        self.assertGreater(int(q[0, 180, 2]) - int(q[0, 2, 2]), 16)
        self.assertLessEqual(np.linalg.norm(q.astype("i4") - p, axis=-1).max(), 3)
        np.testing.assert_array_equal(q[1], p[1])

    def test_spacing_only_moves_measured_support_within_the_total_cap(self):
        from vesuvius_unroll.geometry.contact import balance

        shape = (2, 200)
        p = np.zeros((*shape, 3), "u2")
        n = np.zeros_like(p, "i1")
        seen = np.zeros(shape, "u1")
        p[:, 2] = [100, 100, 100]
        p[:, 180] = [100, 100, 129]
        n[:, :, 2] = 100
        seen[0, [2, 180]] = 2
        seen[1, [2, 180]] = 1  # interpolated row
        local = p.copy()
        local[0, 180, 2] += 10
        out, count = balance(p, n, seen, local, (64, 64, 64))
        self.assertGreater(int(out[0, 180, 2]) - int(out[0, 2, 2]), 29)
        self.assertLess(out[0, 2, 2], 100)
        self.assertEqual(count, 2)
        self.assertLessEqual(np.linalg.norm(out.astype("i4") - p, axis=-1).max(), 10)
        np.testing.assert_array_equal(out[seen < 2], p[seen < 2])
        np.testing.assert_array_equal(out, balance(p, n, seen, local, (64, 64, 64))[0])
        self.assertEqual(local[0, 180, 2], 139)
        with self.assertRaises(ValueError):
            balance(p, n.astype("i4"), seen, p, (64, 64, 64))

    def test_balanced_fit_cannot_resume_unadjusted_layout(self):
        from vesuvius_unroll.geometry.contact import CALIBRATION_1667, BALANCE

        spec = dict(metric_solver="ldlt", stretch_uv=list(CALIBRATION_1667))
        check_fit(spec, "ldlt-calibrated")
        with self.assertRaises(ValueError):
            check_fit(spec, "ldlt-balanced")
        spec["spacing_fit"] = BALANCE
        check_fit(spec, "ldlt-balanced")
        with self.assertRaises(ValueError):
            check_fit(spec, "ldlt-traced")
        from vesuvius_unroll.geometry.contact import TRACE

        spec["trace_fit"] = TRACE
        check_fit(spec, "ldlt-traced")
        with self.assertRaises(ValueError):
            check_fit(spec, "ldlt-balanced")
        with self.assertRaises(ValueError):
            check_fit(spec, "ldlt-calibrated")

    def test_out_of_bounds_primary_and_extended_points(self):
        coords = np.zeros((1, 6, 3), "u2")
        coords[0, :, 1] = [397, 398, 419, 420, 421, 65535]
        grade = np.array([[3, 2, 2, 3, 2, 0]], "u1")
        extended = np.array([[1, 1, 0, 0, 1, 0]], bool)
        volume = (80, 100, 120)
        np.testing.assert_array_equal(
            outside_contact(coords, grade, extended, volume, False),
            [[False, False, False, True, True, False]],
        )
        np.testing.assert_array_equal(
            outside_contact(coords, grade, extended, volume, True),
            [[False, True, False, True, True, False]],
        )

    def test_846_grid_bound_to_correct_fit(self):
        from vesuvius_unroll import plan

        with (
            tempfile.TemporaryDirectory() as temp,
            contextlib.chdir(temp),
            patch.dict(os.environ, VESUVIUS_SCROLL="PHerc0846B"),
        ):
            expected = (1804, 101329)
            self.assertEqual(plan.layout_shape(), expected)
            Path("layout").mkdir()
            path = Path("layout/layout.json")
            spec = dict(
                shape=[1821, 101329], volume_zyx=list(plan.B.volume), pitch_cells=4.0
            )
            path.write_text(json.dumps(spec))
            self.assertEqual(plan.layout_shape(), expected)
            spec["metric_solver"] = "ldlt"
            path.write_text(json.dumps(spec))
            self.assertEqual(plan.layout_shape(), (1821, 101329))
            spec["volume_zyx"] = list(plan.A.volume)
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "Unexpected PHerc0846B"):
                plan.layout_shape()

    def test_cli_profiles(self):
        from vesuvius_unroll import cli

        with (
            patch.dict(os.environ, {}),
            patch("sys.argv", ["vesuvius-unroll", "--help"]),
        ):
            output = io.StringIO()
            with (
                contextlib.redirect_stdout(output),
                self.assertRaises(SystemExit) as exc,
            ):
                cli.main()
            self.assertEqual(exc.exception.code, 0)
            for name in ("--legacy", "--slab-workers", "--solve-workers"):
                self.assertIn(name, output.getvalue())

    def test_fit_provenance(self):
        check_fit({}, "release")
        check_fit({"metric_solver": "ldlt"}, "ldlt")
        scaled = {"metric_solver": "ldlt", "stretch_uv": [1.016, 1.013]}
        check_fit(scaled, "ldlt-calibrated")
        for fit in ("ldlt", "release"):
            with self.assertRaises(ValueError):
                check_fit(scaled, fit)

    def test_direct_and_conjugate_gradient(self):
        try:
            layout.eigen_directory()
        except RuntimeError as err:
            self.skipTest(str(err))
        # Tangent axes are -Y and +Z. One patch is disconnected.
        frames = np.zeros((5, 12), "f4")
        frames[:, 5:7] = 1
        frames[:, :2] = [(0, 0), (0, -4), (5, 0), (5, -4), (20, 20)]
        frames[:, 7:9] = [(0, 0), (5, 1), (0, 6), (5, 5), (21, 19)]
        edges = np.array(
            [(0, 1, 0, 1), (0, 2, 0, 1), (1, 3, 0, 1), (2, 3, 0, 1), (0, 1, 0, 1)], EDGE
        )
        turn, theta = np.zeros(5, "i4"), np.zeros(5, "f4")
        grade = np.full(5, 3, "u1")
        outputs = []
        ptr = layout.ptr
        for direct in (False, True):
            x = frames.copy()
            stats = np.zeros(5, "f4")
            count = layout.native(direct).unfold(
                ptr(x),
                len(x),
                ptr(edges),
                len(edges),
                ptr(turn),
                ptr(theta),
                ptr(grade),
                ctypes.c_float(0.01),
                100,
                ptr(stats),
                3,
                ctypes.c_float(0.003),
            )
            self.assertEqual(count, len(edges))
            np.testing.assert_array_equal(x[-1, 9:11], x[-1, 7:9])
            self.assertLess(stats[4], stats[3])
            outputs.append(x[:, 9:11])
        # Compare link vectors. CG can leave a common translation when it
        # reaches its relative residual threshold. The exact screened fit
        # preserves the centroid of each connected component.
        np.testing.assert_allclose(
            *(x[edges["b"]] - x[edges["a"]] for x in outputs), atol=1e-4
        )
        np.testing.assert_allclose(
            outputs[1][:4].mean(0), frames[:4, 7:9].mean(0), atol=1e-6
        )

    def test_direct_against_dense_system(self):
        try:
            layout.eigen_directory()
        except RuntimeError as err:
            self.skipTest(str(err))
        frames = np.zeros((3, 12), "f4")
        frames[:, 5:7] = 1
        frames[:, 1] = [0, -4, -11]
        edges = np.array([(0, 1, 0, 1), (0, 1, 0, 1), (1, 2, 0, 4)], EDGE)
        turn, theta = np.zeros(3, "i4"), np.zeros(3, "f4")
        grade = np.full(3, 3, "u1")
        stats = np.zeros(5, "f4")
        ptr = layout.ptr
        count = layout.native(True).unfold(
            ptr(frames),
            3,
            ptr(edges),
            3,
            ptr(turn),
            ptr(theta),
            ptr(grade),
            ctypes.c_float(0.1),
            100,
            ptr(stats),
            0,
            ctypes.c_float(0.003),
        )
        self.assertEqual(count, 3)
        a = np.array([[-1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]])
        w = np.diag(np.sqrt([0.028, 0.028, 0.112]))
        x = np.linalg.solve(a.T @ w @ a + 0.1 * np.eye(3), a.T @ w @ [4.0, 4.0, 7.0])
        np.testing.assert_allclose(frames[:, 9], x, atol=1e-6)
        np.testing.assert_array_equal(frames[:, 10], 0)
