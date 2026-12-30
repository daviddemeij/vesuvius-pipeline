"""Cross-check full-resolution measurements against small independent controls."""

import io
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

from vesuvius_unroll.benchmark import compare, matched, max846, proximity


class MapChecks(unittest.TestCase):
    def test_published_edits(self):
        x = np.array([[0, 12, 13, 14, 254, 255]], dtype="u1")
        mask = x != 14
        layers = {"state": x, "moved": x, "imp": np.zeros_like(x)}
        result = matched.published_edits(mask, layers)
        self.assertEqual(result["over_075"], 2)
        self.assertEqual(result["imp"], {"0": 5})
        self.assertNotIn("14", result["moved"])
        self.assertEqual(result["moved"]["255"], 1)

    def test_corrected_support(self):
        import os
        import tempfile
        from pathlib import Path

        with (
            tempfile.TemporaryDirectory() as work,
            patch.dict(
                os.environ, {"VESUVIUS_SCROLL": "PHerc0846B", "VESUVIUS_GRID": "four"}
            ),
        ):
            folder = Path(work)
            (folder / "strain").mkdir()
            (folder / "attachments").mkdir()
            name = "map-000000.npz"
            spec = dict(
                volume_zyx=[13926, 7859, 7859],
                voxel_um=9.362,
                pitch_cells=4.0,
                shape=[3, 6],
                chunks=[name],
            )
            (folder / "layout.json").write_text(json.dumps(spec))
            y, x = np.indices((3, 6))
            xyz = np.stack([32 * y, x * 0 + 200, 32 * x], -1).astype("u2")
            normal = np.zeros((3, 6, 3), "i1")
            normal[..., 1] = 127
            conflict = (x == 3).astype("u1")
            shift = np.zeros((3, 6, 2), "i1")
            shift[:, 1:5, 0] = 32
            np.savez(
                folder / name,
                zyx=xyz,
                g=np.full((3, 6), 2, "u1"),
                normal=normal,
                two=conflict,
            )
            np.savez(folder / "attachments" / name, proposal=conflict * 2)
            np.savez(folder / "strain" / name, uv=shift)
            p, good, _ = max846.ours(folder, viewer=True)
            np.testing.assert_array_equal(good, x != 3)
            # Cell 4 uses the recovered position at 3 for interpolation only.
            np.testing.assert_allclose(p[1, 4], [8.5, 50.5, 30.5])
            np.testing.assert_allclose(p[1, 2], [8.5, 50.5, 14.5])

    def test_stripes(self):
        # The differential predictors reset at a block boundary. Last span is short.
        xyz = (
            np.arange(1, 1 + 3 * 5 * 3, dtype="<i4").reshape((3, 5, 3))[:, ::-1].copy()
        )
        blocks = []
        for start in range(0, 5, 3):
            block = xyz[:, start : start + 3].copy()
            block[:, 1:] -= block[:, :-1].copy()
            block[1:] -= block[:-1].copy()
            blocks.append(block.ravel().view("u1").reshape(-1, 4).T.tobytes())
        g = np.full((3, 5), 3, "u1")
        g[0] = [0, 1, 2, 2, 3]
        two = np.zeros_like(g)
        two[1, 2] = 1
        header = dict(
            h=3,
            w=5,
            scale=32,
            block=3,
            xyz=list(map(len, blocks)),
            maps=dict(g=15, x=2, two=15),
        )
        raw = (
            json.dumps(header).encode()
            + b"\n"
            + b"".join(blocks)
            + g.tobytes()
            + b"ab"
            + two.tobytes()
        )

        def unpack(a, n):
            self.assertEqual(len(a), n)
            return np.frombuffer(a, "u1")

        with patch.object(max846, "decompress", side_effect=unpack):
            p, mask, _ = max846.decode(io.BytesIO(raw), (3, 5))
            np.testing.assert_array_equal(p, xyz / 16 - 0.5)
            np.testing.assert_array_equal(mask, (g >= 2) & (two == 0))
            with self.assertRaises(ValueError):
                max846.decode(io.BytesIO(raw + b"!"), (3, 5))
            with self.assertRaises(ValueError):
                max846.decode(io.BytesIO(raw), (3, 4))

    def test_distances(self):
        rng = np.random.default_rng(846)
        refs = rng.integers(0, 1408, size=(411, 3)).astype("f4") / 16
        queries = rng.integers(0, 1408, size=(512, 3)).astype("f4") / 16
        refs[:3] = [[0, 0, 10], [0, 0, 22], [0, 0, 10]]
        queries[:4] = [[0, 0, 16], [0, 0, 10], [0, 0, 28.0625], [0, 0, 28]]
        distances = cdist(queries, refs)
        best = np.argmin(distances, axis=1)
        best[distances.min(1) > 6] = -1
        np.testing.assert_array_equal(proximity.nearest6(refs, queries), best)
        self.assertEqual(
            proximity.nearest6(refs[:3], queries[:4]).tolist(), [0, 0, -1, 1]
        )
        np.testing.assert_array_equal(
            proximity.nearest6(refs[:0], queries[:3]), [-1] * 3
        )
        queries[0] = np.inf
        with self.assertRaises(ValueError):
            proximity.nearest6(refs, queries)
        with self.assertRaises(ValueError):
            proximity.nearest6(queries, refs)

    def test_centered_runs(self):
        row, col = np.indices((92, 133), dtype="f4")
        p = np.stack([8 * row, np.rint(16 * np.sin(row / 10)) / 16, 8 * col], axis=2)
        p[:, 49:, 2] += 13
        p[7:40, 19:26, 0] += np.float32(0.8125)
        ok = np.ones_like(row, dtype=bool)
        ok[:6, :6] = False
        ok[52:70, 88:91] = False
        p[~ok] = 0
        expected = dict(
            distortion=compare.measure(p, ok),
            runs=compare.uninterrupted(p, ok),
            measured=int(ok.sum()),
        )
        data = matched.pack(p, ok)
        matched.validate(data, expected)
        ab, sq, counts = matched.reciprocal(data[0], data[0])
        self.assertEqual(counts["our_to_public"], ok.sum())
        self.assertEqual(len(sq), int(ok.sum()))
        self.assertEqual(sq.max(), 0)
        pairs = matched.paired(data, data, ab, sq, 6, split=True)
        for name, _ in matched.AXES:
            info = pairs[name]
            self.assertEqual(info["complete48"]["ours"]["n"], info["runs"]["both"])
            self.assertEqual(
                info["complete48"]["ours"]["n"] + info["other12"]["ours"]["n"],
                info["ours"]["n"],
            )
            self.assertEqual(pairs[name]["ours"], pairs[name]["published"])
            self.assertAlmostEqual(
                pairs[name]["ours"]["median"],
                expected["distortion"][name]["median"] - 1,
            )
            self.assertAlmostEqual(
                pairs[name]["ours"]["p95"], expected["distortion"][name]["p95"] - 1
            )
        self.assertEqual(
            pairs["across"]["runs"]["both"], expected["runs"]["along"]["regular"]
        )
