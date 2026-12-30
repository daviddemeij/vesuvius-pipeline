import contextlib
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vesuvius_unroll import ct, models, plan
from vesuvius_unroll.fingerprints import packet
from vesuvius_unroll.io import atomic, sha
from vesuvius_unroll.wsm.predict import Spec, resume, write

# Reader dimensions are bound at import. These fixtures use the fixed 846B grid.
with patch.dict(os.environ, VESUVIUS_SCROLL="PHerc0846B"):
    from vesuvius_unroll.ink.runner import compress


class Workspace(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, VESUVIUS_SCROLL="PHerc0846B"))
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(contextlib.chdir(tmp))

    def test_plan(self):
        data = plan.prepare()
        self.assertEqual(len(data), 299136)
        self.assertEqual(
            sha("plan/tiles.npy"),
            "d7834677999a36551f0a373e6b25377626014a7fcbc01c3629aa7ea49df9d391",
        )
        self.assertEqual(plan.proof()[0], 0)
        Path("plan/curve.json").write_text("{}")
        with self.assertRaises(ValueError):
            plan.prepare()

    def test_1667(self):
        with patch.dict(os.environ, VESUVIUS_SCROLL="PHerc1667"):
            rows = plan.prepare()
            self.assertEqual(len(rows), 53214)
            self.assertEqual(
                sha("plan/tiles.npy"),
                "bfcb49c77d2e2a479d2a607d814b85466b110ca5e55325da80471863808a1c9a",
            )
            self.assertEqual(plan.proof(plan.current())[0], 0)
            self.assertEqual(len(plan.input_keys(Path("plan"))), 17902)
            self.assertIn(
                "PHerc1667/volumes/20251217075048", ct.source_url(plan.current())
            )
            self.assertTrue(ct.source_url(plan.current()).endswith("/2/"))
            self.assertEqual(plan.run_id(), "four-grid-1667")
            with self.assertRaises((ValueError, FileNotFoundError)):
                plan.layout_shape()
        with patch.dict(os.environ, VESUVIUS_SCROLL="PHerc0846B"):
            with self.assertRaises(ValueError):
                plan.prepare()

    def test_end_vertices(self):
        from vesuvius_unroll.geometry.contact import outside_scan

        # The last in-bounds quarter voxel, first out-of-bounds, absent sentinel.
        p = np.array(
            [
                [
                    [4 * 9269 - 3, 0, 1],
                    [4 * 9269 - 2, 0, 1],
                    [1, 1, 4 * 3808 - 2],
                    [65535] * 3,
                ]
            ],
            "u2",
        )
        np.testing.assert_array_equal(
            outside_scan(p, np.array([[3, 2, 1, 0]]), plan.A.volume),
            [[False, True, True, False]],
        )

    def test_chunk_cache(self):
        b = bytes(range(8))
        md5 = hashlib.md5(b, usedforsecurity=False).hexdigest()
        with (
            patch.dict(os.environ, VESUVIUS_CACHE="cache", VESUVIUS_CT=""),
            patch.object(ct.SESSION, "http", create=True) as mock,
        ):
            mock.get.return_value.content = b
            for _ in range(2):
                self.assertEqual(ct.fetch("3/4/5", md5, 2)[1, 1, 1], 7)
            mock.get.assert_called_once()
            Path("cache/3/4/5").write_bytes(b[::-1])
            with self.assertRaises(ValueError):
                ct.fetch("3/4/5", md5, 2)

    def test_verified_band(self):
        from vesuvius_unroll.benchmark.audit1667 import linear

        root = Path("reader")
        root.mkdir()
        a = np.zeros((3, 6, 3), dtype="f4")
        a[1, 1] = [0.25, 85, 1]
        rec = compress(0, 0, a)
        p = root / "band-00-00.npz"
        self.assertEqual(linear(p, (3, 6), rec), (1, 0.25))
        with self.assertRaises(ValueError):
            linear(p, (6, 3), rec)
        with self.assertRaises(ValueError):
            linear(p, (3, 6), dict(rec, valid=2))

    def test_sparse_cache_and_empty(self):
        seen = []

        def get(k, h, w):
            seen.append(k)
            return np.full((w, w, w), 3, dtype="u1")

        specs = [Spec(i, (0, 0, x), (2, 2, 2)) for i, x in enumerate((0, 1, 2))]
        out = list(ct.read_tiles(specs, {"0/0/0": "ok"}, side=2, chunk=2, get=get))
        self.assertEqual(seen, ["0/0/0"])
        self.assertEqual(
            [x.sum() if x is not None else -1 for _, x in out], [24, 12, -1]
        )
        spans, batch = next(ct.groups(out))
        self.assertEqual([x for _, x in spans], [True, True, False])
        self.assertEqual(batch.shape, (2, 2, 2, 2))

    def test_read_local_validated(self):
        data = bytes(range(8))
        Path("c").write_bytes(data)
        with patch.dict(os.environ, VESUVIUS_CT=str(Path.cwd())):
            a = ct.fetch("c", hashlib.md5(data, usedforsecurity=False).hexdigest(), 2)
            self.assertEqual(a[1, 1, 1], 7)
            with self.assertRaises(ValueError):
                ct.fetch("c", "no", 2)

    def test_phase_and_resume(self):
        from vesuvius_unroll.geometry.model import read

        p = Path("capture/tiles")
        p.mkdir(parents=True)
        a = np.indices((96,) * 3, dtype="f4")[0] / 9
        _, digest = write(0, a, np.full(a.shape, 190, "u1"), np.ones(a.shape, bool))
        f = p / "t0000000.bin"
        field, stats = read(f.read_bytes(), (0.0, 2.0))
        self.assertEqual(field.shape, (96, 96, 96, 2))
        self.assertTrue(np.isfinite(stats).all())
        identity = {"weights": "one"}
        atomic(
            "capture/receipts/0000000.json",
            dict(
                identity=identity, start=0, end=1, previous=None, active=[[0, digest]]
            ),
        )
        rows = np.zeros((1, 9), "i4")
        self.assertEqual(resume(identity, rows)[:2], (1, [0]))
        with self.assertRaises(ValueError):
            resume({}, rows)
        f.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            resume(identity, rows)
        f.unlink()
        with self.assertRaises(FileNotFoundError):
            resume(identity, rows)
        atomic("bands/progress.json", {"next": 96})
        self.assertEqual(resume(identity, rows)[:2], (1, [0]))

    def test_reader_validity(self):
        Path("reader").mkdir()
        v = np.zeros((6, 6, 3), "f4")
        v[:3, :3] = [0.5, 160.0, 2.0]
        rec = compress(0, 0, v)
        path = Path("reader/band-00-00.npz")
        self.assertEqual(rec["sha256"], sha(path))
        self.assertEqual(rec["valid"], 9)
        with np.load(path) as a:
            self.assertEqual(a["linear"][2, 2], 0.25)
            self.assertEqual(a["linear"][5, 5], -1)
            self.assertEqual(a["ct3"][0, 0], 80)

    def test_geometry_score(self):
        from vesuvius_unroll.benchmark.compare import (
            Coverage,
            exhaustive,
            uninterrupted,
        )

        p = np.zeros((2, 50, 3), "f4")
        p[..., 1:] = np.indices((2, 50)).transpose(1, 2, 0) * 8
        m = np.ones(p.shape[:2], bool)
        score = Coverage()
        for x in (0, 25):
            score.add(p[:, x : x + 25], m[:, x : x + 25], 1)
        self.assertEqual(score.area, 49 * 64)
        self.assertEqual(uninterrupted(p, m)["along"]["regular"], 4)
        p[0, -1] = p[0, 0]
        self.assertEqual(exhaustive(p, m)["distances"]["6"]["n"], 2)

    def test_native_proximity(self):
        from vesuvius_unroll.benchmark import compare, proximity

        rng = np.random.default_rng(846)
        for h, w in ((1, 200), (128, 28), (77, 165)):
            p = rng.integers(-15, 650, (h, w, 3)).astype("f4") / 4
            mask = rng.random((h, w)) > 0.2
            for selection in (mask, ~mask, mask & False):
                view = p[:, ::-1]
                self.assertEqual(
                    proximity.exhaustive(view, selection),
                    compare.exhaustive(view, selection),
                )
        p = np.zeros((6, 51, 3), "f4")
        p[:, :, 0] = np.arange(6)[:, None] * 16
        p[:, -1, 2] = [5, 5.25, 6, 6.25, 10, 10.25]
        mask = np.zeros(p.shape[:2], bool)
        mask[:, [0, -1]] = True
        native = proximity.exhaustive(p, mask)
        self.assertEqual(native, compare.exhaustive(p, mask))
        self.assertEqual(
            [native["distances"][d]["n"] for d in ("5", "6", "10")], [2, 6, 10]
        )
        p[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            proximity.exhaustive(p, mask)

    def test_npz_equivalence(self):
        a, b = np.arange(4), np.zeros(1, "f4")
        np.savez("x.npz", a=a, b=b)
        np.savez_compressed("y.npz", b=b, a=a)
        self.assertEqual(packet("x.npz"), packet("y.npz"))
        np.savez("y.npz", a=a.astype("u4"), b=b)
        self.assertNotEqual(packet("x.npz"), packet("y.npz"))

    def test_weights_do_not_overwrite(self):
        Path("wrong.pt").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            models.install("wrong.pt", models.INK, models.READER)
        self.assertEqual(Path("wrong.pt").read_bytes(), b"changed")

    def test_batch_boundaries(self):
        from vesuvius_unroll.ink.runner import precision

        self.assertEqual(precision(2), (4, "autocast-fp16"))
        self.assertEqual(precision(3), (2, "native-fp16"))
        self.assertEqual(precision(21), (2, "native-fp16"))
        self.assertEqual(precision(22), (6, "native-fp16"))
        self.assertEqual(precision(0, 5), (5, "native-fp16"))

    def test_verified_packet(self):
        from numcodecs import blosc

        from vesuvius_unroll.compact import unpack

        raw = np.array([0, 0, 0, 0], "<i8").tobytes()
        buf = blosc.compress(raw, typesize=16, clevel=3, shuffle=1, cname=b"zstd")

        def envelope(name, digest):
            return json.dumps({name: [len(buf), digest]}).encode() + b"\n" + buf

        name = "bands/b00000.bin"
        digest = hashlib.sha256(raw).hexdigest()
        with self.assertRaises(ValueError):
            unpack(envelope("../bad", digest), 0, 16, False)
        with self.assertRaises(ValueError):
            unpack(envelope(name, "bad"), 0, 16, False)
        unpack(envelope(name, digest), 0, 16, False)
        self.assertEqual(Path(name).read_bytes(), raw)

    def test_direct_plane_replay(self):
        from numcodecs import blosc
        from vesuvius_unroll import compact
        from vesuvius_unroll.geometry import layout, solve
        from vesuvius_unroll.geometry.build import NODE, EDGE, POINT

        h = 32
        raw = {}
        for i, k in enumerate(compact.member_names(0, h)):
            nodes = np.zeros(2, dtype=NODE)
            nodes["zyx"] = [[1 + i * 16, 3, 4], [1 + i * 16, 5, 6]]
            edges = np.array([(i * 2, i * 2 + 1, 0, 1.0)], dtype=EDGE)
            points = np.zeros(1, POINT)
            points["id"] = i * 2
            raw[k] = (
                np.array([i * 2, 2, 1, 1], "<i8").tobytes()
                + nodes.tobytes()
                + edges.tobytes()
                + points.tobytes()
            )

        def packet(items, compressed):
            payload = []
            index = {}
            for name, body in items.items():
                buf = (
                    blosc.compress(body, typesize=16, clevel=3, shuffle=1, cname=b"zstd")
                    if compressed
                    else body
                )
                index[name] = [len(buf), hashlib.sha256(body).hexdigest()]
                payload.append(buf)
            return json.dumps(index).encode() + b"\n" + b"".join(payload)

        folder = Path("packets")
        folder.mkdir()
        entries = {}
        for f, z, data in (
            ("planes", 0, packet(raw, True)),
            (
                "solutions",
                -1,
                packet({k: b"{}" for k in compact.member_names(-1, h)}, False),
            ),
        ):
            (folder / f).write_bytes(data)
            entries[f] = [z, len(data), sha(folder / f)]
        atomic(folder / "index.json", entries)
        digest = sha(folder / "index.json")
        with patch.multiple(compact, INDEX846=digest, HEIGHT=h, TOTALS=(4, 2, 2)):
            compact.link846(folder.resolve(), False)
            root = Path("bands")
            self.assertFalse(any(root.glob("*.bin")))
            self.assertFalse(Path("early").exists())
            self.assertEqual([x for x, _ in compact.planes(root)], list(raw.values()))
            self.assertEqual([p["id"].item() for p in layout.point_files(root)], [0, 2])
            expanded = Path("expanded")
            expanded.mkdir()
            for path, body in raw.items():
                (expanded / Path(path).name).write_bytes(body)
            sol = []
            for source, dest in [(root, Path("a")), (expanded, Path("b"))]:
                dest.mkdir()
                sol.append(
                    solve.assemble(
                        source, dest, np.array([[0, 1, 2], [32, 1, 2]]), (h, 8, 8)
                    )
                )
            for a, b in zip(*sol, strict=True):
                np.testing.assert_array_equal(a, b)
            with self.assertRaises(ValueError):
                compact.link846(folder.resolve(), False)
            packed = root / "packed.json"
            original = packed.read_bytes()
            info = json.loads(original)
            info["headers"][0][3] = 0
            info["headers"][1][3] = 2
            atomic(packed, info)
            with self.assertRaisesRegex(ValueError, "Plane changed"):
                list(compact.planes(root))
            packed.write_bytes(original)
            (folder / "planes").write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                list(layout.point_files(root))

    def test_reject_partial_archive(self):
        from vesuvius_unroll.verify import verify

        atomic("capture/complete.json", {"tiles": 1, "active": 1})
        with self.assertRaises(ValueError):
            verify("predict")
        self.assertFalse(Path("logs/verify-predict.json").exists())
