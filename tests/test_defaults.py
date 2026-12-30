"""Public commands should select one complete recipe and keep it through handoffs."""

import contextlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vesuvius_unroll import cli, plan


class Defaults(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, VESUVIUS_SCROLL="PHerc0846B"))
        os.environ.pop("OMP_NUM_THREADS", None)
        self.enterContext(patch("os.cpu_count", return_value=16))

    def command(self, *args, work=None):
        with patch.object(
            sys, "argv", ["vesuvius-unroll", *args, "--work", str(work or self.work)]
        ):
            cli.main()

    def test_scans_and_resume(self):
        for scan, fit, workers in [
            ("PHerc1667", "ldlt-traced", 8),
            ("PHerc0846B", "ldlt-relaxed", 5),
        ]:
            work = self.work / scan
            with (
                self.subTest(scan=scan),
                patch("vesuvius_unroll.geometry.layout.native") as compile_layout,
                patch.object(cli, "execute") as execute,
            ):
                self.command("unroll", "--scroll", scan, work=work)
                compile_layout.assert_called_once_with(direct=True)
                self.assertIn("four-grid", plan.lattice().version)
                self.assertEqual(os.environ["OMP_NUM_THREADS"], "5")
                self.assertEqual(execute.call_args.args[0].solve_workers, workers)
                profile = json.loads((work / "pipeline.json").read_bytes())
                self.assertEqual(
                    profile,
                    dict(
                        version=1,
                        scroll=scan,
                        legacy=False,
                        slab_solver="coarse",
                        layout_fit=fit,
                        surface="symmetric",
                    ),
                )
                self.command(
                    "solve", "--scroll", scan, "--solve-workers", "2", work=work
                )
                self.assertEqual(os.environ["WINDING_SLAB_WORKERS"], "2")
                self.assertEqual(os.environ["WINDING_METHOD"], "coarse")
                with self.assertRaisesRegex(ValueError, "fresh workspace"):
                    self.command("solve", "--legacy", "--scroll", scan, work=work)
        with self.assertRaisesRegex(ValueError, "another scan"):
            self.command("solve", work=self.work / "PHerc1667")

    def test_legacy_replay(self):
        with patch.object(cli, "execute") as execute:
            self.command("restore", "--legacy", "--compact", str(self.work))
            self.command("verify", "--stage", "flatten")
            self.assertTrue(execute.call_args.args[0].legacy)
            self.assertEqual(os.environ["WINDING_METHOD"], "dynamic")
            old = self.work / "prior"
            (old / "layout").mkdir(parents=True)
            (old / "layout/layout.json").write_text("{}")
            self.command("render", work=old)
            self.assertTrue(execute.call_args.args[0].legacy)

    def test_archive_cannot_change_solver_or_restart_capture(self):
        with patch.object(cli, "execute") as execute:
            self.command("restore", "--compact", str(self.work))
            with self.assertRaisesRegex(ValueError, "reuse archived"):
                self.command("restore", "--compact", str(self.work), "--reuse-slabs")
            (self.work / "logs/graph-input.json").write_text('{"saved_slabs":false}')
            with self.assertRaisesRegex(ValueError, "Restored graph"):
                self.command("stream", "--wsm", __file__)
            with self.assertRaisesRegex(ValueError, "legacy 846B"):
                self.command("verify", "--stage", "render")
            execute.assert_called_once()

    def test_render_and_reader_use_the_surface(self):
        child = self.work / "surface"
        (child / "layout").mkdir(parents=True)
        (child / "layout/layout.json").write_text('{"regrid":{}}')
        with (
            patch("vesuvius_unroll.benchmark.audit1667.validate_surface") as validate,
            patch.object(plan, "prepare"),
            patch.object(
                cli,
                "render",
                side_effect=lambda args: self.assertEqual(Path.cwd(), child),
            ) as render,
        ):
            self.command("render")
            self.command("ink", "--reader", __file__)
            self.assertEqual(render.call_count, 2)
            self.assertEqual(validate.call_count, 2)
            with self.assertRaisesRegex(ValueError, "parent workspace"):
                self.command("render", work=child)

    def test_empty_border_strip(self):
        from vesuvius_unroll import export

        def empty(folder, box):
            _, _, w, h = box
            return dict(
                status=np.zeros((h, w), "u1"),
                strict_conflict=np.zeros((h, w), "u1"),
                zyx=np.full((h, w, 3), np.nan, "f4"),
            )

        with (
            contextlib.chdir(self.work),
            patch.multiple(export, W=4098, H=3, surface=empty),
        ):
            Path("export").mkdir()
            record = export.mesh(4096)
            self.assertEqual(record["adjacent"], 0)
            self.assertEqual(len(record["files"]), 5)
            metadata = next(Path("export").glob("*/meta.json"))
            self.assertEqual(json.loads(metadata.read_bytes())["bbox"], [[-1] * 3] * 2)
