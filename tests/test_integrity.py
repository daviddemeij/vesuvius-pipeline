"""Small, offline checks of the workspace boundary and fresh-run audit."""

from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from vesuvius_unroll import ink, plan
from vesuvius_unroll.benchmark import audit1667 as audit
from vesuvius_unroll.geometry import bake, regrid, texture
from vesuvius_unroll.io import atomic, bind_layout, sha


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(
            patch.dict(os.environ, VESUVIUS_GRID="four", VESUVIUS_SCROLL="PHerc1667")
        )
        self.enterContext(patch.object(plan, "load_rows", return_value=range(3)))

    def workspace(self, cfg=None):
        scan = plan.current()
        spec = dict(
            shape=[4, 6],
            chunks=["map-000000.npz"],
            pitch_cells=4.0,
            contact=True,
            metric_solver="ldlt",
            voxel_um=scan.pitch,
            volume_zyx=scan.volume,
            order="rows increasing z",
        )
        atomic("plan/plan.json", dict(kind=scan.version))
        atomic("layout/layout.json", spec)
        name = spec["chunks"][0]
        for folder in ("", "attachments", "strain"):
            atomic(Path("layout") / folder / name, {})
        digest = sha("layout/layout.json")
        maps = {name: sha(Path("layout") / name)}
        atomic("layout/attachments/receipt.json", dict(geometry=digest, files=maps))
        attachments = sha("layout/attachments/receipt.json")
        atomic(
            "layout/strain/receipt.json",
            dict(unroll=digest, mask=attachments, files=maps),
        )
        pins = dict(
            layout=bind_layout(persist=False),
            observations=24,
            plan=sha("plan/plan.json"),
            attachments=attachments,
            strain=sha("layout/strain/receipt.json"),
        )
        child = Path("surface")
        atomic(child / "plan/plan.json", dict(kind=scan.version))
        with chdir(child):
            # Use a smaller result to detect mixing parent and child coordinates.
            shape = (3, 5)
            pos = np.full((*shape, 3), 20.5, "f4")
            ids = np.arange(15, dtype="i4").reshape(shape)
            normal = np.zeros_like(pos, dtype="i1")
            normal[..., 0] = 127
            flags = np.zeros((4, 6, 2), "u1")
            flags[..., 0] = 3
            output = pos, np.ones(shape, bool), ids, (0, 0), normal
            info = bake.write_layout(
                Path("layout"),
                spec,
                pins,
                cfg or regrid.Fit(),
                np.zeros((3, 4, 2), "f4"),
                0,
                (4, 6),
                output,
                flags,
            )
            bind_layout()
            atomic(
                "regrid.json",
                dict(
                    scroll=plan.scroll(), layout=sha("layout/inputs.json"), regrid=info
                ),
            )
            ct = np.arange(15, dtype="u1").reshape(shape)
            # Exercise the production receipt writer without fetching CT.
            lib = SimpleNamespace(assign=lambda *args: None)
            job = texture.prepare(Path("layout"), scan, {}, lib)
            job[-1][:] = ct.reshape(-1, 1)
            texture.store(job, scan, "fixture")
            Path("export").mkdir()
            tifffile.imwrite("export/ct.tif", ct[::-1])
            Path("export/surface-native.zip").write_bytes(b"fixture")
            tag = f"{plan.scroll()}-u000000.tifxyz"
            (Path("export") / tag).mkdir()
            files = {}
            for name in (
                *[f"{tag}/{a}.tif" for a in "xyz"],
                f"{tag}/meta.json",
                f"{tag}.flags.tif",
            ):
                path = Path("export") / name
                path.write_bytes(name.encode())
                files[name] = sha(path)
            atomic(
                "export/complete.json",
                dict(
                    shape=shape,
                    strips=[dict(u=0, cols=shape[1], files=files)],
                    native=sha("export/surface-native.zip"),
                    ct=sha("export/ct.tif"),
                    surface=sha("layout/strain/receipt.json"),
                ),
            )
        return child

    def test_child_reuse_and_provenance(self):
        for scroll in plan.SCROLLS:
            with (
                self.subTest(scroll=scroll),
                tempfile.TemporaryDirectory() as work,
                chdir(work),
                patch.dict(os.environ, VESUVIUS_SCROLL=scroll),
            ):
                child = self.workspace()
                root = Path.cwd()
                self.assertEqual(audit.validate_surface(child)["scroll"], scroll)
                self.assertFalse(Path("layout/inputs.json").exists())
                original = (child / "plan/plan.json").read_bytes()
                atomic(child / "plan/plan.json", {})
                with self.assertRaisesRegex(ValueError, "different parent"):
                    audit.validate_surface(child)
                self.assertEqual(root, Path.cwd())
                (child / "plan/plan.json").write_bytes(original)
                record = audit.read(child / "regrid.json")
                atomic(child / "regrid.json", dict(record, scroll="wrong"))
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    audit.validate_surface(child)
                atomic(child / "regrid.json", record)
                (child / "layout/deformation.npz").write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "geometry changed"):
                    audit.validate_surface(child)

    def test_reject_consistently_sealed_other_fit(self):
        child = self.workspace(regrid.Fit(symmetric=False))
        with self.assertRaisesRegex(ValueError, "symmetric"):
            audit.validate_surface(child)

    def test_ct_bound_to_layout_and_tile_bytes(self):
        with chdir(self.workspace()):
            texture.validate_ct()
            name = "ct-000000.npz"
            tile = Path("layout") / name
            receipt = audit.read("layout/ct.json")
            self.assertEqual(receipt["layout_inputs_sha256"], sha("layout/inputs.json"))
            self.assertEqual(receipt["files_sha256"], {name: sha(tile)})
            for change in (
                dict(layout_inputs_sha256="0" * 64),
                dict(inventory="wrong"),
                dict(files=[]),
                dict(files_sha256={}),
            ):
                with self.subTest(change=change):
                    atomic("layout/ct.json", dict(receipt, **change))
                    with self.assertRaisesRegex(ValueError, "CT"):
                        texture.validate_ct()
            atomic("layout/ct.json", receipt)
            tile.unlink()
            with self.assertRaisesRegex(ValueError, "CT tile"):
                texture.validate_ct()
            # A matching overview cannot prove a substituted tile came from this fit.
            other = np.ones((3, 5), "u1")
            np.savez(tile, ct=other, peak=other)
            tifffile.imwrite("export/ct.tif", other[::-1])
            record = audit.read("export/complete.json")
            atomic("export/complete.json", dict(record, ct=sha("export/ct.tif")))
            with self.assertRaisesRegex(ValueError, "CT tile"):
                audit.rendered()

    def test_ct_rejects_layout_change_during_sampling(self):
        with chdir(self.workspace()):
            scan = plan.current()
            lib = SimpleNamespace(assign=lambda *args: None)
            job = texture.prepare(Path("layout"), scan, {}, lib)
            before = sha("layout/ct-000000.npz")
            atomic("layout/inputs.json", {})
            with self.assertRaisesRegex(ValueError, "Surface changed"):
                texture.store(job, scan, "fixture")
            self.assertEqual(sha("layout/ct-000000.npz"), before)

    def test_legacy_ct_without_hashes(self):
        with chdir(self.workspace()):
            layout = audit.read("layout/layout.json")
            del layout["regrid"]
            atomic("layout/layout.json", layout)
            receipt = audit.read("layout/ct.json")
            del receipt["layout_inputs_sha256"], receipt["files_sha256"]
            atomic("layout/ct.json", receipt)
            texture.validate_ct()
            self.assertEqual(audit.rendered()["shape"], [3, 5])

    def capture(self):
        atomic("plan/tiles.npy", [])
        ident = dict(
            format="AP97-v1", weights=audit.WSM, grid=sha("plan/tiles.npy"), end=3
        )
        rec = dict(
            previous=None,
            identity=ident,
            start=0,
            end=3,
            active=[[0, "a" * 64], [2, "b" * 64]],
        )
        receipt = "capture/receipts/0000000.json"
        atomic(receipt, rec)
        manifest = "capture/verified/manifest.json"
        atomic(manifest, dict(active_ids=[0, 2]))
        source = dict(
            run=plan.run_id(),
            identity=ident,
            receipt=sha(receipt),
            active=2,
            tiles=3,
            manifest=sha(manifest),
        )
        atomic("capture/complete.json", source)
        return source

    def test_capture_requires_fresh_chain_and_active_set(self):
        atomic("logs/graph-input.json", {})
        with self.assertRaisesRegex(ValueError, "Fresh WSM"):
            audit.capture()
        Path("logs/graph-input.json").unlink()
        source = self.capture()
        receipt = "capture/receipts/0000000.json"
        rec = audit.read(receipt)
        with patch.dict(plan.ACTIVE, {plan.A: (2, None), plan.B: (2, None)}):
            self.assertEqual(audit.capture()["active"], 2)
            payload = Path("capture/tiles/t0000000.bin")
            payload.parent.mkdir()
            payload.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Damaged WSM field"):
                audit.capture()
            payload.unlink()
            with patch.dict(os.environ, VESUVIUS_SCROLL="PHerc0846B"):
                atomic("capture/complete.json", dict(source, run=plan.run_id()))
                with self.assertRaisesRegex(ValueError, "846B CT set"):
                    audit.capture()
            atomic("capture/complete.json", source)
            atomic(receipt, dict(rec, previous="wrong"))
            with self.assertRaisesRegex(ValueError, "chain"):
                audit.capture()

    def test_tifxyz_receipts_and_legacy_extents(self):
        with (
            patch.dict(os.environ, VESUVIUS_SCROLL="PHerc0846B"),
            chdir(self.workspace()),
        ):
            self.assertEqual(audit.rendered()["shape"], [3, 5])
            record = audit.read("export/complete.json")
            strip = record["strips"][0]
            files = strip.pop("files")
            audit.check_strips(record, require_hashes=False)
            with self.assertRaisesRegex(ValueError, "Missing TifXYZ"):
                audit.check_strips(record, require_hashes=True)
            strip["files"] = files
            for name in files:
                original = Path("export") / name
                original.write_bytes(b"damaged")
                with self.assertRaisesRegex(ValueError, "Damaged TifXYZ"):
                    audit.check_strips(record, require_hashes=True)
                original.write_bytes(name.encode())
            record["strips"].clear()
            with self.assertRaisesRegex(ValueError, "Incomplete TifXYZ"):
                audit.check_strips(record, require_hashes=True)

    def test_audit_uses_child_for_overview_and_reader(self):
        child = self.workspace()
        source = self.capture()
        shape = [(n + 1) // 2 for n in plan.current().volume]
        atomic(
            "bands/complete.json",
            dict(
                shape=shape,
                next=shape[0],
                source=source,
                plan=sha("plan/plan.json"),
                nodes=2,
                edges=1,
                points=1,
                active=2,
            ),
        )
        for z in range(0, shape[0], 16):
            raw = [2, 0, 0, 0] if z else [0, 2, 1, 1] + [0] * 8
            np.asarray(raw, "<i8").tofile(f"bands/b{z:05d}.bin")
        atomic(
            "turns/complete.json",
            dict(
                source=source,
                patches=2,
                links=1,
                main_patches=2,
                trusted_patches=1,
                main_range=[3, 4],
            ),
        )
        np.save("turns/turn.npy", np.array([3, 4], "i4"))
        np.save("turns/grade.npy", np.array([2, 3], "u1"))
        with chdir(child):
            pins = audit.read("layout/inputs.json")
            pins.pop("layout.json")
            atomic(
                "reader/inputs.json",
                dict(
                    weights=audit.READER, inventory=plan.current().inventory, map=pins
                ),
            )
            inputs = sha("reader/inputs.json")
            band = "band-00.json"
            name = "band-00-00.npz"
            file = Path("reader") / name
            np.savez(
                file, linear=np.full((3, 3), 0.25, "f2"), ct3=np.zeros((1, 1), "u1")
            )
            row = dict(
                y=0,
                live=[0],
                tiles=1,
                meta=dict(inputs=inputs),
                files={
                    name: dict(valid=9, sha256=sha(file), bytes=file.stat().st_size)
                },
            )
            atomic(Path("reader") / band, row)
            atomic(
                "reader/complete.json",
                dict(
                    inputs=inputs, bands=[sha(Path("reader") / band)], tiles=1, valid=9
                ),
            )
        fake = SimpleNamespace(
            H=3,
            W=5,
            NY=1,
            NX=1,
            NB=1,
            B=1,
            STEP=3,
            key=lambda y, b: name,
            band=lambda y: band,
            read_grid=lambda *a: None,
            plan=lambda *a: [[(np.array([0]), None)]],
        )
        with (
            patch.object(ink, "mesh", fake, create=True),
            patch.object(plan, "input_keys", return_value=[]),
            patch.dict(plan.ACTIVE, {plan.A: (2, None)}),
        ):
            result = audit.audit(True, surface=child)
            self.assertEqual(result["graph"], dict(nodes=2, edges=1, points=1))
            self.assertEqual(result["shape"], [3, 5])
            self.assertEqual(result["reader"]["pixels"], 9)
            self.assertEqual(result["reader"]["mean"], 0.25)
            self.assertEqual(audit.read("integrity.json"), result)
            (child / file).write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Damaged Reader"):
                audit.audit(True, surface=child)
            self.assertFalse(Path("integrity.json").exists())
            tile = child / "layout/ct-000000.npz"
            np.savez(tile, ct=np.ones((3, 5), "u1"))
            receipt = audit.read(child / "layout/ct.json")
            receipt["files_sha256"][tile.name] = sha(tile)
            atomic(child / "layout/ct.json", receipt)
            with self.assertRaisesRegex(ValueError, "CT orientation"):
                audit.audit(False, surface=child)
            np.save("turns/turn.npy", np.array([3, 5], "i4"))
            with self.assertRaisesRegex(ValueError, "turn range"):
                audit.audit(False, surface=child)
            Path("bands/b00000.bin").write_bytes(bytes(32))
            with self.assertRaisesRegex(ValueError, "graph plane"):
                audit.audit(False, surface=child)
