"""Complete tile deletion from both Custom Scenery and Tiles folders."""

import os
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import O4_File_Names as FNAMES
import O4_GUI_Utils as GUI
import O4_Scenery_Links as SLINK
import O4_UI_Utils as UI


def _make_tile_dir(root, lat, lon, name=None, with_dsf=True, with_textures=True):
    """Create a tile directory containing realistic Ortho4XP files."""
    path = Path(root) / (name or FNAMES.tile_dir(lat, lon))
    path.mkdir(parents=True, exist_ok=True)
    if with_dsf:
        dsf = path / "Earth nav data" / (FNAMES.long_latlon(lat, lon) + ".dsf")
        dsf.parent.mkdir(parents=True, exist_ok=True)
        dsf.write_bytes(b"XPLNEDSF")
    if with_textures:
        tex = path / "textures"
        tex.mkdir(exist_ok=True)
        (tex / "12345_67890_BI16.dds").write_bytes(b"DDS ")
    (path / f"Ortho4XP_{FNAMES.short_latlon(lat, lon)}.cfg").write_text(
        "default_zl=16\n", encoding="utf-8"
    )
    return str(path)


class _Var:
    def __init__(self, value=0):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class RobustRmtreeTest(unittest.TestCase):
    def setUp(self):
        self._verbosity = UI.verbosity
        self._log = UI.log
        UI.verbosity = 0
        UI.log = False
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        UI.verbosity = self._verbosity
        UI.log = self._log
        self._tmp.cleanup()

    def test_missing_path_returns_false(self):
        self.assertFalse(SLINK.rmtree_robust(str(self.root / "does_not_exist")))

    def test_deletes_read_only_files_and_dirs(self):
        tile = Path(_make_tile_dir(self.root, 50, 8))
        ro_file = tile / "textures" / "12345_67890_BI16.dds"
        os.chmod(ro_file, stat.S_IREAD)
        self.assertTrue(SLINK.rmtree_robust(str(tile)))
        self.assertFalse(tile.exists())

    def test_removes_link_itself_without_touching_target(self):
        target = Path(_make_tile_dir(self.root / "Tiles", 50, 8))
        link = self.root / "Custom Scenery" / "zOrtho4XP_+50+008"
        link.parent.mkdir(parents=True)
        self.assertTrue(SLINK.make_link(str(link), str(target)))

        self.assertTrue(SLINK.rmtree_robust(str(link)))
        self.assertFalse(os.path.lexists(link))
        self.assertTrue(target.is_dir())
        self.assertTrue((target / "textures" / "12345_67890_BI16.dds").is_file())

    def test_nested_link_inside_dir_does_not_delete_external_target(self):
        external = self.root / "External"
        external.mkdir()
        keep_file = external / "keep.txt"
        keep_file.write_text("safe", encoding="utf-8")

        tile = Path(_make_tile_dir(self.root / "Tiles", 50, 8, with_textures=False))
        nested = tile / "textures"
        self.assertTrue(SLINK.make_link(str(nested), str(external)))

        self.assertTrue(SLINK.rmtree_robust(str(tile)))
        self.assertFalse(tile.exists())
        self.assertTrue(keep_file.is_file())

    def test_retries_transient_permission_error_until_deleted(self):
        tile = Path(_make_tile_dir(self.root, 50, 8))
        real_unlink = os.unlink
        attempts = {"n": 0}

        def flaky_unlink(path):
            if str(path).endswith(".dds") and attempts["n"] < 2:
                attempts["n"] += 1
                raise PermissionError(13, "transient lock", path)
            return real_unlink(path)

        with mock.patch("os.unlink", side_effect=flaky_unlink):
            self.assertTrue(SLINK.rmtree_robust(str(tile), retries=3, retry_delay=0.001))
        self.assertFalse(tile.exists())

    def test_persistent_lock_raises_oserror_with_path(self):
        tile = Path(_make_tile_dir(self.root, 50, 8))
        real_unlink = os.unlink

        def locked_unlink(path):
            if str(path).endswith(".dds"):
                raise PermissionError(13, "held by X-Plane", path)
            return real_unlink(path)

        with mock.patch("os.unlink", side_effect=locked_unlink):
            with self.assertRaises(OSError) as ctx:
                SLINK.rmtree_robust(str(tile), retries=1, retry_delay=0.001)
        self.assertIn("12345_67890_BI16.dds", str(ctx.exception))
        # Clean up normally for tearDown
        self.assertTrue(SLINK.rmtree_robust(str(tile)))


class DeleteTileFilesTest(unittest.TestCase):
    def setUp(self):
        self._verbosity = UI.verbosity
        self._log = UI.log
        UI.verbosity = 0
        UI.log = False
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.scenery = self.root / "X-Plane 12" / "Custom Scenery"
        self.scenery.mkdir(parents=True)
        self.tiles = self.root / "Tiles"
        self.tiles.mkdir()

    def tearDown(self):
        UI.verbosity = self._verbosity
        UI.log = self._log
        self._tmp.cleanup()

    def test_deletes_both_custom_scenery_link_and_tiles_folder(self):
        target = _make_tile_dir(self.tiles, 50, 8)
        SLINK.ensure_tile_link(str(self.scenery), target, 50, 8)

        result = SLINK.delete_tile_files(
            str(self.scenery), 50, 8, tile_dirs=[target], tiles_dir=str(self.tiles)
        )
        self.assertTrue(result)
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.removed_links), 1)
        self.assertEqual(len(result.removed_dirs), 1)
        self.assertFalse(os.path.lexists(self.scenery / "zOrtho4XP_+50+008"))
        self.assertFalse(os.path.lexists(target))

    def test_deletes_dangling_custom_scenery_link_when_tiles_dir_already_gone(self):
        target = _make_tile_dir(self.tiles, 50, 8)
        SLINK.ensure_tile_link(str(self.scenery), target, 50, 8)
        SLINK.rmtree_robust(target)
        self.assertTrue(SLINK.is_broken_link(str(self.scenery / "zOrtho4XP_+50+008")))

        result = SLINK.delete_tile_files(
            str(self.scenery), 50, 8, tile_dirs=[target], tiles_dir=str(self.tiles)
        )
        self.assertTrue(result)
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.removed_links), 1)
        self.assertFalse(os.path.lexists(self.scenery / "zOrtho4XP_+50+008"))

    def test_deletes_real_copy_in_custom_scenery_and_tiles_folder(self):
        tiles_copy = _make_tile_dir(self.tiles, 50, 8)
        scenery_copy = _make_tile_dir(self.scenery, 50, 8)

        result = SLINK.delete_tile_files(
            str(self.scenery), 50, 8, tile_dirs=[tiles_copy], tiles_dir=str(self.tiles)
        )
        self.assertTrue(result)
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.removed_dirs), 2)
        self.assertFalse(os.path.lexists(tiles_copy))
        self.assertFalse(os.path.lexists(scenery_copy))

    def test_deletes_real_copy_in_custom_scenery_even_when_missing_from_tiles(self):
        scenery_copy = _make_tile_dir(self.scenery, 50, 8)

        result = SLINK.delete_tile_files(
            str(self.scenery),
            50,
            8,
            tile_dirs=[str(self.tiles / "zOrtho4XP_+50+008")],
            tiles_dir=str(self.tiles),
        )
        self.assertTrue(result)
        self.assertEqual(result.errors, [])
        self.assertFalse(os.path.lexists(scenery_copy))

    def test_custom_build_dir_set_to_custom_scenery_with_junction_to_tiles(self):
        # When custom_build_dir points at Custom Scenery/ and that entry is a
        # junction pointing to Tiles/, both the junction AND the Tiles/ dir
        # must be deleted (Python 3.12 shutil.rmtree raises on junctions).
        tiles_copy = _make_tile_dir(self.tiles, 50, 8)
        SLINK.ensure_tile_link(str(self.scenery), tiles_copy, 50, 8)
        scenery_entry = str(self.scenery / "zOrtho4XP_+50+008")

        result = SLINK.delete_tile_files(
            str(self.scenery),
            50,
            8,
            tile_dirs=[scenery_entry],
            tiles_dir=str(self.tiles),
        )
        self.assertTrue(result)
        self.assertEqual(result.errors, [])
        self.assertFalse(os.path.lexists(scenery_entry))
        self.assertFalse(os.path.lexists(tiles_copy))

    def test_custom_build_dir_separate_drive_also_cleans_tiles_and_custom_scenery(self):
        other = self.root / "OtherDrive"
        other.mkdir()
        other_tile = _make_tile_dir(other, 50, 8)
        tiles_tile = _make_tile_dir(self.tiles, 50, 8)
        SLINK.ensure_tile_link(str(self.scenery), other_tile, 50, 8)

        result = SLINK.delete_tile_files(
            str(self.scenery),
            50,
            8,
            tile_dirs=[other_tile],
            tiles_dir=str(self.tiles),
        )
        self.assertTrue(result)
        self.assertEqual(result.errors, [])
        self.assertFalse(os.path.lexists(self.scenery / "zOrtho4XP_+50+008"))
        self.assertFalse(os.path.lexists(other_tile))
        self.assertFalse(os.path.lexists(tiles_tile))

    def test_removes_renamed_custom_scenery_link_and_renamed_tile_folder(self):
        renamed_dir = _make_tile_dir(self.tiles, 50, 8, name="zOrtho4XP_+50+008_BI17")
        link = self.scenery / "aaa_frankfurt_custom"
        SLINK.make_link(str(link), renamed_dir)

        result = SLINK.delete_tile_files(
            str(self.scenery),
            50,
            8,
            tile_dirs=[renamed_dir],
            tiles_dir=str(self.tiles),
        )
        self.assertTrue(result)
        self.assertEqual(result.errors, [])
        self.assertFalse(os.path.lexists(link))
        self.assertFalse(os.path.lexists(renamed_dir))

    def test_spares_third_party_scenery_with_tile_coordinates_in_name(self):
        vfr = Path(
            _make_tile_dir(
                self.root / "Addons",
                52,
                13,
                name="VFR-Objects_GK_+52+013_D_Berlin 3.1",
            )
        )
        # Third-party pack does not have Ortho4XP_+52+013.cfg
        (vfr / "Ortho4XP_+52+013.cfg").unlink()
        vfr_link = self.scenery / "VFR-Objects_GK_+52+013_D_Berlin 3.1"
        SLINK.make_link(str(vfr_link), str(vfr))

        tile = _make_tile_dir(self.tiles, 52, 13)
        SLINK.ensure_tile_link(str(self.scenery), tile, 52, 13)

        result = SLINK.delete_tile_files(
            str(self.scenery), 52, 13, tile_dirs=[tile], tiles_dir=str(self.tiles)
        )
        self.assertTrue(result)
        self.assertFalse(os.path.lexists(tile))
        self.assertFalse(os.path.lexists(self.scenery / "zOrtho4XP_+52+013"))
        self.assertTrue(SLINK.is_link(str(vfr_link)))
        self.assertTrue(vfr.is_dir())

    def test_accepts_xplane_root_as_custom_scenery_dir(self):
        target = _make_tile_dir(self.tiles, 50, 8)
        SLINK.ensure_tile_link(str(self.scenery), target, 50, 8)

        result = SLINK.delete_tile_files(
            str(self.root / "X-Plane 12"),
            50,
            8,
            tile_dirs=[target],
            tiles_dir=str(self.tiles),
        )
        self.assertTrue(result)
        self.assertFalse(os.path.lexists(self.scenery / "zOrtho4XP_+50+008"))
        self.assertFalse(os.path.lexists(target))

    def test_never_deletes_tiles_or_custom_scenery_root_dirs(self):
        result = SLINK.delete_tile_files(
            str(self.scenery),
            50,
            8,
            tile_dirs=[str(self.tiles), str(self.scenery)],
            tiles_dir=str(self.tiles),
        )
        self.assertFalse(result)
        self.assertTrue(self.tiles.is_dir())
        self.assertTrue(self.scenery.is_dir())


class EarthPreviewBatchDeleteTest(unittest.TestCase):
    """Exercise Ortho4XP_Earth_Preview.trash/delete_tile_whole without Tk."""

    def setUp(self):
        self._verbosity = UI.verbosity
        self._log = UI.log
        UI.verbosity = 0
        UI.log = False
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.scenery = self.root / "Custom Scenery"
        self.scenery.mkdir()
        self.tiles = self.root / "Tiles"
        self.tiles.mkdir()

    def tearDown(self):
        UI.verbosity = self._verbosity
        UI.log = self._log
        self._tmp.cleanup()

    def _make_window(self, selected, done=None, custom_build_dir="", checked=()):
        v = {name: _Var(1 if name in checked else 0) for name in GUI.Ortho4XP_Earth_Preview.list_del_ckbtn}
        parent = types.SimpleNamespace(custom_build_dir=_Var(custom_build_dir))
        win = types.SimpleNamespace(
            parent=parent,
            custom_build_dir=custom_build_dir,
            grouped=bool(custom_build_dir and not custom_build_dir.endswith(("/", "\\"))),
            working_dir=custom_build_dir if custom_build_dir else str(self.tiles),
            dico_tiles_todo={coord: idx for idx, coord in enumerate(selected, 1)},
            dico_tiles_done=dict(done or {}),
            v_=v,
            canvas=mock.Mock(),
        )
        # Bind the real methods under test to the stub instance.
        for method_name in (
            "trash",
            "delete_tile_whole",
            "delete_tile_textures",
            "delete_osm_data",
            "delete_mask_data",
            "delete_jpeg_imagery",
            "delete_bld_cache",
            "delete_veg_cache",
            "restore_veg_replacement",
            "mark_linked",
            "_tile_candidate_dirs",
            "_record_delete_error",
        ):
            setattr(
                win,
                method_name,
                types.MethodType(getattr(GUI.Ortho4XP_Earth_Preview, method_name), win),
            )
        win.report_veg_restore = GUI.Ortho4XP_Earth_Preview.report_veg_restore
        win.report_delete_errors = GUI.Ortho4XP_Earth_Preview.report_delete_errors
        return win

    def test_batch_delete_removes_unindexed_tile_from_both_folders(self):
        # Tile exists in Tiles/ and is linked in Custom Scenery, but is NOT in
        # dico_tiles_done (e.g. built after opening the Tiles window or partial).
        target = _make_tile_dir(self.tiles, 50, 8, with_dsf=False)
        SLINK.ensure_tile_link(str(self.scenery), target, 50, 8)
        win = self._make_window(selected=[(50, 8)], done={}, checked=["Tile (whole)"])

        with mock.patch.object(GUI.CFG, "custom_scenery_dir", str(self.scenery)), \
                mock.patch.object(FNAMES, "Tile_dir", str(self.tiles)), \
                mock.patch.object(GUI.PIPELINE, "has_veg_tile_replacement", return_value=False):
            win.trash()

        self.assertFalse(os.path.lexists(target))
        self.assertFalse(os.path.lexists(self.scenery / "zOrtho4XP_+50+008"))

    def test_batch_delete_updates_canvas_for_indexed_tile(self):
        target = _make_tile_dir(self.tiles, 50, 8)
        SLINK.ensure_tile_link(str(self.scenery), target, 50, 8)
        win = self._make_window(
            selected=[(50, 8)],
            done={(50, 8): (101, 102, "zOrtho4XP_+50+008")},
            checked=["Tile (whole)"],
        )

        with mock.patch.object(GUI.CFG, "custom_scenery_dir", str(self.scenery)), \
                mock.patch.object(FNAMES, "Tile_dir", str(self.tiles)), \
                mock.patch.object(GUI.PIPELINE, "has_veg_tile_replacement", return_value=False):
            win.trash()

        self.assertFalse(os.path.lexists(target))
        self.assertFalse(os.path.lexists(self.scenery / "zOrtho4XP_+50+008"))
        self.assertNotIn((50, 8), win.dico_tiles_done)
        win.canvas.delete.assert_any_call(101)
        win.canvas.delete.assert_any_call(102)

    def test_batch_delete_warns_user_when_remnants_cannot_be_deleted(self):
        target = _make_tile_dir(self.tiles, 50, 8)
        SLINK.ensure_tile_link(str(self.scenery), target, 50, 8)
        win = self._make_window(
            selected=[(50, 8)],
            done={(50, 8): (101, 102, "zOrtho4XP_+50+008")},
            checked=["Tile (whole)"],
        )

        fake_result = SLINK.DeleteResult(
            removed_links=[str(self.scenery / "zOrtho4XP_+50+008")],
            removed_dirs=[],
            errors=[(target, "PermissionError: file in use")],
        )
        with mock.patch.object(GUI.CFG, "custom_scenery_dir", str(self.scenery)), \
                mock.patch.object(FNAMES, "Tile_dir", str(self.tiles)), \
                mock.patch.object(GUI.PIPELINE, "has_veg_tile_replacement", return_value=False), \
                mock.patch.object(SLINK, "delete_tile_files", return_value=fake_result), \
                mock.patch.object(GUI.messagebox, "showwarning") as warn:
            win.trash()

        warn.assert_called_once()
        self.assertIn("Batch Delete incomplete", warn.call_args.args[0])
        self.assertIn("+50+008", warn.call_args.args[1])
        # Tile DSF is still on disk, so it stays in dico_tiles_done (unlinked).
        self.assertIn((50, 8), win.dico_tiles_done)

    def test_delete_tile_textures_cleans_both_tiles_and_real_custom_scenery_copy(self):
        tiles_copy = Path(_make_tile_dir(self.tiles, 50, 8))
        scenery_copy = Path(_make_tile_dir(self.scenery, 50, 8))
        os.chmod(tiles_copy / "textures" / "12345_67890_BI16.dds", stat.S_IREAD)
        win = self._make_window(selected=[(50, 8)], checked=["Tile (textures)"])

        with mock.patch.object(GUI.CFG, "custom_scenery_dir", str(self.scenery)), \
                mock.patch.object(FNAMES, "Tile_dir", str(self.tiles)):
            win.trash()

        self.assertFalse((tiles_copy / "textures").exists())
        self.assertFalse((scenery_copy / "textures").exists())
        self.assertTrue((tiles_copy / "Earth nav data").is_dir())
        self.assertTrue((scenery_copy / "Earth nav data").is_dir())


if __name__ == "__main__":
    unittest.main()
