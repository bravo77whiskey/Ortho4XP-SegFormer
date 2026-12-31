"""Colour correction / cloud removal as batch steps: which textures they redo."""

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import O4_Color_Build as CCB  # noqa: E402


class _Tile:
    lat, lon = 45, 5
    color_reference_year = 2025

    def __init__(self, build_dir):
        self.build_dir = build_dir


class ColorStepsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tile = _Tile(self.dir.name)
        os.makedirs(os.path.join(self.dir.name, "terrain"))
        os.makedirs(os.path.join(self.dir.name, "textures"))
        providers = {"BI": {"code": "BI"}, "GO2": {"code": "GO2"}, "EOX": {"code": "EOX"},
                     "Arc": {"code": "Arc"}, "FLT": {"code": "FLT", "color_filters": "warm"}}
        for p in (
            mock.patch.object(CCB.IMG, "providers_dict", providers),
            mock.patch.object(CCB.IMG, "combined_providers_dict", {"EUR": [{"layer_code": "BI"}]}),
            mock.patch.object(CCB.IMG, "local_combined_providers_dict", {}),
            mock.patch.object(CCB, "_jpeg_path", lambda tile, *a: os.path.join(tile.build_dir, "none.jpg")),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _texture(self, name, mark=None, ters=("",)):
        head = bytearray(128)
        head[:4] = b"DDS "
        if mark is not None:
            head[32:36] = CCB.MARK
            struct.pack_into("<II", head, 36, *mark)
        path = os.path.join(self.dir.name, "textures", name)
        with open(path, "wb") as f:
            f.write(bytes(head))
        for suffix in ters:
            with open(os.path.join(self.dir.name, "terrain", name[:-4] + suffix + ".ter"), "w") as f:
                f.write("A\n800\nTERRAIN\n\nLOAD_CENTER 1 2 3 4096\n"
                        f"BASE_TEX_NOWRAP ../textures/{name}\n")
        return path

    def test_textures_come_from_the_terrain_files(self):
        self._texture("100_200_GO216.dds", ters=("", "_sea", "_water_overlay"))
        self._texture("104_208_BI17.dds")
        found = dict(CCB.tile_textures(self.tile))
        self.assertEqual(sorted(found), [(200, 100, 16, "GO2"), (208, 104, 17, "BI")])

    def test_no_terrain_folder_means_no_step_3(self):
        self.assertIsNone(CCB.tile_textures(_Tile(os.path.join(self.dir.name, "nope"))))

    def test_what_each_step_redoes(self):
        year = 2025 << 16
        self._texture("1_1_BI16.dds")                                       # never corrected
        self._texture("2_2_BI16.dds", (CCB.MARK_VERSION, year))             # corrected, no fill
        self._texture("3_3_BI16.dds", (CCB.MARK_VERSION, year | 1))         # corrected and filled
        self._texture("4_4_BI16.dds", (CCB.MARK_VERSION, (2023 << 16) | 1))  # another year
        self._texture("5_5_BI12.dds")                                       # below the reference ZL
        color = {a: r for a, r, _ in CCB.plan_tile(self.tile, True, False)}
        clouds = {a: r for a, r, _ in CCB.plan_tile(self.tile, False, True)}
        both = {a: r for a, r, _ in CCB.plan_tile(self.tile, True, True)}
        self.assertEqual(sorted(color), [(1, 1, 16, "BI"), (4, 4, 16, "BI")])
        self.assertEqual(sorted(clouds), [(1, 1, 16, "BI"), (2, 2, 16, "BI"), (4, 4, 16, "BI")])
        self.assertEqual(sorted(both), sorted(clouds))
        self.assertEqual(clouds[(1, 1, 16, "BI")], "clouds not removed yet")
        CCB.forget(self.tile)

    def test_cloud_removal_alone_keeps_colours(self):
        year = 2025 << 16
        kept = (CCB.MARK_VERSION, year | CCB.FLAG_FILL | CCB.FLAG_KEPT)
        self._texture("1_1_BI16.dds", kept)                                  # filled, colours kept
        self._texture("2_2_BI16.dds", (CCB.MARK_VERSION - 1, (2023 << 16) | 3))  # old version and year
        self.assertEqual(CCB.plan_tile(self.tile, False, True), [])
        color = {a: r for a, r, _ in CCB.plan_tile(self.tile, True, False)}
        self.assertEqual(color, {(1, 1, 16, "BI"): "not colour-corrected yet",
                                 (2, 2, 16, "BI"): "not colour-corrected yet"})
        # Their DDS still has the provider's colours: corrected in place, no download.
        self.assertTrue(all(CCB.uses_existing_dds(self.tile, a) for a in color))
        CCB.forget(self.tile)

    def test_a_step_never_undoes_another(self):
        year = 2025 << 16
        corrected = self._texture("1_1_BI16.dds", (CCB.MARK_VERSION, year))
        kept = self._texture("2_2_BI16.dds", (CCB.MARK_VERSION, year | CCB.FLAG_FILL | CCB.FLAG_KEPT))
        fresh = self._texture("3_3_BI16.dds")
        self.assertEqual(CCB.texture_mode(corrected, False, True), (True, True))
        self.assertEqual(CCB.texture_mode(kept, True, False), (True, True))
        self.assertEqual(CCB.texture_mode(fresh, False, True), (False, True))
        self.assertEqual(CCB.texture_mode(fresh, True, False), (True, False))

    def test_only_an_uncorrected_dds_is_corrected_in_place(self):
        self._texture("1_1_BI16.dds")
        self._texture("4_4_BI16.dds", (CCB.MARK_VERSION, (2023 << 16)))
        plan = {a: download for a, _, download in CCB.plan_tile(self.tile, True, False)}
        self.assertEqual(plan, {(1, 1, 16, "BI"): False, (4, 4, 16, "BI"): True})
        self.assertTrue(CCB.uses_existing_dds(self.tile, (1, 1, 16, "BI")))
        CCB.forget(self.tile)
        self.assertFalse(CCB.uses_existing_dds(self.tile, (1, 1, 16, "BI")))

    def test_step_3_alone_never_touches_corrected_textures(self):
        path = self._texture("3_3_BI16.dds", (CCB.MARK_VERSION, 2025 << 16))
        self.assertIsNone(CCB.rebuild_reason(self.tile, (3, 3, 16, "BI"), path))

    def test_plan_tile_picks_up_deferred_missing_dds(self):
        # Step 3 in a pipelined batch writes .ter files and downloads JPEGs
        # while deferring eligible DDS conversion to the GPU colour step.
        with open(os.path.join(self.dir.name, "terrain", "10_20_BI16.ter"), "w") as f:
            f.write("A\n800\nTERRAIN\n\nBASE_TEX_NOWRAP ../textures/10_20_BI16.dds\n")
        todo = CCB.plan_tile(self.tile, True, False)
        self.assertEqual(len(todo), 1)
        self.assertEqual(todo[0][0], (20, 10, 16, "BI"))
        self.assertEqual(todo[0][1], "not colour-corrected yet")

    def test_cloud_removal_works_for_every_provider(self):
        for name in ("1_1_Arc16.dds", "2_2_FLT16.dds", "3_3_EUR16.dds"):
            self._texture(name)
        clouds = {a[3]: download for a, _, download in CCB.plan_tile(self.tile, False, True)}
        self.assertEqual(clouds, {"Arc": False, "FLT": False, "EUR": False})
        CCB.forget(self.tile)
        # Filtered and combined providers keep the colours chosen for them.
        self.assertEqual([a[3] for a, _, _ in CCB.plan_tile(self.tile, True, False)], ["Arc"])
        self.assertEqual(CCB._steps((2, 2, 16, "FLT"), self.tile, True, True), (False, True))
        CCB.forget(self.tile)

    def test_fill_sources(self):
        self.assertEqual(CCB.fill_sources("BI"), ["GO2"])
        self.assertEqual(CCB.fill_sources("GO2"), ["BI"])
        self.assertEqual(CCB.fill_sources("Arc"), ["BI", "GO2"])
        self.assertEqual(CCB.fill_sources("EUR"), ["GO2", "BI"])     # Bing is one of its layers

    def test_fill_stamp_from_before_every_provider_was_filled(self):
        old = (CCB.MARK_VERSION, (2025 << 16) | CCB.FLAG_FILL | CCB.FLAG_KEPT)
        self._texture("1_1_BI16.dds", old)
        self._texture("2_2_Arc16.dds", old)                                 # nothing was filled
        self._texture("3_3_Arc16.dds", (old[0], CCB._mark_flags(self.tile, False, True)))
        self.assertEqual([a for a, _, _ in CCB.plan_tile(self.tile, False, True)], [(2, 2, 16, "Arc")])
        CCB.forget(self.tile)

    def _run_clouds(self, fill_results, downloads_fail=()):
        """CCB.run on one cloudy Arc texture with a scripted worker; returns its apply job."""
        attrs = (16, 32, 16, "Arc")
        self.tile.imprint_masks_to_dds = False
        phases = []

        def worker(job, _path):
            phases.append(job)
            if job["phase"] == "fit":
                return {"Arc_16": {"cloudy": [[16, 32]], "need": [[16, 32]]}}
            if job["phase"] == "fill":
                left = fill_results[len(phases) - 2]
                return {"Arc_16": {"left": left, "need": left}}
            return {"done": [attrs]}

        import O4_Overlay_Pipeline as PIPELINE
        with mock.patch.object(PIPELINE, "_venv_exists", lambda: True),                 mock.patch.object(CCB, "_run_worker", worker),                 mock.patch.object(CCB, "server_years", lambda: [2019, 2020, 2021, 2022, 2023, 2024, 2025]),                 mock.patch.object(CCB.TMAT, "enabled", lambda tile: False),                 mock.patch.object(CCB.FNAMES, "resource_path", lambda p: os.path.join(self.dir.name, p)),                 mock.patch.object(CCB.IMG, "providers_dict",
                                  {**CCB.IMG.providers_dict, "EOX": {"code": "EOX", "url_template": ""}}),                 mock.patch.object(CCB.IMG, "build_jpeg_ortho",
                                  lambda tile, tx, ty, zl, prov: int(prov not in downloads_fail)):
            self.assertEqual(CCB.run(self.tile, [attrs], correct=False, fill=True), {attrs})
        return phases[-1]["groups"][0]

    def test_fill_stops_at_the_first_clear_source(self):
        gj = self._run_clouds([[]])
        self.assertEqual([f["provider"] for f in gj["fills"]], ["BI"])
        self.assertNotIn("reference_years", gj)

    def test_cloud_in_every_source_is_filled_from_sentinel(self):
        gj = self._run_clouds([[[16, 32]], [[16, 32]]])
        self.assertEqual([f["provider"] for f in gj["fills"]], ["BI", "GO2"])
        self.assertEqual(len(gj["reference_years"]), CCB.FILL_YEARS)
        self.assertTrue(gj["targets"][0]["reference_fill"])

    def test_failed_fill_download_is_not_stamped_as_filled(self):
        target = self._run_clouds([[[16, 32]]], downloads_fail=("GO2",))["targets"][0]
        self.assertFalse(target["flags"] & CCB.FLAG_FILL)
        self.assertFalse(target["reference_fill"])


if __name__ == "__main__":
    unittest.main()
