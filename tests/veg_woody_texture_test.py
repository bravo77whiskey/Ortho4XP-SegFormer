"""Woods read from the texture (veg_texture_woody): the mask itself on synthetic
textures, and how the overlay merges it, with no model loading."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
import math
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import O4_Veg_Woody_Texture as WOODY
import O4_Vegetation_Overlay as VEG


def _noisy(shape, colour, sigma, rng):
    img = np.empty((*shape, 3), np.float32)
    img[:] = colour
    img += rng.normal(0, sigma, img.shape)
    return img


class ColourRuleTests(unittest.TestCase):
    """ZL16-18: dark green areas of at least MIN_AREA_M2."""

    def texture(self):
        rng = np.random.default_rng(1)
        img = _noisy((600, 600), (150, 150, 90), 4, rng)          # dry grass
        img[50:300, 50:300] = _noisy((250, 250), (35, 75, 30), 4, rng)    # 9 ha of bush
        img[50:300, 350:580] = _noisy((250, 230), (105, 100, 65), 4, rng)  # olive crop
        img[400:440, 100:140] = _noisy((40, 40), (35, 75, 30), 4, rng)    # 0.23 ha clump
        return np.clip(img, 0, 255).astype(np.uint8)

    def test_bush_kept_crop_grass_and_small_clumps_left_open(self):
        m = WOODY.woody_mask(self.texture(), 1.2, 17, lone=False)
        self.assertEqual(m.dtype, np.uint8)
        self.assertGreater(m[70:280, 70:280].mean(), 0.95)
        self.assertEqual(m[70:280, 370:560].sum(), 0)
        self.assertEqual(m[350:600, 300:600].sum(), 0)
        self.assertEqual(m[400:440, 100:140].sum(), 0)
        # With lone crowns the clump, dark on light ground, gets single trees.
        with_lone = WOODY.woody_mask(self.texture(), 1.2, 17)
        self.assertGreater(with_lone[400:440, 100:140].sum(), 0)
        self.assertEqual(with_lone[70:280, 370:560].sum(), 0)
        self.assertEqual(with_lone[350:600, 300:600].sum(), 0)

    def test_minimum_area_is_a_parameter(self):
        m = WOODY.woody_mask(self.texture(), 1.2, 16, min_area_m2=100, lone=False)
        self.assertGreater(m[405:435, 105:135].mean(), 0.9)

    def test_smooth_dark_green_interior_stays_open_beside_bush(self):
        # Same mean colour on both sides. A gentle gradient and low noise
        # across a field or pond are not evidence of tree crowns.
        for zl, mpp in ((16, 2.2), (17, 1.1), (18, 0.55)):
            with self.subTest(zl=zl):
                rng = np.random.default_rng(21)
                img = _noisy((800, 1200), (150, 150, 90), 4, rng)
                block = img[200:600, 200:1000]
                block[:, :400] = _noisy((400, 400), (35, 75, 30), 4, rng)
                block[:, 400:] = _noisy((400, 400), (35, 75, 30), 0.7, rng)
                block[:, 400:] += np.linspace(-10, 10, 400)[None, :, None]
                m = WOODY.woody_mask(img.astype(np.uint8), mpp, zl, lone=False)
                self.assertGreater(m[250:550, 250:550].mean(), 0.95)
                self.assertFalse(m[250:550, 650:950].any())

    def test_smooth_green_patch_cannot_count_towards_wood_area(self):
        img = np.full((400, 400, 3), (150, 150, 90), np.uint8)
        img[125:275, 125:275] = (35, 75, 30)    # 2.25 ha including the interior
        m = WOODY.woody_mask(img, 1.0, 17, lone=False)
        self.assertFalse(m.any())

    def test_greenness_is_relative_to_the_texture(self):
        # A grey haze over everything (colour correction) keeps the same woods.
        img = self.texture().astype(np.float32)
        hazed = np.clip(0.75 * img + 0.25 * 140, 0, 255).astype(np.uint8)
        m = WOODY.woody_mask(hazed, 1.2, 17)
        self.assertGreater(m[70:280, 70:280].mean(), 0.95)
        self.assertEqual(m[70:280, 370:560].sum(), 0)


class CrownRuleTests(unittest.TestCase):
    """ZL19+: closed crowns."""

    def texture(self, crowns=True):
        rng = np.random.default_rng(2)
        img = _noisy((600, 600), (150, 150, 90), 4, rng)
        img[100:500, 100:500] = _noisy((400, 400), (25, 45, 20), 3, rng)   # shade under the canopy
        if crowns:
            for y in range(108, 500, 15):
                for x in range(108, 500, 15):
                    cy, cx = y + rng.integers(-3, 4), x + rng.integers(-3, 4)
                    cv2.circle(img, (int(cx), int(cy)), 6, (55, 115, 40), -1)
        return np.clip(img, 0, 255).astype(np.uint8)

    def test_closed_crowns_are_woody_and_grass_is_not(self):
        m = WOODY.woody_mask(self.texture(), 0.3, 19)
        self.assertGreater(m[150:450, 150:450].mean(), 0.9)
        self.assertEqual(m[:60].sum() + m[540:].sum(), 0)

    def test_flat_dark_green_without_crowns_is_not_woody_at_zl19(self):
        m = WOODY.woody_mask(self.texture(crowns=False), 0.3, 19)
        self.assertLess(m.mean(), 0.05)


class LoneCrownTests(unittest.TestCase):
    """Single trees on open ground, planted at their own size."""

    MPP = 0.3

    def texture(self):
        rng = np.random.default_rng(3)
        img = _noisy((400, 400), (185, 165, 115), 4, rng)            # dry ground
        self.trees = [(60, 60, 7), (60, 200, 10), (200, 120, 5)]     # (y, x, radius px)
        for y, x, r in self.trees:
            cv2.circle(img, (x, y), r, (45, 65, 30), -1)
        cv2.circle(img, (300, 300), 8, (60, 65, 80), -1)             # bluish building shadow
        cv2.circle(img, (300, 80), 8, (165, 150, 105), -1)           # faint grass mottle
        return np.clip(img, 0, 255).astype(np.uint8)

    def test_trees_on_open_ground_are_found_at_their_size(self):
        m = WOODY.lone_crowns(self.texture(), self.MPP)
        for y, x, r in self.trees:
            self.assertTrue(m[y, x], (y, x))
            disc = m[y - 2 * r:y + 2 * r, x - 2 * r:x + 2 * r]
            self.assertLess(abs(disc.sum() / (math.pi * r * r) - 1), 0.6, (y, x, disc.sum()))

    def test_shadows_and_mottles_are_not_trees(self):
        m = WOODY.lone_crowns(self.texture(), self.MPP)
        self.assertEqual(m[285:316, 285:316].sum(), 0)
        self.assertEqual(m[285:316, 65:96].sum(), 0)

    def test_small_green_crown_can_seed_ground_cover_without_changing_trees(self):
        img = np.full((300, 300, 3), (145, 150, 105), np.uint8)
        cv2.circle(img, (75, 75), 5, (75, 120, 55), -1)   # low contrast, round, green
        cv2.circle(img, (75, 225), 5, (90, 110, 135), -1)  # blue shadow
        cv2.circle(img, (225, 75), 5, (45, 65, 30), -1)    # tree
        img[215:220, 165:285] = (75, 120, 55)              # stripe
        for zl in (17, 18, 19):
            peaks = []
            trees = WOODY.woody_mask(img, self.MPP, zl, ground_peaks=peaks)
            np.testing.assert_array_equal(trees, WOODY.woody_mask(img, self.MPP, zl))
            self.assertTrue(trees[75, 225])
            if zl < 18:
                self.assertFalse(peaks)
            else:
                self.assertTrue(peaks)
                np.testing.assert_allclose(np.vstack(peaks)[:, :2] * 300, [[75.5, 75.5]], atol=1)

    def test_lone_crowns_skip_the_minimum_area_and_can_be_switched_off(self):
        img = self.texture()
        for zl in (17, 19):
            self.assertTrue(WOODY.woody_mask(img, self.MPP, zl)[60, 60])
            self.assertFalse(WOODY.woody_mask(img, self.MPP, zl, lone=False).any())

    def test_coarse_zooms_only_see_big_crowns(self):
        # A 2 m crown is 1.7 px at ZL16 (2.4 m/px): below what the zoom resolves.
        self.assertEqual([r for r, s, *_ in WOODY._blob_scales(np.zeros((64, 64), np.float32), 2.4)
                          if r < WOODY.LONE_MIN_R_M or s < WOODY.LONE_MIN_SIGMA_PX], [])
        self.assertGreaterEqual(min(r for r, *_ in WOODY._blob_scales(np.zeros((64, 64), np.float32), 2.4)), 4.8)


class GalleryForestTests(unittest.TestCase):
    """Small pieces close together (a river's gallery forest) count as one wood."""

    MPP = 0.3

    def chain(self):
        mask = np.zeros((200, 3800), bool)
        for i in range(40):                       # 40 pieces of 324 m2, 9 m apart: 1.3 ha
            x = 20 + i * 90
            mask[70:130, x:x + 60] = True
        mask[70:130, 3700:3760] = False
        lone = np.zeros_like(mask)
        lone[70:130, 3700:3760] = True            # 30 m from the chain's end
        return mask, lone

    def test_linked_pieces_kept_gaps_stay_open(self):
        mask, _ = self.chain()
        kept = WOODY._remove_small(mask, self.MPP, 10000, link_m=25)
        self.assertTrue((kept == mask).all())
        self.assertEqual(WOODY._remove_small(mask, self.MPP, 10000, link_m=0).sum(), 0)

    def test_lone_piece_beyond_the_link_distance_dropped(self):
        mask, lone = self.chain()
        kept = WOODY._remove_small(mask | lone, self.MPP, 10000, link_m=25)
        self.assertTrue(kept[mask].all())
        self.assertFalse(kept[lone].any())

    def test_only_crowns_are_linked(self):
        mask, _ = self.chain()
        rgb = np.zeros((*mask.shape, 3), np.uint8)
        with mock.patch.object(WOODY, "crown_cover",
                               return_value=(mask.astype(np.float32), np.zeros(mask.shape, np.float32))):
            self.assertTrue((WOODY.woody_mask(rgb, self.MPP, 19) > 0)[mask].all())
        with mock.patch.object(WOODY, "colour_mask", return_value=mask):
            self.assertEqual(WOODY.woody_mask(rgb, self.MPP, 17).sum(), 0)


class SearchWindowTests(unittest.TestCase):
    """The crown search runs only where it can add trees."""

    MPP = 0.3

    def texture(self):
        rng = np.random.default_rng(5)
        img = _noisy((1024, 1024), (185, 165, 115), 4, rng)          # dry ground
        for y in range(40, 1000, 70):
            for x in range(40, 1000, 70):
                cv2.circle(img, (x, y), 6, (45, 65, 30), -1)          # lone trees everywhere
        return np.clip(img, 0, 255).astype(np.uint8)

    def test_windows_skip_planted_and_ignored_parts(self):
        img = self.texture()
        known = np.zeros(img.shape[:2], bool)
        known[:, :512] = True                                          # left half: mapped trees
        ignore = np.zeros(img.shape[:2], bool)
        ignore[512:, 512:] = True                                      # bottom right: a town
        wins = WOODY._search_windows(WOODY._Texture(img), self.MPP, known, ignore, lone_only=False)
        self.assertEqual(wins, [(0, 512, 512, 1024)])
        self.assertIsNone(WOODY._search_windows(WOODY._Texture(img), self.MPP, None, None, False))

    def test_windowed_search_finds_the_same_crowns(self):
        img = self.texture()
        whole = WOODY.woody_mask(img, self.MPP, 19)
        with mock.patch.object(WOODY, "SEARCH_WHOLE", 2.0):
            windowed = WOODY.woody_mask(img, self.MPP, 19, known=np.zeros(img.shape[:2], bool))
        np.testing.assert_array_equal(whole, windowed)
        known = np.zeros(img.shape[:2], bool)
        known[:, :512] = True
        part = WOODY.woody_mask(img, self.MPP, 19, known=known)
        np.testing.assert_array_equal(part[:, 600:], whole[:, 600:])
        self.assertFalse(part[:, :400].any())

    def test_planted_trees_count_towards_the_minimum_area(self):
        mask = np.zeros((400, 400), bool)
        mask[100:150, 100:150] = True                                  # 225 m2 missed edge
        known = np.zeros_like(mask)
        known[100:300, 150:350] = True                                 # 3600 m2 mapped wood
        self.assertFalse(WOODY._remove_small(mask, self.MPP, 2000, 0).any())
        kept = WOODY._remove_small(mask, self.MPP, 2000, 0, counted=known)
        self.assertTrue(kept[mask].all())
        self.assertFalse(kept[known & ~mask].any())


class InputTests(unittest.TestCase):
    def test_zl16_and_up(self):
        self.assertFalse(WOODY.applies(15))
        self.assertTrue(WOODY.applies(16))
        self.assertTrue(WOODY.applies(19))

    def test_bad_input_fails(self):
        with self.assertRaises(ValueError):
            WOODY.woody_mask(np.zeros((32, 32), np.uint8), 1.0, 17)
        with self.assertRaises(ValueError):
            WOODY.woody_mask(np.zeros((32, 32, 3), np.float32), 1.0, 17)
        for mpp in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                WOODY.woody_mask(np.zeros((32, 32, 3), np.uint8), mpp, 17)

    def test_rgba_is_accepted(self):
        m = WOODY.woody_mask(np.zeros((64, 64, 4), np.uint8), 1.2, 17)
        self.assertEqual(m.shape, (64, 64))


class WoodyPipelineTests(unittest.TestCase):
    def run_texture(self, zl, *, enabled=True, airport=False, res_m=None, woody=None,
                    airports_too=False, plants=False):
        """Capture the mask handed to production polygonization."""
        seg = VEG.SEGFORMER
        name = f"34336_26384_BI{zl}.dds"
        shape = (128, 128)
        classes = np.full(shape, seg.CLASS_RANGELAND, np.int8)   # both models miss the bush
        classes[40:55, 40:55] = seg.CLASS_BUILDING
        classes[90:100, 20:30] = seg.CLASS_WATER
        classes[100:110, 90:110] = seg.CLASS_TREE                  # SegFormer's own wood
        rgb = np.full((*shape, 3), [40, 80, 30], np.uint8)
        if woody is None:
            woody = np.zeros(shape, np.uint8)
            woody[12:110, 12:110] = 1
        captured, cache_keys = [], []
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            np.save(Path(tmp) / name.replace(".dds", "_veg.npy"), classes)
            np.save(Path(tmp) / name.replace(".dds", "_z17_veg.npy"), classes)

            def patch(obj, key, **kwargs):
                return stack.enter_context(mock.patch.object(obj, key, **kwargs))
            patch(seg, "collect_source_texture_files", return_value=([name], "dds", None))
            patch(VEG.TEXSEL, "select_textures", return_value=([name], {}, {}))
            patch(VEG, "dds_bounds", return_value=(47.003, 47.0, 8.0, 8.004))
            patch(seg, "load_dds_or_none", return_value=rgb)
            patch(VEG, "_texture_woody_enabled", return_value=enabled)
            patch(VEG, "_crown_plants_enabled", return_value=plants)
            patch(VEG, "_texture_tree_check_enabled", return_value=False)
            patch(seg, "tree_support_enabled", return_value=False)
            patch(VEG, "_upscale_gap_trees_enabled", return_value=False)
            patch(VEG, "_texture_density_enabled", return_value=False)
            patch(seg, "load_vegetation_model", side_effect=AssertionError("unexpected inference"))
            patch(VEG, "_canopy_enabled", return_value=airport)
            if airport:
                maps = np.zeros((1 + len(VEG.CANOPY.LEVELS_M), *shape), np.float32)
                np.save(Path(tmp) / name.replace(".dds", "_vegcanopy.npy"), maps)
                inside = np.zeros(shape, bool)
                inside[12:30, 12:30] = True
                patch(VEG, "_canopy_airports_only", return_value=True)
                patch(VEG, "_canopy_decides_mask", return_value=inside)
                patch(VEG, "_airports_signature", return_value=("airport",))
                field = np.zeros(shape, bool)
                field[12:20, 12:30] = True                              # runway strip
                patch(VEG, "_airfield_mask", return_value=field)
                patch(VEG, "_texture_woody_airports", return_value=airports_too)
            patch(VEG, "_load_mesh_water_index", return_value=None)
            patch(VEG, "_load_osm_roads", return_value=[])
            patch(VEG, "_load_dds_mask_cache", return_value={
                "context_masks": {"forest": np.zeros(shape, np.uint8)}} if res_m is None else None)
            patch(VEG, "_osm_forest_rescue_enabled", return_value=False)
            patch(VEG, "_spacing_rules_enabled", return_value=False)

            def detect(img, mpp, z, **kw):
                if kw.get("ground_peaks") is not None:
                    kw["ground_peaks"].append(np.array([
                        [.5, .5, 1.6, .32],        # clear rangeland
                        [.125, .125, 1.6, .32],    # runway
                        [.375, .375, 1.6, .32],    # building
                    ]))
                return woody.copy()

            calc = patch(VEG.WOODY, "woody_mask", side_effect=detect)
            patch(VEG, "_load_dds_polygon_cache", side_effect=lambda path, key: cache_keys.append(key))
            patch(VEG, "_process_tree_mask",
                  side_effect=lambda mask, **kwargs: captured.append(mask.copy()) or [])
            stack.enter_context(redirect_stdout(StringIO()))
            VEG.run(tmp, 47, 8, str(Path(tmp) / "overlay.dsf"), tmp,
                    10, 3, 50, 3, False, res_m=res_m,
                    use_simheaven=False, use_simheaven_asset_proximity=False,
                    avoid_simheaven_buildings=False, avoid_simheaven_forests=False,
                    use_leaf_type_maps=False, use_xp_forests=False, bld_excl_m=0)
        return calc, captured, cache_keys

    def test_crown_plants_follow_exclusions_and_change_cache_without_adding_trees(self):
        options = dict(woody=np.zeros((128, 128), np.uint8), airport=True, airports_too=True)
        _, original, off = self.run_texture(19, **options)
        with mock.patch.object(VEG, "_crown_plant_polys", wraps=VEG._crown_plant_polys) as emit:
            _, masks, on = self.run_texture(19, plants=True, **options)
        self.assertEqual(emit.call_args.args[0], [(.5, .5, VEG.WILD.MIXED)])
        np.testing.assert_array_equal(masks[0], original[0])
        self.assertNotEqual(off[0]["lowzoom_sig"], on[0]["lowzoom_sig"])
        calc, _, _ = self.run_texture(19, plants=True, airport=False)
        self.assertIsNone(calc.call_args.kwargs["ground_peaks"])

    def test_woods_added_where_both_models_see_none(self):
        for zl in (16, 17, 18, 19):
            calc, masks, keys = self.run_texture(zl)
            calc.assert_called_once()
            self.assertEqual(calc.call_args.args[0].shape[:2], (128, 128))
            self.assertEqual(calc.call_args.args[2], zl)
            result = masks[0]
            self.assertTrue(result[60:80, 60:80].all())
            self.assertFalse(result[44:51, 44:51].any())    # buildings stay open
            self.assertFalse(result[92:98, 22:28].any())    # so does SegFormer water
            self.assertFalse(result[115:, :].any())
            self.assertEqual(keys[0]["lowzoom_sig"][1][0], WOODY.SIGNATURE)
            # the crown search is told what the models plant and what is excluded anyway
            known, ignore = calc.call_args.kwargs["known"], calc.call_args.kwargs["ignore"]
            self.assertTrue(known[100:110, 90:110].all())
            self.assertFalse(known[60:80, 60:80].any())
            self.assertTrue(ignore[40:55, 40:55].all() and ignore[90:100, 20:30].all())
            self.assertFalse(ignore[60:80, 60:80].any())

    def test_canopy_still_decides_inside_airports(self):
        for zl in (18, 19):
            calc, masks, _ = self.run_texture(zl, airport=True)
            self.assertFalse(masks[0][14:28, 14:28].any())
            self.assertTrue(masks[0][60:80, 60:80].all())
            self.assertTrue(calc.call_args.kwargs["ignore"][12:30, 12:30].all())   # not searched

    def test_airports_setting_lets_woods_in_off_the_airfield(self):
        for zl in (18, 19):
            calc, masks, keys = self.run_texture(zl, airport=True, airports_too=True)
            self.assertTrue(masks[0][23:28, 14:28].all())               # rest of the airport
            self.assertFalse(masks[0][12:19, 12:30].any())              # the runway strip
            ignore = calc.call_args.kwargs["ignore"]
            self.assertTrue(ignore[12:20, 12:30].all())
            self.assertFalse(ignore[22:30, 12:30].any())
            _, _, off = self.run_texture(zl, airport=True)
            self.assertNotEqual(keys[0]["lowzoom_sig"], off[0]["lowzoom_sig"])

    def test_resampling_happens_after_the_native_mask(self):
        calc, masks, _ = self.run_texture(16, res_m=8)
        self.assertEqual(calc.call_args.args[0].shape[:2], (128, 128))
        self.assertEqual(masks[0].shape, (64, 64))
        self.assertTrue(masks[0][30:40, 30:40].all())

    def test_off_by_default_changes_nothing(self):
        calc, masks, keys = self.run_texture(17, enabled=False)
        calc.assert_not_called()
        if masks:                                   # only SegFormer's own wood
            self.assertFalse(masks[0][:95].any() or masks[0][:, :85].any())
        self.assertIsNone(keys[0]["lowzoom_sig"])

    def test_mask_changes_invalidate_polygon_cache(self):
        _, _, first = self.run_texture(17)
        other = np.zeros((128, 128), np.uint8)
        other[12:60, 12:110] = 1
        _, _, changed = self.run_texture(17, woody=other)
        self.assertNotEqual(first[0]["lowzoom_sig"], changed[0]["lowzoom_sig"])


if __name__ == "__main__":
    unittest.main()
