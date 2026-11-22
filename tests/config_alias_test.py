import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import O4_Config_Utils as CFG


class ConfigAliasTests(unittest.TestCase):
    def test_current_keys_pass_through_unchanged(self):
        self.assertEqual(
            CFG.normalize_config_entry("veg_density", "0.5"), ("veg_density", "0.5")
        )
        self.assertEqual(
            CFG.normalize_config_entry("global_bld_yolo_conf", "0.2"),
            ("global_bld_yolo_conf", "0.2"),
        )
        self.assertEqual(
            CFG.normalize_config_entry("zone_list", "[]"), ("zone_list", "[]")
        )

    def test_pre_rename_sfr_keys_map_to_current_names(self):
        self.assertEqual(
            CFG.normalize_config_entry("sfr_veg_density", "0.5"),
            ("veg_density", "0.5"),
        )
        self.assertEqual(
            CFG.normalize_config_entry("global_sfr_bld_yolo_conf", "0.2"),
            ("global_bld_yolo_conf", "0.2"),
        )
        self.assertEqual(
            CFG.normalize_config_entry("sfr_patch_size", "512"),
            ("segformer_patch_size", "512"),
        )
        self.assertEqual(
            CFG.normalize_config_entry("global_sfr_batch_size", "0"),
            ("global_segformer_batch_size", "0"),
        )

    def test_every_pre_rename_key_lands_on_a_known_setting(self):
        for var in CFG.cfg_vars:
            if var.startswith("veg_") or var.startswith("bld_"):
                legacy = "sfr_" + var
            elif var.startswith("segformer_"):
                legacy = "sfr_" + var[len("segformer_"):]
            else:
                continue
            with self.subTest(legacy=legacy):
                self.assertEqual(CFG.normalize_config_entry(legacy, "1")[0], var)

    def test_legacy_disable_cache_keys_map_to_new_names(self):
        self.assertEqual(
            CFG.normalize_config_entry("sfr_bld_del", "True"),
            ("bld_disable_cache", "True"),
        )
        self.assertEqual(
            CFG.normalize_config_entry("sfr_veg_del", "False"),
            ("veg_disable_cache", "False"),
        )
        self.assertEqual(
            CFG.normalize_config_entry("global_sfr_bld_del", "True"),
            ("global_bld_disable_cache", "True"),
        )
        self.assertEqual(
            CFG.normalize_config_entry("global_sfr_veg_del", "False"),
            ("global_veg_disable_cache", "False"),
        )

    def test_legacy_kernel_radius_keys_still_convert_to_metres(self):
        self.assertEqual(
            CFG.normalize_config_entry("sfr_bld_close_k", "15"),
            ("bld_close_m", "30.0"),
        )
        self.assertEqual(
            CFG.normalize_config_entry("global_sfr_bld_open_k", "5"),
            ("global_bld_open_m", "10.0"),
        )

    def test_building_asset_mode_aliases_map_without_value_conversion(self):
        self.assertEqual(
            CFG.normalize_config_entry("sfr_bld_extra_library_assets", "facades"),
            ("bld_asset_mode", "facades"),
        )
        self.assertEqual(
            CFG.normalize_config_entry("sfr_bld_o4sfr_library_assets", "facades"),
            ("bld_asset_mode", "facades"),
        )
        self.assertEqual(
            CFG.normalize_config_entry("bld_o4sfr_assets", "objects"),
            ("bld_asset_mode", "objects"),
        )
        self.assertEqual(
            CFG.normalize_config_entry("global_bld_o4sfr_assets", "both"),
            ("global_bld_asset_mode", "both"),
        )

    def test_tile_defaults_inherit_current_global_cache_settings(self):
        old_bld = CFG.global_bld_disable_cache
        old_veg = CFG.global_veg_disable_cache
        try:
            CFG.global_bld_disable_cache = True
            CFG.global_veg_disable_cache = True
            tile = CFG.Tile(12, 34, "")
            self.assertTrue(tile.bld_disable_cache)
            self.assertTrue(tile.veg_disable_cache)
        finally:
            CFG.global_bld_disable_cache = old_bld
            CFG.global_veg_disable_cache = old_veg

    def test_gfv2_asset_proximity_defaults_to_climate_selection(self):
        self.assertFalse(
            CFG.cfg_tile_vars["veg_use_gfv2_asset_proximity"]["default"]
        )
        self.assertFalse(CFG.global_veg_use_gfv2_asset_proximity)
        tile = CFG.Tile(12, 34, "")
        self.assertFalse(tile.veg_use_gfv2_asset_proximity)

    def test_simheaven_forest_avoidance_and_proximity_default_on(self):
        tile = CFG.Tile(12, 34, "")

        self.assertTrue(tile.veg_avoid_simheaven_forests)
        self.assertEqual(tile.veg_simheaven_forest_buffer_m, 0.0)
        self.assertTrue(tile.veg_use_simheaven_asset_proximity)

    def test_yolo_checkpoint_uses_file_picker_metadata(self):
        tile_var = CFG.cfg_tile_vars["bld_yolo_checkpoint"]
        global_var = CFG.cfg_global_tile_vars["global_bld_yolo_checkpoint"]

        self.assertTrue(tile_var["file_picker"])
        self.assertEqual(tile_var["file_picker_title"], "Choose YOLO model checkpoint")
        self.assertIn(("All files", "*.*"), tile_var["filetypes"])
        self.assertTrue(global_var["file_picker"])
        self.assertEqual(global_var["filetypes"], tile_var["filetypes"])

    def test_roof_color_matching_is_disabled_by_default(self):
        tile_var = CFG.cfg_tile_vars["bld_roof_color_matching"]
        global_var = CFG.cfg_global_tile_vars[
            "global_bld_roof_color_matching"
        ]

        self.assertFalse(tile_var["default"])
        self.assertFalse(global_var["default"])
        self.assertFalse(CFG.global_bld_roof_color_matching)
        self.assertFalse(CFG.Tile(12, 34, "").bld_roof_color_matching)

    def test_block_greenhouses_is_enabled_by_default(self):
        self.assertTrue(CFG.cfg_tile_vars["bld_block_greenhouses"]["default"])
        self.assertTrue(
            CFG.cfg_global_tile_vars["global_bld_block_greenhouses"]["default"]
        )
        self.assertTrue(CFG.Tile(12, 34, "").bld_block_greenhouses)

    def test_procgen_library_is_enabled_by_default(self):
        self.assertTrue(CFG.cfg_tile_vars["bld_procgen_library"]["default"])
        self.assertTrue(
            CFG.cfg_global_tile_vars["global_bld_procgen_library"]["default"]
        )
        self.assertTrue(CFG.Tile(12, 34, "").bld_procgen_library)


if __name__ == "__main__":
    unittest.main()
