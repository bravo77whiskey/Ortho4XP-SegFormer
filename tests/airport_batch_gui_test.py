"""Airport selection's optional batch launch, without building scenery."""

import sys
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import O4_GUI_Utils as GUI

STEPS = list(GUI.Ortho4XP_Earth_Preview.step_ckbtn)


def steps(*wanted):
    return {step: step in wanted for step in STEPS}


class AirportBatchGuiTest(unittest.TestCase):
    def setUp(self):
        self.earth = mock.Mock()
        self.parent = SimpleNamespace(
            custom_build_dir_entry=mock.Mock(),
            config=mock.Mock(),
            update_idletasks=mock.Mock(),
            get_lat_lon=mock.Mock(return_value=(0, 0)),
            load_tile_cfg=mock.Mock(),
            earth_window=self.earth,
            map_list=["BI", "GO2"],
            default_website=mock.Mock(),
        )
        self.parent.default_website.get.return_value = "BI"
        self.parent.custom_build_dir_entry.get.return_value = "test-tiles/"
        self.result = {
            "airports": [
                {"icao": "RCKH", "home": (22, 120), "tiles": [(22, 120), (23, 120)]},
            ],
            "tiles": [(22, 120), (23, 120)], "center": (22, 120),
            "created": [], "written": [], "listed": [], "year_conflicts": [],
        }
        for patch in (
            mock.patch.object(GUI, "Ortho4XP_Airport_Tiles_Dialog"),
            mock.patch.object(GUI.TILE, "prepare_airport_batch", return_value=self.result),
            mock.patch.object(GUI.UI, "vprint"),
            mock.patch.object(GUI.messagebox, "showwarning"),
            mock.patch.object(GUI.messagebox, "showerror"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def choose(self, choice):
        GUI.Ortho4XP_Airport_Tiles_Dialog.return_value.result = choice
        GUI.Ortho4XP_GUI.select_airport_tiles(self.parent)

    def test_cancel_does_not_prepare_or_build(self):
        self.choose(None)
        GUI.TILE.prepare_airport_batch.assert_not_called()
        self.earth.batch_build.assert_not_called()

    def test_unchecked_selects_tiles_without_building(self):
        self.choose(("RCKH", {"RCKH": 2024}, {"RCKH": "GO2"}, None))
        GUI.Ortho4XP_Airport_Tiles_Dialog.assert_called_once_with(
            self.parent, mock.ANY, ["BI", "GO2"], "BI"
        )
        GUI.TILE.prepare_airport_batch.assert_called_once_with(
            "RCKH", "test-tiles/", years={"RCKH": 2024}, providers={"RCKH": "GO2"}
        )
        self.earth.show_tiles.assert_called_once_with(self.result["tiles"], (22, 120))
        self.earth.batch_build.assert_not_called()

    def test_checked_builds_each_tile_its_airports_steps(self):
        self.result.update({
            "airports": [
                {"icao": "RCKH", "home": (22, 120), "tiles": [(22, 120), (23, 120)]},
                {"icao": "RCTP", "home": (25, 121), "tiles": [(25, 121), (23, 120)]},
                {"icao": "RCBS", "home": (24, 118), "tiles": [(24, 118)]},
            ],
            "tiles": [(22, 120), (23, 120), (25, 121), (24, 118)],
        })
        self.choose((
            "RCKH, RCTP, RCBS",
            {"RCKH": 2025, "RCTP": 2025, "RCBS": 2025},
            {"RCKH": "BI", "RCTP": "BI", "RCBS": "BI"},
            {"RCKH": steps("dsf"), "RCTP": steps("bld_overlay"), "RCBS": steps()},
        ))
        calls = [call[0] for call in self.earth.mock_calls]
        self.assertLess(calls.index("show_tiles"), calls.index("batch_build"))
        # A tile two airports reach builds both their steps; an airport with
        # no step still has its tiles in the batch, so its zones are planned.
        self.earth.batch_build.assert_called_once_with(tile_steps={
            (22, 120): {"dsf"},
            (23, 120): {"dsf", "bld_overlay"},
            (25, 121): {"bld_overlay"},
            (24, 118): set(),
        })

    def test_several_airports_are_selected_together(self):
        self.result.update({
            "airports": [
                {"icao": "RCKH", "home": (22, 120), "tiles": [(22, 120), (23, 120)]},
                {"icao": "RCBS", "home": (24, 118), "tiles": [(24, 118)]},
            ],
            "tiles": [(22, 120), (23, 120), (24, 118)],
            "center": (23, 119),
            "written": [(22, 120), (24, 118)],
            "listed": [("RCKH", (22, 120)), ("RCBS", (24, 118))],
            "year_conflicts": [((23, 120), ("RCKH", 2025), ("RCTP", 2023))],
            "provider_conflicts": [((23, 120), ("RCKH", "BI"), ("RCTP", "GO2"))],
        })
        self.parent.get_lat_lon.return_value = (24, 118)
        self.choose(("RCKH, RCBS", {"RCKH": 2025, "RCBS": 2025}, {"RCKH": "BI", "RCBS": "BI"}, None))
        self.earth.show_tiles.assert_called_once_with(
            [(22, 120), (23, 120), (24, 118)], (23, 119)
        )
        # The active tile's config was just written: its settings are reloaded.
        self.parent.load_tile_cfg.assert_called_once_with(24, 118)
        self.earth.batch_build.assert_not_called()
        logged = " ".join(str(c) for c in GUI.UI.vprint.call_args_list)
        self.assertIn("keeps RCKH's reference year 2025, not 2023", logged)
        self.assertIn("keeps RCKH's imagery BI, not GO2", logged)

    def test_invalid_airport_never_launches(self):
        GUI.TILE.prepare_airport_batch.side_effect = ValueError("Unknown airport")
        self.choose(("ZZZZ", {"ZZZZ": 2025}, {"ZZZZ": "BI"}, {"ZZZZ": steps("osm")}))
        GUI.messagebox.showwarning.assert_called_once()
        self.earth.show_tiles.assert_not_called()
        self.earth.batch_build.assert_not_called()
        self.parent.config.assert_called_with(cursor="")

    def test_new_batch_window_is_created_before_launch(self):
        self.earth.lift.side_effect = tk.TclError("destroyed window")
        with mock.patch.object(GUI, "Ortho4XP_Earth_Preview", return_value=self.earth) as preview:
            self.choose(("RCKH", {"RCKH": 2025}, {"RCKH": "BI"}, {"RCKH": steps("osm")}))
        preview.assert_called_once_with(self.parent, 22, 120)
        self.earth.show_tiles.assert_called_once()
        self.earth.batch_build.assert_called_once_with(
            tile_steps={(22, 120): {"osm"}, (23, 120): {"osm"}}
        )


class BatchWindowTileStepsTest(unittest.TestCase):
    """batch_build(tile_steps=...) builds exactly those tiles with their steps."""

    def setUp(self):
        self.window = SimpleNamespace(
            parent=SimpleNamespace(config_window=None),
            step_ckbtn=GUI.Ortho4XP_Earth_Preview.step_ckbtn,
            v_={label: mock.Mock() for label in
                list(GUI.Ortho4XP_Earth_Preview.step_ckbtn.values()) + ["Override tile configs"]},
            dico_tiles_todo={(1, 1): None},
            custom_build_dir="",
            confirm_no_live_overlap=mock.Mock(return_value=True),
            confirm_resume=mock.Mock(return_value=""),
            launch_batch=mock.Mock(),
        )
        self.window.v_["Override tile configs"].get.return_value = 0
        self.window.selected_steps = lambda: {
            step: self.window.v_[label].set.call_args == mock.call(1)
            for step, label in self.window.step_ckbtn.items()
        }

    def test_steps_union_is_shown_and_tiles_come_from_the_plan(self):
        tile_steps = {(22, 120): {"dsf"}, (23, 120): {"dsf", "veg_overlay"}}
        GUI.Ortho4XP_Earth_Preview.batch_build(self.window, tile_steps=tile_steps)
        for step, label in self.window.step_ckbtn.items():
            self.window.v_[label].set.assert_called_once_with(
                1 if step in ("dsf", "veg_overlay") else 0
            )
        args = self.window.launch_batch.call_args[0]
        self.assertEqual(args[0], [(22, 120), (23, 120)])  # not the map selection
        self.assertEqual(args[4], tile_steps)
        self.assertEqual(self.window.confirm_resume.call_args[0][3], tile_steps)


class AirportPresetTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / "presets.json"
        self.enterContext(mock.patch.object(GUI.PRESETS, "preset_path", return_value=self.path))

    def test_builtin_steps_match_batch_keys(self):
        presets = GUI.PRESETS.BUILTINS
        self.assertEqual(set(presets["Full build"]), set(STEPS))
        for selected in presets.values():
            self.assertTrue(set(selected) <= set(STEPS))

    def test_usage_is_optional_and_ties_keep_the_original_order(self):
        presets = GUI.PRESETS
        custom = {"Z": ["osm"], "A": ["mask"]}
        for invalid in ("{", "[]", '{"Z":true,"A":-1,"Base tile":"10"}'):
            presets.usage_path().write_text(invalid)
            self.assertEqual(presets.menu_groups(custom), ([], list(presets.BUILTINS), ["Z", "A"]))
        for name in ("A", "Z", "Base tile", "A"):
            presets.update_usage(name)
        used, builtins, unused = presets.menu_groups(custom)
        self.assertEqual(used, ["A", "Base tile", "Z"])
        self.assertNotIn("Base tile", builtins)
        self.assertEqual(unused, [])
        self.assertFalse(self.path.exists())

    def test_invalid_file_survives_save_attempt(self):
        for invalid in ('{', '[]', '{"Unknown":["oops"]}', '{"Full build":[]}'):
            self.path.write_text(invalid)
            with self.assertRaises(ValueError):
                GUI.PRESETS.save({}, {"New": ["mask"]})
            self.assertEqual(self.path.read_text(), invalid)

    def test_stale_dialog_cannot_clobber_newer_presets(self):
        GUI.PRESETS.save({}, {"First": ["mask"]})
        with self.assertRaises(ValueError):
            GUI.PRESETS.save({}, {"Second": ["osm"]})
        self.assertEqual(GUI.PRESETS.load(), {"First": ["mask"]})

    def test_invalid_imagery_preset_does_not_get_overwritten(self):
        for invalid in ('{"provider":"BI"}', '{"steps":[]}', '{"steps":[],"provider":null}',
                        '{"steps":[],"provider":" "}', '{"steps":["oops"],"provider":"BI"}'):
            self.path.write_text('{"Test":' + invalid + '}')
            with self.assertRaises(ValueError):
                GUI.PRESETS.save({}, {})

    def test_failed_replace_preserves_last_save_and_cleans_temp_file(self):
        previous = {"Original": ["dsf"]}
        GUI.PRESETS.save({}, previous)
        with mock.patch.object(Path, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                GUI.PRESETS.save(previous, {})
        self.assertEqual(GUI.PRESETS.load(), previous)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])


class AirportDialogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root = tk.Tk()
        except tk.TclError as exc:
            raise unittest.SkipTest(f"no Tk display: {exc}")
        cls.root.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(folder) / "presets.json"
        self.enterContext(mock.patch.object(GUI.PRESETS, "preset_path", return_value=path))

    def run_dialog(self, act, default_year=2025):
        """Open the dialog, let act(dialog) inspect and fill it, return result."""
        captured = {}

        def step():
            dialog = next(
                child for child in self.root.winfo_children()
                if isinstance(child, GUI.Ortho4XP_Airport_Tiles_Dialog)
            )
            dialog.update_idletasks()
            try:
                act(dialog, captured)
            except Exception as exc:
                captured["error"] = exc
                dialog.cancel()

        self.root.after(100, step)
        dialog = GUI.Ortho4XP_Airport_Tiles_Dialog(
            self.root, default_year, ["BI", "GO2", "EOX", "Arc"], "BI"
        )
        if "error" in captured:
            raise captured["error"]
        return dialog.result, captured

    def preset_menu(self, dialog, icao=None):
        button = dialog.preset_buttons[icao]
        menu = button.nametowidget(button.cget("menu"))
        menu.tk.call(menu.cget("postcommand"))
        return menu

    def test_most_used_presets_rank_across_rows_and_dialogs(self):
        custom = {
            "Normal": ["dsf"],
            "Normal (BI)": {"steps": ["dsf"], "provider": "BI"},
            "Normal (Arc)": {"steps": ["dsf"], "provider": "Arc"},
        }
        GUI.PRESETS.save({}, custom)
        original = GUI.PRESETS.preset_path().read_bytes()

        def choose(dialog, captured):
            dialog.start_batch.set(True)
            dialog.icao_var.set("RCKH, RCBS, RCTP")
            self.preset_menu(dialog).invoke("Normal (BI)")
            self.preset_menu(dialog, "RCTP").invoke("Base tile")
            self.preset_menu(dialog, "RCKH").invoke("Normal (Arc)")
            self.preset_menu(dialog, "RCBS").invoke("Normal (Arc)")
            dialog.icao_var.set("RCKH, RCBS, RCTP, RJTT")
            dialog.refresh_preset_labels()
            self.assertEqual(self.preset_menu(dialog).entrycget(0, "label"), "Normal (Arc)")
            dialog.cancel()

        def reopen(dialog, captured):
            dialog.start_batch.set(True)
            dialog.icao_var.set("RCKH")
            menu = self.preset_menu(dialog, "RCKH")
            names = [menu.entrycget(i, "label") for i in range(menu.index("end") + 1)
                     if menu.type(i) == "command"]
            self.assertEqual(names[:3], ["Normal (Arc)", "Base tile", "Normal (BI)"])
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(names[-2:], ["Save as preset…", "Save with BI imagery…"])
            self.assertEqual(dialog.chosen_steps(), {"RCKH": steps(*STEPS)})
            dialog.cancel()

        self.run_dialog(choose)
        self.run_dialog(reopen)
        self.assertEqual(GUI.PRESETS.usage_counts(), {
            "Normal (BI)": 1, "Base tile": 1, "Normal (Arc)": 2,
        })
        self.assertEqual(GUI.PRESETS.preset_path().read_bytes(), original)

    def test_usage_write_failure_does_not_block_selection(self):
        def act(dialog, captured):
            dialog.start_batch.set(True)
            dialog.icao_var.set("RCKH")
            with mock.patch.object(GUI.PRESETS, "_write_json", side_effect=PermissionError), \
                    self.assertLogs(GUI.PRESETS.__name__, level="WARNING"):
                self.preset_menu(dialog).invoke("Base tile")
            dialog.ok()

        result, _ = self.run_dialog(act)
        self.assertEqual(result[3], {"RCKH": steps("osm", "mesh", "mask", "dsf")})

    def test_preset_colours_follow_theme_including_hover_and_submenu(self):
        def act(dialog, captured):
            colors = GUI.THEME.palette()
            self.assertEqual(dialog.cget("bg"), colors["background"])
            dialog.start_batch.set(True)
            dialog.icao_var.set("RCKH")
            dialog.custom_presets = {"Mine": ["mask"]}
            style = GUI.ttk.Style(dialog)
            for icao, button in dialog.preset_buttons.items():
                name = button.cget("style")
                for state, bg, fg in (
                    ((), "entry_background", "entry_foreground"),
                    (("active",), "hover_background", "button_foreground"),
                    (("active", "pressed"), "select_background", "select_foreground"),
                    (("disabled", "active"), "background", "muted"),
                ):
                    self.assertEqual(style.lookup(name, "background", state), colors[bg])
                    self.assertEqual(style.lookup(name, "foreground", state), colors[fg])
                    self.assertEqual(style.lookup(name, "arrowcolor", state), colors[fg])
                menu = self.preset_menu(dialog, icao)
                delete = menu.nametowidget(menu.entrycget("Delete preset", "menu"))
                for popup in (menu, delete):
                    for option, key in (
                        ("background", "entry_background"),
                        ("foreground", "entry_foreground"),
                        ("activebackground", "select_background"),
                        ("activeforeground", "select_foreground"),
                    ):
                        self.assertEqual(str(popup.cget(option)), colors[key])
            dialog.cancel()

        self.addCleanup(GUI.THEME.apply_ttk_style, GUI.ttk.Style(self.root))
        for theme in ("dark", "light"):
            with self.subTest(theme=theme), mock.patch.object(GUI.THEME, "ui_theme", theme):
                GUI.THEME.apply_ttk_style(GUI.ttk.Style(self.root))
                self.run_dialog(act)

    def test_presets_apply_to_all_or_one_and_keep_other_settings(self):
        def act(dialog, captured):
            dialog.icao_var.set("RCKH, RCBS")
            self.assertTrue(all(b.instate(["disabled"]) for b in dialog.preset_buttons.values()))
            dialog.start_batch.set(True)
            dialog.update_step_state()
            self.assertTrue(all(b.instate(["!disabled"]) for b in dialog.preset_buttons.values()))
            dialog.row("RCBS")["provider"].set("EOX")
            dialog.row("RCBS")["year"].set("2023")
            self.preset_menu(dialog).invoke("Base tile")
            self.preset_menu(dialog, "RCBS").invoke("Generated overlays")
            dialog.icao_var.set("RCKH, RCBS, RCTP")
            self.assertEqual(dialog.preset_buttons["RCBS"].cget("text"), "Generated overlays")
            dialog.step_buttons[-1].invoke()
            self.assertEqual(dialog.preset_buttons["RCTP"].cget("text"), "Custom")
            dialog.ok()

        result, _ = self.run_dialog(act)
        _, years, imagery, selected = result
        self.assertEqual(years["RCBS"], 2023)
        self.assertEqual(imagery["RCBS"], "EOX")
        self.assertEqual(selected, {
            "RCKH": steps("osm", "mesh", "mask", "dsf"),
            "RCBS": steps("bld_overlay", "veg_overlay", "grass_overlay"),
            "RCTP": steps("osm", "mesh", "mask", "dsf", "grass_overlay"),
        })

    def test_imagery_variants_apply_to_all_or_one_and_follow_provider_changes(self):
        variants = {p: {"steps": ["dsf"], "provider": p} for p in ("BI", "Arc", "GO2")}
        GUI.PRESETS.save({}, {"Original": ["dsf"], **variants})

        def act(dialog, captured):
            dialog.start_batch.set(True)
            dialog.icao_var.set("RCKH, RCBS")
            dialog.row("RCBS")["year"].set("2023")
            self.preset_menu(dialog).invoke("Arc")
            self.assertEqual(dialog.chosen_providers(), {"RCKH": "Arc", "RCBS": "Arc"})
            self.preset_menu(dialog, "RCBS").invoke("GO2")
            dialog.icao_var.set("RCKH, RCBS, RCTP")
            self.assertEqual(dialog.preset_buttons["RCBS"].cget("text"), "GO2")
            self.assertEqual(dialog.preset_buttons["RCTP"].cget("text"), "Arc")
            combo = dialog.table.grid_slaves(row=2, column=2)[0]
            combo.set("BI")
            combo.event_generate("<<ComboboxSelected>>")
            self.assertEqual(dialog.preset_buttons["RCKH"].cget("text"), "BI")
            self.preset_menu(dialog, "RCTP").invoke("Original")
            self.assertEqual(dialog.preset_buttons["RCTP"].cget("text"), "Original")
            dialog.ok()

        result, _ = self.run_dialog(act)
        self.assertEqual(result[1]["RCBS"], 2023)
        self.assertEqual(result[2], {"RCKH": "BI", "RCBS": "GO2", "RCTP": "Arc"})
        self.assertEqual(result[3], {code: steps("dsf") for code in result[2]})

    def test_save_with_imagery_and_reopen(self):
        def save(dialog, captured):
            dialog.start_batch.set(True)
            dialog.icao_var.set("RCBS")
            dialog.row("RCBS")["provider"].set("GO2")
            dialog.apply_preset("RCBS", "Base tile")
            with mock.patch.object(GUI.simpledialog, "askstring", return_value="My tile"):
                self.preset_menu(dialog, "RCBS").invoke("Save with GO2 imagery…")
            dialog.cancel()

        def reuse(dialog, captured):
            dialog.start_batch.set(True)
            dialog.update_step_state()
            self.preset_menu(dialog).invoke("My tile")
            dialog.icao_var.set("RCBS")
            dialog.ok()

        self.run_dialog(save)
        result, _ = self.run_dialog(reuse)
        self.assertEqual(result[2], {"RCBS": "GO2"})
        self.assertEqual(result[3], {"RCBS": steps("osm", "mesh", "mask", "dsf")})

    def test_unavailable_provider_leaves_all_rows_unchanged(self):
        GUI.PRESETS.save({}, {"Missing": {"steps": ["dsf"], "provider": "Absent"}})

        def act(dialog, captured):
            dialog.start_batch.set(True)
            dialog.icao_var.set("RCKH")
            with mock.patch.object(GUI.messagebox, "showwarning") as warning:
                self.preset_menu(dialog).invoke("Missing")
                warning.assert_called_once()
            self.assertEqual(GUI.PRESETS.usage_counts(), {})
            self.assertEqual(dialog.all_provider.get(), "BI")
            dialog.ok()

        result, _ = self.run_dialog(act)
        self.assertEqual(result[2], {"RCKH": "BI"})
        self.assertEqual(result[3], {"RCKH": steps(*STEPS)})

    def test_custom_preset_saved_from_one_row_reopens_and_can_be_deleted(self):
        def save(dialog, captured):
            dialog.start_batch.set(True)
            dialog.icao_var.set("RCKH, RCBS")
            self.preset_menu(dialog, "RCBS").invoke("No steps")
            dialog.step_buttons[-1].invoke()
            with mock.patch.object(GUI.simpledialog, "askstring", return_value=" Grass only "):
                self.preset_menu(dialog, "RCBS").invoke("Save as preset…")
            self.assertEqual(dialog.chosen_steps()["RCKH"], steps(*STEPS))
            dialog.cancel()

        def reuse(dialog, captured):
            dialog.start_batch.set(True)
            dialog.update_step_state()
            self.preset_menu(dialog).invoke("Grass only")
            dialog.icao_var.set("RCKH, RCBS")
            menu = self.preset_menu(dialog)
            delete = menu.nametowidget(menu.entrycget("Delete preset", "menu"))
            with mock.patch.object(GUI.messagebox, "askyesno", return_value=True):
                delete.invoke("Grass only")
            self.assertEqual(dialog.preset_buttons[None].cget("text"), "Custom")
            dialog.ok()

        self.run_dialog(save)
        self.assertEqual(GUI.PRESETS.load(), {"Grass only": ["grass_overlay"]})
        result, _ = self.run_dialog(reuse)
        self.assertEqual(result[3], {"RCKH": steps("grass_overlay"), "RCBS": steps("grass_overlay")})
        self.assertEqual(GUI.PRESETS.load(), {})
        self.assertNotIn("Grass only", GUI.PRESETS.usage_counts())

    def test_replace_requires_confirmation_and_builtins_are_protected(self):
        GUI.PRESETS.save({}, {"Mine": ["mask"]})

        def act(dialog, captured):
            dialog.start_batch.set(True)
            dialog.update_step_state()
            dialog.apply_preset(None, "Imagery + DSF")
            with (
                mock.patch.object(GUI.simpledialog, "askstring", side_effect=[
                    "full build", "MINE", "mine"
                ]),
                mock.patch.object(GUI.messagebox, "showwarning") as warning,
                mock.patch.object(GUI.messagebox, "askyesno", side_effect=[False, True]),
            ):
                dialog.save_preset(None)
                warning.assert_called_once()
                dialog.save_preset(None)
                self.assertEqual(GUI.PRESETS.load(), {"Mine": ["mask"]})
                dialog.save_preset(None)
            dialog.cancel()

        self.run_dialog(act)
        self.assertEqual(GUI.PRESETS.load(), {"Mine": ["dsf"]})

    def test_checkbox_is_beside_entry_and_off_by_default(self):
        def act(dialog, captured):
            entry = dialog.icao_entry
            checkbox = next(
                child for child in entry.master.winfo_children()
                if isinstance(child, tk.Checkbutton)
            )
            captured["default"] = dialog.start_batch.get()
            captured["beside"] = (
                checkbox.winfo_x() >= entry.winfo_x() + entry.winfo_width()
                and abs(checkbox.winfo_y() - entry.winfo_y()) < 10
            )
            entry.insert(0, " rckh ")
            dialog.ok()

        result, captured = self.run_dialog(act)
        self.assertFalse(captured["default"])
        self.assertTrue(captured["beside"])
        self.assertEqual(result, ("RCKH", {"RCKH": 2025}, {"RCKH": "BI"}, None))

    def test_each_airport_gets_a_row_with_its_own_year_and_steps(self):
        def act(dialog, captured):
            captured["locked"] = {
                str(button.cget("state")) for button in dialog.step_buttons
            }
            dialog.icao_entry.insert(0, "RCKH, RCBS")
            captured["rows"] = sorted(dialog.rows)
            captured["initial"] = dialog.chosen_steps()
            dialog.start_batch.set(True)
            dialog.update_step_state()
            captured["unlocked"] = {
                str(button.cget("state")) for button in dialog.step_buttons
            }
            dialog.row("RCBS")["year"].set("2023")
            dialog.row("RCBS")["steps"]["clouds"].set(False)
            # The All imagery reaches every airport; a row can then differ.
            dialog.all_provider.set("GO2")
            dialog.set_all_providers()
            dialog.row("RCBS")["provider"].set("EOX")
            # The All column toggle reaches every airport.
            dialog.all_steps["mask"].set(False)
            dialog.set_all_steps("mask")
            dialog.ok()

        result, captured = self.run_dialog(act)
        self.assertEqual(captured["locked"], {"disabled"})
        self.assertEqual(captured["unlocked"], {"normal"})
        self.assertEqual(captured["rows"], ["RCBS", "RCKH"])
        self.assertEqual(
            captured["initial"],
            {"RCKH": steps(*STEPS), "RCBS": steps(*STEPS)},
        )
        icaos, years, providers, chosen = result
        self.assertEqual(icaos, "RCKH, RCBS")
        self.assertEqual(years, {"RCKH": 2025, "RCBS": 2023})
        self.assertEqual(providers, {"RCKH": "GO2", "RCBS": "EOX"})
        everything_but = lambda *off: steps(*(s for s in STEPS if s not in off))  # noqa: E731
        self.assertEqual(chosen, {
            "RCKH": everything_but("mask"),
            "RCBS": everything_but("mask", "clouds"),
        })

    def test_a_row_keeps_its_settings_while_the_code_is_retyped(self):
        def act(dialog, captured):
            dialog.icao_var.set("RCKH, RCBS")
            dialog.row("RCBS")["year"].set("2022")
            dialog.icao_var.set("RCKH")
            dialog.icao_var.set("RCKH, RCBS")
            captured["year"] = dialog.row("RCBS")["year"].get()
            dialog.all_year.set("2024")
            dialog.set_all_years()
            captured["all"] = dialog.chosen_years()
            dialog.cancel()

        result, captured = self.run_dialog(act)
        self.assertIsNone(result)
        self.assertEqual(captured["year"], "2022")
        self.assertEqual(captured["all"], {"RCKH": 2024, "RCBS": 2024})

    def _validate(self, codes, start, chosen_steps, years=None, providers=None):
        dialog = SimpleNamespace(
            codes=lambda: codes,
            start_batch=mock.Mock(),
            chosen_years=lambda: years if years is not None else {c: 2025 for c in codes},
            chosen_providers=lambda: (
                providers if providers is not None else {c: "BI" for c in codes}
            ),
            chosen_steps=lambda: chosen_steps,
            years_on_server=lambda _years: True,
        )
        dialog.start_batch.get.return_value = start
        with mock.patch.object(GUI.messagebox, "showwarning") as warning:
            ok = GUI.Ortho4XP_Airport_Tiles_Dialog.validate(dialog)
        return ok, warning.call_count

    def test_blank_code_keeps_dialog_open(self):
        self.assertEqual(self._validate([], False, {}), (False, 1))

    def test_starting_without_any_step_keeps_dialog_open(self):
        none = {"RCKH": steps(), "RCBS": steps()}
        self.assertEqual(self._validate(["RCKH", "RCBS"], True, none), (False, 1))
        self.assertEqual(self._validate(["RCKH", "RCBS"], False, none), (True, 0))
        some = {"RCKH": steps(), "RCBS": steps("dsf")}
        self.assertEqual(self._validate(["RCKH", "RCBS"], True, some), (True, 0))

    def test_an_airport_without_imagery_keeps_dialog_open(self):
        some = {"RCKH": steps("dsf")}
        self.assertEqual(
            self._validate(["RCKH"], True, some, providers={"RCKH": ""}), (False, 1)
        )

    def test_a_year_that_is_not_a_number_keeps_dialog_open(self):
        dialog = SimpleNamespace(
            codes=lambda: ["RCKH"],
            chosen_years=mock.Mock(side_effect=ValueError),
        )
        with mock.patch.object(GUI.messagebox, "showwarning") as warning:
            self.assertFalse(GUI.Ortho4XP_Airport_Tiles_Dialog.validate(dialog))
        warning.assert_called_once()

    def test_years_other_than_the_default_are_checked_on_the_server(self):
        import O4_Color_Build as CCB

        dialog = SimpleNamespace(default_year="2025")
        with mock.patch.object(CCB, "check_year", return_value=(False, "no 2015")) as check, \
                mock.patch.object(GUI.messagebox, "showwarning") as warning:
            ok = GUI.Ortho4XP_Airport_Tiles_Dialog.years_on_server(
                dialog, {"RCKH": 2025, "RCBS": 2015}
            )
        self.assertFalse(ok)
        check.assert_called_once_with(2015)
        warning.assert_called_once()


if __name__ == "__main__":
    unittest.main()
