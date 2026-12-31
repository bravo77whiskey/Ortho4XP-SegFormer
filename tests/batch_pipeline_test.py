"""Batch builds run one tile's overlays while the next tile's steps are built."""

import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import O4_UI_Utils as UI  # noqa: E402
import O4_Tile_Utils as TILE  # noqa: E402


class _Tile:
    def __init__(self):
        self.lat = self.lon = None
        self.custom_build_dir = ""
        self.build_dir = ""
        self.dem = None

    def read_from_config(self, *a, **kw):
        return 1

    def make_dirs(self):
        pass


class BatchPipelineTest(unittest.TestCase):
    TILES = [(10, 20), (10, 21), (10, 22)]

    def _run(self, pipelined, overlay_s=0.3, dsf_s=0.05, overlay_errors=None,
             do_color=False, do_clouds=False, retry=None, tile_steps=None,
             do_grass=False, grass_error=None, do_bld=True, do_veg=True):
        events = []
        self.overlay_calls = []
        self.grass_calls = []
        lock = threading.Lock()
        done = set()
        inline = []
        fills = []

        def log(kind, lat, lon):
            with lock:
                events.append((time.perf_counter(), kind, (lat, lon)))

        def build_tile(tile):
            log("dsf_start", tile.lat, tile.lon)
            inline.append((tile.color_correction, tile.color_fill_clouds))
            time.sleep(dsf_s)
            log("dsf_end", tile.lat, tile.lon)
            return 1

        def build_color(tile, correct, fill):
            log("color", tile.lat, tile.lon)
            fills.append((correct, fill))
            return 1

        def overlays(lat, lon, build_dir, do_bld=True, do_veg=True):
            log("ovl_start", lat, lon)
            self.overlay_calls.append(((lat, lon), do_bld, do_veg))
            time.sleep(overlay_s)
            log("ovl_end", lat, lon)
            return dict(overlay_errors or {"bld": None, "veg": None})

        def grass(lat, lon, build_dir):
            log("grass", lat, lon)
            self.grass_calls.append((lat, lon))
            if grass_error:
                raise grass_error
            return True

        patches = [
            mock.patch.object(TILE.PIPELINE, "process_grass_tile", grass),
            mock.patch.object(TILE, "build_tile", build_tile),
            mock.patch.object(TILE, "build_color", build_color),
            mock.patch.object(TILE.PIPELINE, "process_overlays_tile", overlays),
            mock.patch.object(TILE.PIPELINE, "apply_tile_settings", lambda *a, **kw: None),
            mock.patch.object(TILE.SLINK, "auto_link_tile",
                              lambda tile, *a, **kw: self.linked.append((tile.lat, tile.lon))),
            mock.patch.object(TILE, "_clear_todo_marker", lambda *a, **kw: None),
            mock.patch.object(TILE.BSTATE, "begin", lambda *a, **kw: None),
            mock.patch.object(TILE.BSTATE, "release", lambda *a, **kw: None),
            mock.patch.object(TILE.BSTATE, "complete", lambda *a, **kw: None),
            mock.patch.object(TILE.BSTATE, "is_done", lambda lat, lon, step: (lat, lon, step) in done),
            mock.patch.object(TILE.BSTATE, "mark_done", lambda lat, lon, step: done.add((lat, lon, step))),
            mock.patch.object(TILE.FNAMES, "build_dir", lambda *a, **kw: ""),
            mock.patch.object(UI, "lvprint", lambda *a, **kw: self.logged.append(a)),
            mock.patch.object(UI, "vprint", lambda *a, **kw: None),
            mock.patch.object(UI, "exit_message_and_bottom_line", lambda *a, **kw: None),
            mock.patch.dict(os.environ, {"O4_BATCH_PIPELINE": "1" if pipelined else "0"}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        UI.red_flag = False
        UI.is_working = 0
        self.logged = []
        self.linked = []
        result = TILE.build_tile_list(
            _Tile(), self.TILES, False, False, False, True, False,
            do_bld_overlay=do_bld, do_veg_overlay=do_veg,
            do_color=do_color, do_clouds=do_clouds, retry=retry,
            tile_steps=tile_steps, do_grass_overlay=do_grass,
        )
        self.inline = inline
        self.fills = fills
        return result, events, done

    @staticmethod
    def _at(events, kind, tile):
        return next(t for t, k, tl in events if k == kind and tl == tile)

    def test_next_tile_is_built_while_overlays_run(self):
        result, events, done = self._run(pipelined=True)
        self.assertEqual(result, 1)
        a, b = self.TILES[0], self.TILES[1]
        self.assertLess(self._at(events, "dsf_start", b), self._at(events, "ovl_end", a))

    def test_overlays_of_two_tiles_never_overlap(self):
        _, events, _ = self._run(pipelined=True)
        intervals = sorted(
            (self._at(events, "ovl_start", tile), self._at(events, "ovl_end", tile), tile)
            for tile in self.TILES
        )
        for (_s1, e1, _t1), (s2, _e2, _t2) in zip(intervals, intervals[1:]):
            self.assertLessEqual(e1, s2)

    def test_a_tiles_overlays_start_after_its_own_dsf(self):
        _, events, _ = self._run(pipelined=True)
        for tile in self.TILES:
            self.assertLessEqual(self._at(events, "dsf_end", tile), self._at(events, "ovl_start", tile))

    def test_every_overlay_step_is_journalled(self):
        _, _, done = self._run(pipelined=True)
        for lat, lon in self.TILES:
            self.assertIn((lat, lon, "bld_overlay"), done)
            self.assertIn((lat, lon, "veg_overlay"), done)

    def test_pipelining_can_be_switched_off(self):
        _, events, _ = self._run(pipelined=False)
        a, b = self.TILES[0], self.TILES[1]
        self.assertGreaterEqual(self._at(events, "dsf_start", b), self._at(events, "ovl_end", a))

    def test_tiles_whose_step_3_did_not_run_are_linked_after_their_overlays(self):
        # (10, 21) only redoes its vegetation overlay: Step 3, which links a
        # tile, does not run for it, so the overlays link it. (10, 22) runs
        # Step 3 (stubbed here), which links it itself.
        self._run(pipelined=True, overlay_s=0.01,
                  retry={(10, 21): {"veg_overlay"}, (10, 22): {"dsf"}})
        self.assertEqual(self.linked, [(10, 21)])

    def test_a_retry_runs_only_the_steps_it_retries(self):
        result, events, done = self._run(
            pipelined=True, overlay_s=0.01, retry={(10, 21): {"veg_overlay"}, (10, 22): {"dsf"}},
        )
        self.assertEqual(result, 1)
        self.assertEqual([tile for _t, kind, tile in events if kind == "dsf_start"], [(10, 22)])
        self.assertEqual(self.overlay_calls, [((10, 21), False, True)])
        snap = TILE.PROG.snapshot()["run"]
        self.assertEqual(snap["title"], "Retry")
        states = {(t["name"], s["key"]): s["state"] for t in snap["tiles"] for s in t["steps"]}
        self.assertEqual(states[("+10+022", "dsf")], TILE.PROG.DONE)
        self.assertEqual(states[("+10+020", "dsf")], TILE.PROG.SKIPPED)
        self.assertEqual(states[("+10+021", "bld_overlay")], TILE.PROG.SKIPPED)

    def test_an_airport_batch_builds_each_tile_its_own_steps(self):
        result, events, done = self._run(
            pipelined=True, overlay_s=0.01,
            tile_steps={(10, 20): {"dsf"}, (10, 21): {"veg_overlay"}, (10, 22): set()},
        )
        self.assertEqual(result, 1)
        self.assertEqual([tile for _t, kind, tile in events if kind == "dsf_start"], [(10, 20)])
        self.assertEqual(self.overlay_calls, [((10, 21), False, True)])
        snap = TILE.PROG.snapshot()["run"]
        self.assertEqual(snap["title"], "Batch")
        # The progress tree shows only the steps each tile builds.
        shown = {t["name"]: [s["key"] for s in t["steps"]] for t in snap["tiles"]}
        self.assertEqual(shown, {"+10+020": ["dsf"], "+10+021": ["veg_overlay"], "+10+022": []})
        states = {(t["name"], s["key"]): s["state"] for t in snap["tiles"] for s in t["steps"]}
        self.assertEqual(states[("+10+020", "dsf")], TILE.PROG.DONE)
        # The log names the steps each tile builds.
        lines = [" ".join(map(str, a[1:])) for a in self.logged]
        self.assertIn("[Batch] Steps for this tile: DSF.", lines)
        self.assertIn("[Batch] Steps for this tile: VEG.", lines)

    def test_a_failed_overlay_is_not_journalled(self):
        _, _, done = self._run(
            pipelined=True, overlay_errors={"bld": RuntimeError("boom"), "veg": None},
        )
        for lat, lon in self.TILES:
            self.assertNotIn((lat, lon, "bld_overlay"), done)
            self.assertIn((lat, lon, "veg_overlay"), done)

    def test_grass_runs_as_its_own_step_after_the_overlays(self):
        result, events, done = self._run(pipelined=True, overlay_s=0.01, do_grass=True)
        self.assertEqual(result, 1)
        self.assertEqual(sorted(self.grass_calls), sorted(self.TILES))
        for tile in self.TILES:
            self.assertLessEqual(self._at(events, "ovl_end", tile), self._at(events, "grass", tile))
            self.assertIn((*tile, "grass_overlay"), done)

    def test_grass_alone_runs_no_other_overlay(self):
        _, _, done = self._run(pipelined=True, overlay_s=0.01, do_grass=True, do_bld=False, do_veg=False)
        self.assertEqual(self.overlay_calls, [])
        self.assertEqual(self.grass_calls, self.TILES)
        self.assertNotIn((10, 20, "veg_overlay"), done)

    def test_a_failed_grass_step_is_not_journalled(self):
        _, _, done = self._run(pipelined=True, overlay_s=0.01, do_grass=True,
                               grass_error=RuntimeError("boom"))
        for lat, lon in self.TILES:
            self.assertNotIn((lat, lon, "grass_overlay"), done)
            self.assertIn((lat, lon, "veg_overlay"), done)
        snap = TILE.PROG.snapshot()["run"]
        states = {(t["name"], s["key"]): s["state"] for t in snap["tiles"] for s in t["steps"]}
        self.assertEqual(states[("+10+020", "grass_overlay")], TILE.PROG.FAILED)

    def test_colour_steps_run_after_dsf_and_before_the_overlays(self):
        _, events, done = self._run(pipelined=True, do_color=True, do_clouds=True)
        for tile in self.TILES:
            steps = [t for t, k, tl in events if k == "color" and tl == tile]
            self.assertEqual(len(steps), 2)
            self.assertLessEqual(self._at(events, "dsf_end", tile), min(steps))
            self.assertLessEqual(max(steps), self._at(events, "ovl_start", tile))
            self.assertIn((*tile, "color"), done)
            self.assertIn((*tile, "clouds"), done)
        # With both selected the colour step fills clouds too; the cloud step
        # then only checks.
        self.assertEqual(self.fills, [(True, True), (False, True)] * len(self.TILES))
        # Step 3 corrects inline when the colour steps follow it.
        self.assertEqual(self.inline, [(True, True)] * len(self.TILES))

    def test_without_colour_steps_step_3_does_not_correct(self):
        _, events, _ = self._run(pipelined=True)
        self.assertEqual(self.inline, [(False, False)] * len(self.TILES))
        self.assertFalse([e for e in events if e[1] == "color"])

    def test_colour_step_alone_does_not_fill(self):
        _, _, done = self._run(pipelined=True, do_color=True)
        self.assertEqual(self.fills, [(True, False)] * len(self.TILES))
        self.assertEqual(self.inline, [(True, False)] * len(self.TILES))
        self.assertNotIn((10, 20, "clouds"), done)

    def test_cloud_step_alone_does_not_correct(self):
        _, _, done = self._run(pipelined=True, do_clouds=True)
        self.assertEqual(self.fills, [(False, True)] * len(self.TILES))
        self.assertEqual(self.inline, [(False, True)] * len(self.TILES))
        self.assertNotIn((10, 20, "color"), done)


class ParallelBatchSchedulerTest(unittest.TestCase):
    """Multi-tile non-GPU parallelism, neighbor-mesh mask ordering, and CPU grass overlap."""

    def _base_patches(self, done, linked):
        return [
            mock.patch.object(TILE.PIPELINE, "apply_tile_settings", lambda *a, **kw: None),
            mock.patch.object(TILE.PIPELINE, "end_deferred_tile_cleanup", lambda *a, **kw: None),
            mock.patch.object(TILE.SLINK, "auto_link_tile",
                              lambda tile, *a, **kw: linked.append((tile.lat, tile.lon))),
            mock.patch.object(TILE, "_clear_todo_marker", lambda *a, **kw: None),
            mock.patch.object(TILE.BSTATE, "begin", lambda *a, **kw: None),
            mock.patch.object(TILE.BSTATE, "release", lambda *a, **kw: None),
            mock.patch.object(TILE.BSTATE, "complete", lambda *a, **kw: None),
            mock.patch.object(TILE.BSTATE, "is_done", lambda lat, lon, step: (lat, lon, step) in done),
            mock.patch.object(TILE.BSTATE, "mark_done", lambda lat, lon, step: done.add((lat, lon, step))),
            mock.patch.object(TILE.FNAMES, "build_dir", lambda *a, **kw: ""),
            mock.patch.object(UI, "lvprint", lambda *a, **kw: None),
            mock.patch.object(UI, "vprint", lambda *a, **kw: None),
            mock.patch.object(UI, "exit_message_and_bottom_line", lambda *a, **kw: None),
            mock.patch.dict(os.environ, {"O4_BATCH_PIPELINE": "1", "O4_BATCH_CPU_WORKERS": "3"}),
        ]

    def test_more_than_two_tiles_prep_in_parallel_while_gpu_runs(self):
        tiles = [(10, 20), (10, 21), (10, 22), (10, 23), (10, 24)]
        done = set()
        linked = []
        lock = threading.Lock()
        active_prep = 0
        max_prep = 0
        active_total = 0
        max_total = 0

        def dsf(tile):
            nonlocal active_prep, max_prep, active_total, max_total
            with lock:
                active_prep += 1
                active_total += 1
                max_prep = max(max_prep, active_prep)
                max_total = max(max_total, active_total)
            time.sleep(0.15)
            with lock:
                active_prep -= 1
                active_total -= 1
            return 1

        def overlays(lat, lon, build_dir, do_bld=True, do_veg=True):
            nonlocal active_total, max_total
            with lock:
                active_total += 1
                max_total = max(max_total, active_total)
            time.sleep(0.25)
            with lock:
                active_total -= 1
            return {"bld": None, "veg": None}

        patches = self._base_patches(done, linked) + [
            mock.patch.object(TILE, "build_tile", dsf),
            mock.patch.object(TILE.PIPELINE, "process_overlays_tile", overlays),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        UI.red_flag = False
        UI.is_working = 0

        result = TILE.build_tile_list(
            _Tile(), tiles, False, False, False, True, False,
            do_bld_overlay=True, do_veg_overlay=True,
        )
        self.assertEqual(result, 1)
        self.assertGreaterEqual(max_prep, 3)
        self.assertGreaterEqual(max_total, 4)

    def test_mask_waits_for_neighbor_meshes_without_deadlock(self):
        # 2x2 contiguous grid with only 2 prep workers: every tile's mask
        # depends on all 3 neighbors' meshes; DAG scheduling must never deadlock.
        tiles = [(10, 20), (10, 21), (11, 20), (11, 21)]
        done = set()
        linked = []
        lock = threading.Lock()
        times = {}

        def record(name, delay):
            def fn(tile):
                with lock:
                    times[(name + "_start", tile.lat, tile.lon)] = time.perf_counter()
                time.sleep(delay)
                with lock:
                    times[(name + "_end", tile.lat, tile.lon)] = time.perf_counter()
                return 1
            return fn

        patches = self._base_patches(done, linked) + [
            mock.patch.dict(os.environ, {"O4_BATCH_PIPELINE": "1", "O4_BATCH_CPU_WORKERS": "2"}),
            mock.patch.object(TILE.VMAP, "build_poly_file", record("osm", 0.02)),
            mock.patch.object(TILE.MESH, "build_mesh", record("mesh", 0.05)),
            mock.patch.object(TILE.MASK, "build_masks", record("mask", 0.03)),
            mock.patch.object(TILE, "build_tile", record("dsf", 0.02)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        UI.red_flag = False
        UI.is_working = 0

        result = TILE.build_tile_list(_Tile(), tiles, True, True, True, True, False)
        self.assertEqual(result, 1)
        for lat, lon in tiles:
            mstart = times[("mask_start", lat, lon)]
            for nlat, nlon in tiles:
                self.assertLessEqual(
                    times[("mesh_end", nlat, nlon)], mstart,
                    f"mask for {(lat, lon)} started before neighbor mesh {(nlat, nlon)} ended",
                )

    def test_cached_grass_overlaps_next_tile_gpu_overlays(self):
        tiles = [(10, 20), (10, 21)]
        done = set()
        linked = []
        lock = threading.Lock()
        times = {}

        def overlays(lat, lon, build_dir, do_bld=True, do_veg=True):
            with lock:
                times[("ovl_start", lat, lon)] = time.perf_counter()
            time.sleep(0.20)
            with lock:
                times[("ovl_end", lat, lon)] = time.perf_counter()
            return {"bld": None, "veg": None}

        def grass(lat, lon, build_dir):
            with lock:
                times[("grass_start", lat, lon)] = time.perf_counter()
            time.sleep(0.20)
            with lock:
                times[("grass_end", lat, lon)] = time.perf_counter()
            return True

        patches = self._base_patches(done, linked) + [
            mock.patch.object(TILE.PIPELINE, "process_overlays_tile", overlays),
            mock.patch.object(TILE.PIPELINE, "process_grass_tile", grass),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        UI.red_flag = False
        UI.is_working = 0

        result = TILE.build_tile_list(
            _Tile(), tiles, False, False, False, False, False,
            do_bld_overlay=True, do_veg_overlay=True, do_grass_overlay=True,
        )
        self.assertEqual(result, 1)
        # Tile 0's cached grass (CPU post lane) overlaps Tile 1's GPU overlays.
        self.assertLess(times[("grass_start", 10, 20)], times[("ovl_end", 10, 21)])
        self.assertLess(times[("ovl_start", 10, 21)], times[("grass_end", 10, 20)])
        self.assertIn((10, 20, "grass_overlay"), done)
        self.assertIn((10, 21, "grass_overlay"), done)

    def test_vect_scalx_is_thread_local_in_batch(self):
        import O4_Vector_Utils as VECT
        results = {}
        barrier = threading.Barrier(2)

        def worker(key, val):
            VECT.set_scalx(val)
            barrier.wait(timeout=2)
            results[key] = VECT.get_scalx()

        UI.is_working = False
        with UI.batch_session() as acquired:
            self.assertTrue(acquired)
            t1 = threading.Thread(target=worker, args=("eq", 1.0))
            t2 = threading.Thread(target=worker, args=("hi", 0.5))
            t1.start(); t2.start()
            t1.join(); t2.join()
        self.assertEqual(results, {"eq": 1.0, "hi": 0.5})


if __name__ == "__main__":
    unittest.main()
