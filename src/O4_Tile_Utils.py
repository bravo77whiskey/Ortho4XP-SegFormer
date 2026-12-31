import contextlib
import copy
import heapq
import os
import time
import shutil
import queue
import threading
from collections import defaultdict
import O4_UI_Utils as UI
import O4_Airport_Zones as AZONE
import O4_Cfg_Vars as CFGVARS
import O4_File_Names as FNAMES
import O4_Imagery_Utils as IMG
import O4_Color_Build as CCB
import O4_Vector_Map as VMAP
import O4_Mesh_Utils as MESH
import O4_Mask_Utils as MASK
import O4_DSF_Utils as DSF
import O4_Overlay_Utils as OVL
import O4_Overlay_Pipeline as PIPELINE
import O4_Scenery_Links as SLINK
import O4_Build_State as BSTATE
import O4_Terrain_Materials as TMAT
import O4_Progress as PROG
from O4_Parallel_Utils import parallel_launch, parallel_join

max_download_slots = 1
max_convert_slots = 4
batch_cpu_workers = 3
skip_downloads = False
skip_converts = False

_gate_lock = threading.Lock()
_download_sem = None
_download_sem_cap = None
_convert_sem = None
_convert_sem_cap = None


def _download_gate(cap):
    """Global semaphore capping concurrent orthophoto downloads across parallel tiles."""
    global _download_sem, _download_sem_cap
    cap = max(1, int(cap))
    with _gate_lock:
        if _download_sem is None or _download_sem_cap != cap:
            _download_sem = threading.BoundedSemaphore(cap)
            _download_sem_cap = cap
        return _download_sem


def _convert_gate(cap=None):
    """Global semaphore capping concurrent DDS conversions across parallel tiles."""
    global _convert_sem, _convert_sem_cap
    cap = max(1, int(cap if cap is not None else max_convert_slots))
    with _gate_lock:
        if _convert_sem is None or _convert_sem_cap != cap:
            _convert_sem = threading.BoundedSemaphore(cap)
            _convert_sem_cap = cap
        return _convert_sem


def _convert_texture_gated(*args, **kwargs):
    if UI.in_batch():
        with _convert_gate():
            if UI.red_flag:
                return 0
            return IMG.convert_texture(*args, **kwargs)
    return IMG.convert_texture(*args, **kwargs)

################################################################################
def _texture_name(attrs):
    """The DDS name of a texture, for the progress panel; never raises."""
    try:
        return FNAMES.dds_file_name_from_attributes(*attrs)
    except Exception:
        return " ".join(str(a) for a in attrs)


################################################################################
def download_textures(
    tile,
    download_queue,
    convert_queue,
    workers=None,
    producer_done_event=None,
):
    worker_count = max(1, workers or max_download_slots)
    UI.vprint(1, f"-> Opening download queue with {worker_count} worker(s).")

    progress_lock = threading.Lock()
    progress_state = {"done": 0, "failed": 0, "pending": 0}
    attempts = defaultdict(int)
    interrupted = False
    max_attempts = 3
    stop_worker = object()

    def _update_progress_locked():
        completed = progress_state["done"] + progress_state["failed"]
        denom = (
            completed
            + progress_state["pending"]
            + download_queue.qsize()
        )
        PROG.items(part="Download", done=completed, total=denom)

    def _download_task(*attrs):
        nonlocal interrupted

        UI.check_pause()
        if UI.red_flag:
            interrupted = True
            return 0

        attrs = tuple(attrs)
        with progress_lock:
            progress_state["pending"] += 1
            _update_progress_locked()

        try:
            # A texture colour-corrected from its existing DDS needs no download.
            if CCB.uses_existing_dds(tile, attrs):
                ok = 1
            elif UI.in_batch():
                with _download_gate(worker_count):
                    if UI.red_flag:
                        interrupted = True
                        return 0
                    ok = IMG.build_jpeg_ortho(tile, *attrs)
            else:
                ok = IMG.build_jpeg_ortho(tile, *attrs)
        except Exception as err:
            UI.vprint(2, f"Download failed: {err}")
            ok = 0

        should_retry = False
        with progress_lock:
            progress_state["pending"] -= 1
            if ok:
                progress_state["done"] += 1
                attempts.pop(attrs, None)
            else:
                attempt = attempts[attrs] + 1
                attempts[attrs] = attempt
                should_retry = attempt < max_attempts and not UI.red_flag
                if not should_retry:
                    attempts.pop(attrs, None)
                    progress_state["failed"] += 1
                    if not UI.red_flag:
                        PROG.issue(
                            _texture_name(attrs),
                            "download", f"failed after {max_attempts} attempts",
                        )
            _update_progress_locked()

        if ok:
            convert_queue.put((tile, *attrs))
        elif should_retry:
            download_queue.put(attrs)
            with progress_lock:
                _update_progress_locked()

        if UI.red_flag:
            interrupted = True

        return 1 if ok else 0

    def _download_worker():
        while True:
            attrs = download_queue.get()
            try:
                if attrs is stop_worker:
                    return
                _download_task(*attrs)
            finally:
                download_queue.task_done()

    if producer_done_event is None:
        producer_done_event = threading.Event()
        producer_done_event.set()

    workers_list = []
    for worker_idx in range(worker_count):
        worker = threading.Thread(
            target=PROG.bind(_download_worker),
            name=f"texture-download-{worker_idx + 1}",
        )
        worker.start()
        workers_list.append(worker)

    # The producer can continue adding textures while workers are active. Wait
    # for it to finish before joining the queue so no late work can arrive.
    producer_done_event.wait()

    # A retry is queued before its original task calls task_done(), keeping the
    # unfinished-task count non-zero across the handoff. This avoids the prior
    # empty()/pending polling race that could strand a retry behind sentinels.
    download_queue.join()

    for _ in range(worker_count):
        download_queue.put(stop_worker)

    download_queue.join()
    parallel_join(workers_list)

    UI.progress_bar(2, 100)
    if interrupted or UI.red_flag:
        UI.vprint(1, "Download process interrupted.")
        return 0
    if progress_state["done"]:
        UI.vprint(1, " *Download of textures completed.")
    if progress_state["failed"]:
        UI.vprint(
            1,
            f"WARNING: {progress_state['failed']} texture download(s) failed "
            f"after {max_attempts} attempts.",
        )
        return 0
    return 1

################################################################################
def _finalize_terrain_materials(tile):
    """Make the land .ter files and their XP12 material maps agree.

    Converted textures got their map during the conversion; this makes the
    maps of the textures Step 3 kept (existing tiles), drops the lines of any
    .ter whose map cannot be made, and deletes maps no .ter uses any more.
    After a Stop it only drops the lines of the .ter files without a map, as
    the DSF is activated all the same.
    """
    try:
        if not TMAT.enabled(tile):
            n = 0 if tile.grouped else TMAT.prune_tile(tile.build_dir)
            if n:
                UI.vprint(1, f"   Terrain material maps: removed {n} (terrain_materials is off).")
            return
        timer = time.time()
        stats = TMAT.finalize_tile(
            tile.build_dir,
            TMAT.relief_of(tile),
            IMG.dds_convert_cmd,
            workers=max_convert_slots,
            prune=not tile.grouped and not UI.red_flag,
            make=not UI.red_flag,
            should_stop=lambda: UI.red_flag,
            log=lambda msg: UI.vprint(1, msg),
        )
        UI.vprint(
            1,
            f" *Terrain material maps: {stats['made']} made, {stats['kept']} up to date"
            + (f", {stats['removed']} .ter left without one" if stats["removed"] else "")
            + (f", {stats['failed']} could not be remade" if stats["failed"] else "")
            + (f", {stats['pruned']} unused removed" if stats["pruned"] else "")
            + f" ({time.time() - timer:.0f}s).",
        )
    except Exception as e:
        UI.lvprint(1, f"WARNING: terrain material maps failed ({e}).")


def _xplane_dir():
    import O4_Config_Utils as CFG
    from O4_Scenery_Packs import resolve_custom_scenery_dir

    custom_scenery_dir = resolve_custom_scenery_dir(CFG.custom_scenery_dir)
    return os.path.dirname(custom_scenery_dir) if custom_scenery_dir else ""


def plan_airport_zones(tile, list_lat_lon, settings_for):
    """Airport zones of every tile in list_lat_lon, {} when none are asked for.

    settings_for(lat, lon) -> (icaos, {zl: metres}) for a tile of the list.
    """
    xplane_dir = _xplane_dir()

    def runway_lookup(icaos):
        if not xplane_dir:
            UI.lvprint(
                1,
                "WARNING: custom_scenery_dir is not set: airport zones need the "
                "runways in X-Plane's apt.dat, none drawn for",
                ", ".join(icaos) + ".",
            )
            return {}
        return AZONE.runways_by_icao(
            xplane_dir,
            icaos,
            cache_dir=os.path.join(FNAMES.Overlay_cache_dir, "_airports"),
            log=lambda msg: UI.vprint(1, "   " + msg),
        )

    try:
        return AZONE.plan_zones(
            list_lat_lon, settings_for, runway_lookup,
            log=lambda msg: UI.vprint(1, msg),
        )
    except Exception as e:
        UI.lvprint(1, f"WARNING: airport zones could not be drawn ({e}).")
        return {}


def airport_tile_values(airports, values):
    """Which of the airports' values (a reference year, a provider) each tile gets.

    An airport's value goes to every tile its zones reach. Where two airports
    with different values reach one tile, the airport the tile is home to
    wins, then the one listed first. Returns ({tile: value}, conflicts) with
    conflicts as (tile, (icao, value) used, (icao, value) not used).
    """
    owner = {}
    conflicts = []
    ordered = [(a, True) for a in airports] + [(a, False) for a in airports]
    for airport, homes_only in ordered:
        value = values.get(airport["icao"])
        if value is None:
            continue
        tiles = [airport["home"]] if homes_only else airport["tiles"]
        for tile in tiles:
            held = owner.setdefault(tile, (airport["icao"], value))
            if held[0] != airport["icao"] and held[1] != value:
                conflict = (tile, held, (airport["icao"], value))
                if conflict not in conflicts:
                    conflicts.append(conflict)
    return {tile: value for tile, (_icao, value) in owner.items()}, conflicts


def prepare_airport_batch(icaos, custom_build_dir, years=None, providers=None):
    """The tiles some airports' zones reach, with configs ready to build them.

    icaos: one or more ICAO codes, comma- or space-separated. Each airport's
    own tile gets its code added to airport_zone_icaos, so its zones are
    drawn; every other reached tile without a config gets one from the global
    settings. Configs other tiles already have are left as they are, except
    for the colour reference year and the imagery provider: years
    {icao: year} and providers {icao: provider code} set them on every tile
    an airport reaches (see airport_tile_values for tiles two airports
    share). The provider is the tile's default_website, which its airport
    zones are drawn with too.

    Every code is checked before anything is written: one that apt.dat does
    not know raises ValueError (with a message for the user) and no config
    changes. Returns {"airports": [{"icao", "home", "tiles"}], "tiles",
    "center", "created", "written", "listed", "year_conflicts",
    "provider_conflicts"}: "tiles" is
    every reached tile once, in airport order; "center" the tile in the middle
    of them; "written" every tile whose config was created or changed;
    "listed" the (icao, home tile) pairs newly added to a tile's airports.
    """
    import O4_Config_Utils as CFG

    codes = AZONE.parse_icaos(icaos)
    if not codes:
        raise ValueError("Type the ICAO code of an airport first.")
    xplane_dir = _xplane_dir()
    if not xplane_dir:
        raise ValueError(
            "custom_scenery_dir is not set: the runways are read from "
            "X-Plane's apt.dat."
        )
    runways = AZONE.runways_by_icao(
        xplane_dir,
        codes,
        cache_dir=os.path.join(FNAMES.Overlay_cache_dir, "_airports"),
        log=lambda msg: UI.vprint(1, "   " + msg),
    )
    unknown = [code for code in codes if not runways.get(code)]
    if unknown:
        raise ValueError(
            "No airport with ICAO code " + ", ".join(unknown)
            + " and a land runway was found in Global Airports or Custom"
            + " Scenery. Nothing was changed."
        )

    loaded = {}

    def load(lat, lon):
        if (lat, lon) not in loaded:
            tile = CFG.Tile(lat, lon, custom_build_dir)
            tile.read_from_config()
            cfg = os.path.join(
                tile.build_dir,
                "Ortho4XP_" + FNAMES.short_latlon(lat, lon) + ".cfg",
            )
            loaded[(lat, lon)] = (tile, os.path.isfile(cfg))
        return loaded[(lat, lon)]

    airports = []
    tiles = []
    for code in codes:
        home = AZONE.home_tile(runways[code])
        home_tile, _exists = load(*home)
        reached = AZONE.tiles_reached(runways[code], AZONE.distances_from(home_tile))
        for lat, lon in reached:
            load(lat, lon)
        airports.append({"icao": code, "home": home, "tiles": reached})
        tiles += [tile for tile in reached if tile not in tiles]
    tile_providers, provider_conflicts = airport_tile_values(
        airports, {icao: p for icao, p in (providers or {}).items() if p}
    )
    if any(not exists and not tile.default_website and key not in tile_providers
           for key, (tile, exists) in loaded.items()):
        raise ValueError(
            "Choose an imagery provider first: the new tile configs need one."
        )

    listed = []
    for airport in airports:
        tile, _exists = loaded[airport["home"]]
        listed_here = AZONE.parse_icaos(tile.airport_zone_icaos)
        if airport["icao"] not in listed_here:
            tile.airport_zone_icaos = ",".join(listed_here + [airport["icao"]])
            listed.append((airport["icao"], airport["home"]))
    changed = {home for _icao, home in listed}
    tile_years, year_conflicts = airport_tile_values(airports, years or {})
    for key, year in tile_years.items():
        tile, _exists = loaded[key]
        if int(tile.color_reference_year) != int(year):
            tile.color_reference_year = int(year)
            changed.add(key)
    for key, provider in tile_providers.items():
        tile, _exists = loaded[key]
        if tile.default_website != provider:
            tile.default_website = provider
            changed.add(key)
    created = []
    written = []
    for (lat, lon) in tiles:
        tile, exists = loaded[(lat, lon)]
        if exists and (lat, lon) not in changed:
            continue
        tile.make_dirs()
        if not tile.write_to_config():
            raise ValueError(
                "Could not write the config of tile "
                + FNAMES.short_latlon(lat, lon) + "."
            )
        written.append((lat, lon))
        if not exists:
            created.append((lat, lon))
    lats = [lat for lat, _lon in tiles]
    lons = [lon for _lat, lon in tiles]
    return {
        "airports": airports,
        "tiles": tiles,
        "center": ((min(lats) + max(lats)) // 2, (min(lons) + max(lons)) // 2),
        "created": created,
        "written": written,
        "listed": listed,
        "year_conflicts": year_conflicts,
        "provider_conflicts": provider_conflicts,
    }


def _batch_airport_zone_plan(tile, list_lat_lon, override_cfg):
    """Airport zones for a whole batch, each tile's settings read as it will be built."""
    def settings_for(lat, lon):
        other = copy.copy(tile)
        (other.lat, other.lon) = (lat, lon)
        other.build_dir = FNAMES.build_dir(lat, lon, tile.custom_build_dir)
        other.read_from_config(use_global=override_cfg)
        return AZONE.parse_icaos(other.airport_zone_icaos), AZONE.distances_from(other)

    return plan_airport_zones(tile, list_lat_lon, settings_for)


def _airport_zones(tile):
    """This tile's airport zones as zone_list entries.

    Step 3 adds them to zone_list and saves it in the tile config, which the
    overlays replay to know which textures the DSF uses.

    A batch plans them for all its tiles up front (tile.airport_zone_plan), so
    zones reach across tile edges; a tile built on its own only gets those of
    its own airports.
    """
    plan = getattr(tile, "airport_zone_plan", None)
    if plan is None:
        plan = plan_airport_zones(
            tile,
            [(tile.lat, tile.lon)],
            lambda lat, lon: (
                AZONE.parse_icaos(tile.airport_zone_icaos),
                AZONE.distances_from(tile),
            ),
        )
    zones = []
    by_icao = defaultdict(list)
    for coords, zl, icao in plan.get((tile.lat, tile.lon), []):
        if zl > tile.mesh_zl:
            UI.vprint(
                1,
                f"   Airport zones: {icao} ZL{zl} lowered to mesh_zl={tile.mesh_zl}.",
            )
            zl = tile.mesh_zl
        zones.append([coords, zl, tile.default_website])
        by_icao[icao].append(zl)
    for icao, zls in by_icao.items():
        UI.vprint(
            1,
            f"-> Airport zones from {icao}: "
            + ", ".join(f"ZL{zl}" for zl in zls) + ".",
        )
    return zones


def build_tile(tile):
    if not UI.enter_step():
        return 0
    UI.logprint(
        "Step 3 for tile lat=", tile.lat, ", lon=", tile.lon, ": starting."
    )
    UI.vprint(
        0,
        "\nStep 3 : Building DSF/Imagery for tile "
        + FNAMES.short_latlon(tile.lat, tile.lon)
        + " : \n--------\n",
    )

    if not os.path.isfile(FNAMES.mesh_file(tile.build_dir, tile.lat, tile.lon)):
        UI.lvprint(
            0, "ERROR: A mesh file must first be constructed for the tile!"
        )
        UI.exit_message_and_bottom_line("")
        return 0

    timer = time.time()

    # Built in the order the config is saved in, finest zone first.
    tile.zone_list = AZONE.finest_first(AZONE.merge_zone_lists(tile.zone_list, _airport_zones(tile)))
    tile.write_to_config()

    if not IMG.initialize_local_combined_providers_dict(tile):
        UI.exit_message_and_bottom_line("")
        return 0

    try:
        if not os.path.exists(
            os.path.join(
                tile.build_dir,
                "Earth nav data",
                FNAMES.round_latlon(tile.lat, tile.lon),
            )
        ):
            os.makedirs(
                os.path.join(
                    tile.build_dir,
                    "Earth nav data",
                    FNAMES.round_latlon(tile.lat, tile.lon),
                )
            )
        if not os.path.isdir(os.path.join(tile.build_dir, "textures")):
            os.makedirs(os.path.join(tile.build_dir, "textures"))
        if UI.cleaning_level > 1 and not tile.grouped:
            for f in os.listdir(os.path.join(tile.build_dir, "textures")):
                if f[-4:] != ".png":
                    continue
                try:
                    os.remove(os.path.join(tile.build_dir, "textures", f))
                except:
                    pass
        if not tile.grouped:
            try:
                shutil.rmtree(os.path.join(tile.build_dir, "terrain"))
            except:
                pass
        if not os.path.isdir(os.path.join(tile.build_dir, "terrain")):
            os.makedirs(os.path.join(tile.build_dir, "terrain"))
    except Exception as e:
        UI.lvprint(0, "ERROR: Cannot create tile subdirectories.")
        UI.vprint(3, e)
        UI.exit_message_and_bottom_line("")
        return 0

    download_queue = queue.Queue()
    convert_queue = queue.Queue()

    download_launched = False
    convert_launched = False
    download_workers = max_download_slots

    build_dsf_thread = threading.Thread(
        target=PROG.bind(DSF.build_dsf), args=[tile, download_queue]
    )
    producer_done_event = threading.Event()

    download_thread = threading.Thread(
        target=PROG.bind(download_textures),
        args=[
            tile,
            download_queue,
            convert_queue,
            download_workers,
            producer_done_event,
        ],
    )
    # Colour correction fits the whole tile before anything is converted, so
    # the converters wait for the downloads instead of overlapping with them.
    # In a pipelined batch (defer_color_to_gpu), Step 3 downloads orthophotos
    # and Sentinel-2 references without touching the GPU, leaving conversion of
    # eligible textures to the GPU lane's colour step so nothing converts twice.
    color_correction = not skip_downloads and not skip_converts and CCB.enabled(tile)
    defer_color = color_correction and bool(getattr(tile, "defer_color_to_gpu", False))
    deferred_textures = False
    build_dsf_thread.start()
    if not skip_downloads:
        download_thread.start()
        download_launched = True
        if not skip_converts and not color_correction:
            UI.vprint(
                1,
                "-> Opening convert queue and",
                max_convert_slots,
                "conversion workers.",
            )
            dico_conv_progress = {"done": 0, "bar": 3}
            convert_workers = parallel_launch(
                _convert_texture_gated,
                convert_queue,
                max_convert_slots,
                progress=dico_conv_progress,
            )
            convert_launched = True
    build_dsf_thread.join()
    producer_done_event.set()
    if download_launched:
        download_thread.join()
        if color_correction and not UI.red_flag:
            pending = []
            while True:
                try:
                    pending.append(convert_queue.get_nowait())
                except queue.Empty:
                    break
            # Textures corrected from their existing DDS have no orthophoto for
            # the normal converter: if the correction failed they keep their DDS.
            keep_dds = {tuple(item[1:]) for item in pending
                        if CCB.uses_existing_dds(tile, tuple(item[1:]))}
            if defer_color:
                eligible = [item for item in pending if CCB.is_eligible(tuple(item[1:]), tile)]
                deferred_textures = bool(eligible)
                if eligible and not UI.red_flag:
                    UI.vprint(
                        1,
                        f"-> Deferring {len(eligible)} texture(s) to the GPU colour step "
                        "(prefetching Sentinel-2 reference).",
                    )
                    CCB.prefetch_references(tile, [tuple(item[1:]) for item in eligible])
                pending = [item for item in pending
                           if not CCB.is_eligible(tuple(item[1:]), tile)
                           and tuple(item[1:]) not in keep_dds]
            else:
                # This is the work of the batch's Colour (and Clouds) steps: their
                # rows run from here, and those steps finish whatever is left.
                with PROG.ahead(tile.lat, tile.lon,
                                tuple(step for step, on in
                                      (("color", getattr(tile, "color_correction", False)),
                                       ("clouds", getattr(tile, "color_fill_clouds", False))) if on)):
                    done = CCB.run(tile, [tuple(item[1:]) for item in pending], max_convert_slots)
                pending = [item for item in pending
                           if tuple(item[1:]) not in done and tuple(item[1:]) not in keep_dds]
            if pending and not UI.red_flag:
                UI.vprint(1, "-> Converting", len(pending), "remaining texture(s) with",
                          max_convert_slots, "conversion workers.")
                dico_conv_progress = {"done": 0, "bar": 3}
                convert_workers = parallel_launch(
                    _convert_texture_gated,
                    convert_queue,
                    max_convert_slots,
                    progress=dico_conv_progress,
                )
                convert_launched = True
                for item in pending:
                    convert_queue.put(item)
        if convert_launched:
            for _ in range(max_convert_slots):
                convert_queue.put("quit")
            parallel_join(convert_workers)
            if UI.red_flag:
                UI.vprint(1, "DDS conversion process interrupted.")
            elif dico_conv_progress["done"] >= 1:
                UI.vprint(1, " *DDS conversion of textures completed.")
    if not deferred_textures:
        _finalize_terrain_materials(tile)
    UI.vprint(1, " *Activating DSF file.")
    dsf_file_name = os.path.join(
        tile.build_dir,
        "Earth nav data",
        FNAMES.long_latlon(tile.lat, tile.lon) + ".dsf",
    )
    try:
        os.replace(dsf_file_name + ".tmp", dsf_file_name)
    except:
        UI.vprint(0, "ERROR : could not rename DSF file, tile is not active.")
    if UI.red_flag:
        UI.exit_message_and_bottom_line()
        return 0
    if UI.cleaning_level > 1:
        try:
            os.remove(FNAMES.alt_file(tile))
        except:
            pass
        try:
            os.remove(FNAMES.input_node_file(tile))
        except:
            pass
        try:
            os.remove(FNAMES.input_poly_file(tile))
        except:
            pass
    if UI.cleaning_level > 2:
        try:
            os.remove(FNAMES.mesh_file(tile.build_dir, tile.lat, tile.lon))
        except:
            pass
        try:
            os.remove(FNAMES.apt_file(tile))
        except:
            pass
    if UI.cleaning_level > 1 and not tile.grouped:
        remove_unwanted_textures(tile)
    SLINK.auto_link_tile(tile)
    UI.timings_and_bottom_line(timer)
    UI.logprint(
        "Step 3 for tile lat=", tile.lat, ", lon=", tile.lon, ": normal exit."
    )
    return 1

################################################################################
def build_color(tile, correct, fill):
    """Batch steps Colour correction (correct) and Cloud removal (fill), alone or together.

    Works on the textures of a tile Step 3 has built: does every one not yet
    done to these settings, from its orthophoto, or from its DDS when the
    orthophoto was cleared and the DDS still has the provider's colours.
    Cloud removal alone keeps each texture's colours and replaces only the
    cloud, with the fill matched to the texture.  Returns 1 when every
    texture is done.
    """
    name = FNAMES.short_latlon(tile.lat, tile.lon)
    what = ("Colour correction and cloud removal" if correct and fill
            else "Colour correction" if correct else "Cloud removal")
    UI.vprint(0, f"\n{what} for tile {name} :\n--------\n")
    why_not = CCB.unavailable_reason()
    if why_not:
        UI.lvprint(0, f"ERROR: Colour correction is not available: {why_not}.")
        return 0
    if CCB.tile_textures(tile) is None:
        UI.lvprint(0, "ERROR: Build imagery/DSF must first be run for the tile!")
        return 0
    try:
        todo = CCB.plan_tile(tile, correct, fill)
        if not todo:
            UI.vprint(1, " *Every texture is already done.")
            return 1
        reasons = defaultdict(int)
        for _, reason, _ in todo:
            reasons[reason] += 1
        UI.vprint(1, f"-> {len(todo)} texture(s) to do: "
                     + ", ".join(f"{n} {r}" for r, n in sorted(reasons.items())) + ".")
        fetch = [attrs for attrs, _, download in todo if download]
        fetched = set()
        if fetch:
            # Combined providers are set up by Step 3, which may not have run in this session.
            if any(CCB.is_combined(tile, attrs[3]) and attrs[3] not in IMG.local_combined_providers(tile)
                   for attrs in fetch):
                IMG.initialize_local_combined_providers_dict(tile)
            # Already-corrected textures are redone from their orthophoto.
            download_queue = queue.Queue()
            fetched_queue = queue.Queue()
            for attrs in fetch:
                download_queue.put(attrs)
            download_textures(tile, download_queue, fetched_queue, max_download_slots)
            if UI.red_flag:
                return 0
            while not fetched_queue.empty():
                fetched.add(tuple(fetched_queue.get_nowait()[1:]))
        attrs_list = [attrs for attrs, _, _ in todo if attrs in fetched or CCB.has_source(tile, attrs)]
        missing_before = {
            attrs for attrs, _, _ in todo
            if not os.path.isfile(CCB._dds_path(tile, *attrs))
        }
        done = (CCB.run(tile, attrs_list, max_convert_slots, correct=correct, fill=fill, dds_current=not missing_before)
                if attrs_list else set())
        if UI.red_flag:
            return 0
        left = [attrs for attrs, _, _ in todo if attrs not in done]
        # Any texture whose Step 3 conversion was deferred to here and that the
        # colour worker could not convert still gets converted normally so the
        # tile is never left missing a DDS.
        fallback = [
            attrs for attrs in left
            if attrs in missing_before and not CCB.uses_existing_dds(tile, attrs)
            and attrs in attrs_list
        ]
        if fallback and not UI.red_flag:
            UI.vprint(
                1,
                f"-> Converting {len(fallback)} texture(s) without colour correction "
                f"using {max_convert_slots} conversion workers.",
            )
            conv_q = queue.Queue()
            dico_conv_progress = {"done": 0, "bar": 3}
            workers = parallel_launch(
                _convert_texture_gated, conv_q, max_convert_slots, progress=dico_conv_progress,
            )
            for attrs in fallback:
                conv_q.put((tile, *attrs))
            for _ in range(max_convert_slots):
                conv_q.put("quit")
            parallel_join(workers)
        if missing_before and not UI.red_flag:
            _finalize_terrain_materials(tile)
        if left:
            UI.lvprint(1, f"WARNING: {len(left)} texture(s) could not be done and keep "
                          "their current imagery; retry them from the progress panel.")
            for attrs in left:
                PROG.issue(_texture_name(attrs), what.lower(),
                           "could not be done; keeps its current imagery")
        # Done with issues while anything was corrected; failed when nothing was.
        return 1 if len(left) < len(todo) else 0
    finally:
        CCB.forget(tile)

################################################################################
def build_all(tile):
    lat, lon = tile.lat, tile.lon
    PROG.begin_run([(lat, lon)], ["osm", "mesh", "mask", "dsf"], title="All in one")
    try:
        _step(lat, lon, "osm", VMAP.build_poly_file, tile)
        if UI.stop_requested():
            UI.exit_message_and_bottom_line("")
            return 0
        _step(lat, lon, "mesh", MESH.build_mesh, tile)
        if UI.stop_requested():
            UI.exit_message_and_bottom_line("")
            return 0
        _step(lat, lon, "mask", MASK.build_masks, tile)
        if UI.stop_requested():
            UI.exit_message_and_bottom_line("")
            return 0
        _step(lat, lon, "dsf", _build_tile_retrying_white, tile)
        if UI.red_flag:
            UI.exit_message_and_bottom_line("")
            return 0
        UI.is_working = 0
        _print_summary()
        return 1
    finally:
        PROG.end_run()

################################################################################
def _clear_todo_marker(lat, lon):
    """Drop the red 'to do' square once a tile needs no further work (Tk-safe)."""
    def _drop():
        try:
            ew = UI.gui.earth_window
            if (lat, lon) in ew.dico_tiles_todo:
                ew.canvas.delete(ew.dico_tiles_todo[(lat, lon)])
                ew.dico_tiles_todo.pop((lat, lon), None)
        except Exception:
            pass

    try:
        gui = UI.gui
        if gui is not None and hasattr(gui, "after"):
            gui.after(0, _drop)
        else:
            _drop()
    except Exception:
        pass

################################################################################
def _batch_pipelining():
    """Run tiles across parallel CPU/network and GPU lanes (O4_BATCH_PIPELINE=0: serial)."""
    return os.environ.get("O4_BATCH_PIPELINE", "").strip().lower() not in ("0", "false", "no", "off")


def _effective_prep_workers(num_tiles):
    """How many parallel non-GPU prep workers to launch for a batch."""
    raw = os.environ.get("O4_BATCH_CPU_WORKERS", "").strip()
    try:
        wanted = int(raw) if raw else int(batch_cpu_workers)
    except ValueError:
        wanted = int(batch_cpu_workers)
    return max(1, min(wanted, max(1, int(num_tiles))))


def _build_tile_overlays(tile, do_bld, do_veg, link, do_grass=False):
    """Building, vegetation and/or grass overlays of one tile, then link and clear it."""
    with PROG.scope(PROG.tile_name(tile.lat, tile.lon), None):
        _build_tile_overlays_tagged(tile, do_bld, do_veg, link, do_grass)


def _build_tile_grass(tile, lane=None):
    """The grass step of one tile; True when it finished."""
    lat, lon = tile.lat, tile.lon
    name = FNAMES.short_latlon(lat, lon)
    UI.lvprint(0, f"\nGrass overlay for {name} :\n--------\n")
    try:
        with PIPELINE.scoped_settings():
            PIPELINE.apply_tile_settings(tile, CFGVARS.list_grass_pipeline_vars)
            with PROG.step(lat, lon, "grass_overlay", lane=lane):
                PIPELINE.process_grass_tile(lat, lon, tile.build_dir)
    except Exception as exc:
        UI.lvprint(0, f"[Overlay] Grass overlay failed for {name}: {exc}")
        return False
    return not UI.red_flag


def _run_tile_bld_veg(tile, do_bld, do_veg):
    """Run building and/or vegetation overlays with thread-isolated settings."""
    lat, lon = tile.lat, tile.lon
    name = FNAMES.short_latlon(lat, lon)
    errors = {}
    with PIPELINE.scoped_settings():
        try:
            if do_bld:
                UI.lvprint(0, f"\nBuilding overlay for {name} :\n--------\n")
                PIPELINE.apply_tile_settings(tile, CFGVARS.list_bld_pipeline_vars)
            if do_veg:
                UI.lvprint(0, f"\nVegetation overlay for {name} :\n--------\n")
                PIPELINE.apply_tile_settings(tile, CFGVARS.list_veg_pipeline_vars)
            errors = PIPELINE.process_overlays_tile(
                lat, lon, tile.build_dir, do_bld=do_bld, do_veg=do_veg,
            )
        except Exception as exc:
            UI.lvprint(0, f"[Overlay] Overlays failed for {name}: {exc}")
            return None
    if UI.red_flag:
        return errors
    if "bld" in errors:
        done = errors["bld"] is None
        if not done:
            UI.lvprint(0, f"[Overlay] Building overlay failed for {name}: {errors['bld']}")
        if done:
            BSTATE.mark_done(lat, lon, "bld_overlay")
    if "veg" in errors:
        done = errors["veg"] is None
        if not done:
            UI.lvprint(0, f"[Overlay] Vegetation overlay failed for {name}: {errors['veg']}")
        if done:
            BSTATE.mark_done(lat, lon, "veg_overlay")
    return errors


def _build_tile_overlays_tagged(tile, do_bld, do_veg, link, do_grass=False):
    lat, lon = tile.lat, tile.lon
    defer_ctx = (
        PIPELINE.defer_tile_cache_cleanup(lat, lon, do_bld=do_bld, do_veg=do_veg)
        if (do_grass and (do_bld or do_veg))
        else contextlib.nullcontext()
    )
    with defer_ctx:
        if do_bld or do_veg:
            errors = _run_tile_bld_veg(tile, do_bld, do_veg)
            if errors is None or UI.red_flag:
                return
        # Grass after the overlays: it reuses the vegetation overlay's cached
        # class maps (and shared DSF/OSM sidecars) before cleanup runs.
        if do_grass:
            done = _build_tile_grass(tile)
            if done:
                BSTATE.mark_done(lat, lon, "grass_overlay")
            if UI.red_flag:
                return
    if link:
        # build_tile() links the tile itself; catch the runs which only
        # refreshed overlays over an already built tile.
        SLINK.auto_link_tile(tile)
    _clear_todo_marker(lat, lon)


class _TileJob:
    """Per-tile state owned by the parallel batch scheduler."""

    def __init__(self, idx, lat, lon, base_tile, override_cfg, steps):
        self.idx = idx
        self.lat = int(lat)
        self.lon = int(lon)
        self.base_tile = base_tile
        self.override_cfg = bool(override_cfg)
        self.tile = None
        self._load_lock = threading.Lock()
        self.want = {
            step: bool(wanted and not BSTATE.is_done(lat, lon, step))
            for step, wanted in steps.items()
        }
        self.prep_steps = [
            step for step in ("osm", "mesh", "mask", "dsf") if self.want[step]
        ]
        self.prep_pos = 0
        self.prep_active = False
        self.prep_done = not self.prep_steps
        self.dsf_ran = self.want["dsf"]

        self.ovl_pending = self.want["ovl"]
        self.ovl_active = False
        self.ovl_done = not self.want["ovl"]

        self.gpu_steps = [
            step for step in ("color", "clouds", "bld_overlay", "veg_overlay", "grass_overlay")
            if self.want[step]
        ]
        self.has_gpu_work = bool(self.gpu_steps)
        self.gpu_enqueued = False
        self.gpu_done = not self.has_gpu_work

        self.post_done = True
        self.finalized = False

    def ensure_tile_loaded(self, defer_color_to_gpu=True):
        """Build an isolated Tile copy for this job and load its config once."""
        with self._load_lock:
            if self.tile is not None:
                return self.tile
            t = copy.copy(self.base_tile)
            t.lat, t.lon = self.lat, self.lon
            t.build_dir = FNAMES.build_dir(self.lat, self.lon, t.custom_build_dir)
            t.dem = None
            t.local_combined_providers_dict = None
            if self.override_cfg:
                t.read_from_config(use_global=True)
            else:
                t.read_from_config()
            if self.want["osm"] or self.want["mesh"] or self.want["dsf"]:
                t.make_dirs()
            t.color_correction = self.want["color"]
            t.color_fill_clouds = self.want["clouds"]
            t.defer_color_to_gpu = bool(
                defer_color_to_gpu and (self.want["color"] or self.want["clouds"])
            )
            self.tile = t
            return t


class _BatchScheduler:
    """Multi-lane parallel batch scheduler: CPU/network prep pool + GPU lane + CPU post lane.

    - Prep Pool (N workers): runs OSM, Mesh, Mask (waiting for any in-batch 3x3
      neighbor meshes without ever deadlocking), DSF/downloads, and independent
      Extract Overlays concurrently across tiles. Global semaphores keep
      Overpass, downloads, conversions, and mask threads within configured caps.
    - GPU Lane (1 worker): serializes GPU-heavy work (Colour/Clouds, Building +
      Vegetation overlays, Height Relief, and uncached Grass) one tile at a time.
    - Post-Overlay CPU Lane (1 worker): runs cached Grass overlay (pure CPU
      after Vegetation succeeded) + deferred cache cleanup while the GPU lane
      already moves on to the next tile.
    """

    def __init__(self, base_tile, list_lat_lon, override_cfg, steps):
        self.base_tile = base_tile
        self.list_lat_lon = list(list_lat_lon)
        self.override_cfg = bool(override_cfg)
        self.steps = dict(steps)

        self.jobs = []
        self.jobs_by_coord = {}
        self.mesh_done = {}

        self.cond = threading.Condition()
        self.gpu_heap = []          # (job.idx, job)
        self.post_queue = queue.Queue()
        self.prep_workers_alive = 0
        self.gpu_finished = False
        self.aborted = False

        for idx, (lat, lon) in enumerate(self.list_lat_lon):
            coord = (int(lat), int(lon))
            if any(self.steps.values()) and all(
                BSTATE.is_done(lat, lon, step)
                for step, wanted in self.steps.items()
                if wanted
            ):
                UI.vprint(
                    1,
                    "Skipping tile",
                    FNAMES.short_latlon(lat, lon),
                    "- nothing left to build for it in this batch.",
                )
                PROG.tile_skipped(lat, lon)
                _clear_todo_marker(lat, lon)
                self.mesh_done[coord] = True
                continue
            for step, wanted in self.steps.items():
                if wanted and BSTATE.is_done(lat, lon, step):
                    PROG.step_skipped(lat, lon, step)
            job = _TileJob(idx, lat, lon, base_tile, override_cfg, self.steps)
            self.jobs.append(job)
            self.jobs_by_coord[coord] = job
            self.mesh_done[coord] = not job.want["mesh"]

            UI.vprint(
                1,
                "Dealing with tile ",
                idx + 1,
                "/",
                len(self.list_lat_lon),
                ":",
                FNAMES.short_latlon(lat, lon),
            )
            UI.lvprint(1, "[Batch] Steps for this tile: " + ", ".join(
                PROG.STEP_NAMES[step] for step, wanted in self.steps.items()
                if wanted and not BSTATE.is_done(lat, lon, step)
            ) + ".")

            if job.prep_done:
                if job.has_gpu_work:
                    self._enqueue_gpu_locked(job)
                elif job.ovl_done:
                    self._maybe_finalize(job)

    def _enqueue_gpu_locked(self, job):
        if job.gpu_enqueued or not job.has_gpu_work:
            return
        job.gpu_enqueued = True
        PROG.set_waiting(job.lat, job.lon, job.gpu_steps[0], "GPU")
        heapq.heappush(self.gpu_heap, (job.idx, job))

    def _unmet_neighbor_meshes_locked(self, job):
        unmet = []
        for dlat in (-1, 0, 1):
            for dlon in (-1, 0, 1):
                if dlat == 0 and dlon == 0:
                    continue
                nc = (job.lat + dlat, job.lon + dlon)
                if nc in self.mesh_done and not self.mesh_done[nc]:
                    unmet.append(nc)
        return unmet

    def _pick_prep_task_locked(self):
        """Return (job, kind, step_key) or None when nothing is ready right now."""
        # 1. Identify any urgent neighbor osm/mesh needed to unblock the earliest
        #    tile waiting on neighbor meshes for Step 2.5 (mask).
        urgent_coords = set()
        for job in self.jobs:
            if not job.prep_done and not job.prep_active:
                nxt = job.prep_steps[job.prep_pos]
                if nxt == "mask":
                    unmet = self._unmet_neighbor_meshes_locked(job)
                    if unmet:
                        PROG.set_waiting(job.lat, job.lon, "mask", "neighbor mesh")
                        if not urgent_coords:
                            urgent_coords.update(unmet)
                    else:
                        PROG.clear_waiting(job.lat, job.lon, "mask")

        if urgent_coords:
            for job in self.jobs:
                if (job.lat, job.lon) in urgent_coords and not job.prep_done and not job.prep_active:
                    nxt = job.prep_steps[job.prep_pos]
                    if nxt in ("osm", "mesh"):
                        job.prep_active = True
                        return job, "prep", nxt

        # 2. Earliest tile with a ready sequential prep step (osm/mesh/mask/dsf).
        for job in self.jobs:
            if not job.prep_done and not job.prep_active:
                nxt = job.prep_steps[job.prep_pos]
                if nxt == "mask" and self._unmet_neighbor_meshes_locked(job):
                    continue
                job.prep_active = True
                return job, "prep", nxt

        # 3. Earliest tile with an independent Extract Overlays (ovl) step.
        for job in self.jobs:
            if job.ovl_pending and not job.ovl_active:
                job.ovl_active = True
                job.ovl_pending = False
                return job, "ovl", "ovl"

        return None

    def _any_prep_remaining_locked(self):
        return any(
            (not j.prep_done) or j.ovl_pending or j.ovl_active
            for j in self.jobs
        )

    def _maybe_finalize(self, job):
        with self.cond:
            if job.finalized or not (job.prep_done and job.ovl_done and job.gpu_done and job.post_done):
                return
            job.finalized = True
        if UI.red_flag:
            return
        if not job.dsf_ran:
            t = job.ensure_tile_loaded()
            SLINK.auto_link_tile(t)
        _clear_todo_marker(job.lat, job.lon)

    def _run_prep_step(self, job, kind, step_key):
        UI.check_pause()
        if UI.red_flag:
            return
        lat, lon = job.lat, job.lon
        if kind == "ovl":
            done = _step(lat, lon, "ovl", OVL.build_overlay, lat, lon)
            if UI.red_flag:
                return
            if done:
                BSTATE.mark_done(lat, lon, "ovl")
            return

        tile = job.ensure_tile_loaded(defer_color_to_gpu=True)
        if step_key == "osm":
            done = _step(lat, lon, "osm", VMAP.build_poly_file, tile)
        elif step_key == "mesh":
            done = _step(lat, lon, "mesh", MESH.build_mesh, tile)
        elif step_key == "mask":
            done = _step(lat, lon, "mask", MASK.build_masks, tile)
        elif step_key == "dsf":
            done = _step(lat, lon, "dsf", _build_tile_retrying_white, tile)
        else:
            done = 0
        if UI.red_flag:
            return
        if done:
            BSTATE.mark_done(lat, lon, step_key)

    def _prep_worker(self):
        try:
            while True:
                UI.check_pause()
                with self.cond:
                    while True:
                        if UI.red_flag:
                            self.aborted = True
                            self.cond.notify_all()
                            return
                        task = self._pick_prep_task_locked()
                        if task is not None:
                            break
                        if not self._any_prep_remaining_locked():
                            return
                        self.cond.wait(timeout=0.2)

                job, kind, step_key = task
                try:
                    self._run_prep_step(job, kind, step_key)
                except Exception as exc:
                    UI.lvprint(
                        0,
                        f"[Batch] Step {step_key} failed for "
                        f"{FNAMES.short_latlon(job.lat, job.lon)}: {exc}",
                    )
                finally:
                    with self.cond:
                        if kind == "ovl":
                            job.ovl_active = False
                            job.ovl_done = True
                        else:
                            job.prep_active = False
                            if step_key == "mesh":
                                self.mesh_done[(job.lat, job.lon)] = True
                            job.prep_pos += 1
                            if job.prep_pos >= len(job.prep_steps):
                                job.prep_done = True
                                if not UI.red_flag and job.has_gpu_work:
                                    self._enqueue_gpu_locked(job)
                        self.cond.notify_all()
                    self._maybe_finalize(job)
        finally:
            with self.cond:
                self.prep_workers_alive -= 1
                self.cond.notify_all()

    def _gpu_worker(self):
        try:
            while True:
                UI.check_pause()
                with self.cond:
                    while not self.gpu_heap:
                        if UI.red_flag:
                            self.aborted = True
                            return
                        if self.prep_workers_alive == 0:
                            return
                        self.cond.wait(timeout=0.2)
                    if UI.red_flag:
                        self.aborted = True
                        return
                    _idx, job = heapq.heappop(self.gpu_heap)

                self._run_gpu_job(job)
        finally:
            with self.cond:
                self.gpu_finished = True
                self.cond.notify_all()
            self.post_queue.put(None)

    def _run_gpu_job(self, job):
        lat, lon = job.lat, job.lon
        tile = job.ensure_tile_loaded(defer_color_to_gpu=True)
        with PROG.scope(PROG.tile_name(lat, lon), None):
            want_color = job.want["color"]
            want_clouds = job.want["clouds"]
            if want_color and not UI.red_flag:
                UI.check_pause()
                if not UI.red_flag:
                    done = _step(lat, lon, "color", build_color, tile, True, want_clouds)
                    if not UI.red_flag:
                        if done:
                            BSTATE.mark_done(lat, lon, "color")
            if want_clouds and not UI.red_flag:
                UI.check_pause()
                if not UI.red_flag:
                    done = _step(lat, lon, "clouds", build_color, tile, False, True)
                    if not UI.red_flag:
                        if done:
                            BSTATE.mark_done(lat, lon, "clouds")

            want_bld = job.want["bld_overlay"]
            want_veg = job.want["veg_overlay"]
            want_grass = job.want["grass_overlay"]
            offloaded_grass = False

            if not UI.red_flag and (want_bld or want_veg or want_grass):
                UI.check_pause()
                if not UI.red_flag:
                    if want_bld or want_veg:
                        defer_for_grass = bool(want_grass)
                        if defer_for_grass:
                            PIPELINE.begin_deferred_tile_cleanup(lat, lon)
                        errors = _run_tile_bld_veg(tile, want_bld, want_veg)
                        veg_ok = (
                            isinstance(errors, dict)
                            and "veg" in errors
                            and errors["veg"] is None
                        )
                        if want_grass and veg_ok and not UI.red_flag:
                            # Veg class maps are cached on disk: grass is pure
                            # CPU and runs on the post-overlay thread so the
                            # next tile can take the GPU right away.
                            job.post_done = False
                            PROG.set_waiting(lat, lon, "grass_overlay", "CPU grass", lane="post")
                            self.post_queue.put((job, want_bld, want_veg, True))
                            offloaded_grass = True
                        elif want_grass and not UI.red_flag:
                            try:
                                done = _build_tile_grass(tile, lane="gpu")
                                if done:
                                    BSTATE.mark_done(lat, lon, "grass_overlay")
                            finally:
                                if defer_for_grass:
                                    self._cleanup_deferred(tile, want_bld, want_veg)
                        elif defer_for_grass:
                            self._cleanup_deferred(tile, want_bld, want_veg)
                    elif want_grass:
                        done = _build_tile_grass(tile, lane="gpu")
                        if done:
                            BSTATE.mark_done(lat, lon, "grass_overlay")

        with self.cond:
            job.gpu_done = True
            self.cond.notify_all()
        if not offloaded_grass:
            self._maybe_finalize(job)

    @staticmethod
    def _cleanup_deferred(tile, do_bld, do_veg):
        try:
            cache_flags = [
                name for name in ("bld_disable_cache", "veg_disable_cache")
                if hasattr(tile, name)
            ]
            ctx = (
                PIPELINE.tile_settings(tile, cache_flags)
                if cache_flags else contextlib.nullcontext()
            )
            with ctx:
                PIPELINE.end_deferred_tile_cleanup(
                    tile.lat, tile.lon, do_bld=do_bld, do_veg=do_veg
                )
        except Exception:
            pass

    def _post_worker(self):
        while True:
            item = self.post_queue.get()
            if item is None:
                return
            job, do_bld, do_veg, deferred = item
            tile = job.tile
            try:
                if not UI.red_flag:
                    UI.check_pause()
                if not UI.red_flag:
                    with PROG.scope(PROG.tile_name(job.lat, job.lon), None):
                        done = _build_tile_grass(tile, lane="post")
                        if done:
                            BSTATE.mark_done(job.lat, job.lon, "grass_overlay")
            finally:
                if deferred:
                    self._cleanup_deferred(tile, do_bld, do_veg)
                with self.cond:
                    job.post_done = True
                    self.cond.notify_all()
                self._maybe_finalize(job)

    def run(self):
        if not self.jobs:
            return 1
        num_prep = _effective_prep_workers(len(self.jobs))
        PROG.set_lane_config(prep_workers=num_prep)
        with self.cond:
            self.prep_workers_alive = num_prep

        post_thread = threading.Thread(
            target=self._post_worker, name="batch-post-cpu", daemon=True,
        )
        gpu_thread = threading.Thread(
            target=self._gpu_worker, name="batch-gpu", daemon=True,
        )
        prep_threads = [
            threading.Thread(
                target=self._prep_worker, name=f"batch-prep-{i + 1}", daemon=True,
            )
            for i in range(num_prep)
        ]

        post_thread.start()
        gpu_thread.start()
        for t in prep_threads:
            t.start()

        for t in prep_threads:
            t.join()
        gpu_thread.join()
        post_thread.join()
        return 0 if UI.red_flag else 1


class _TileOverlays:
    """Sequential fallback overlay runner used when O4_BATCH_PIPELINE=0."""

    def __init__(self):
        self.thread = None

    def start(self, tile, do_bld, do_veg, link, do_grass=False):
        self.wait()
        self.thread = threading.Thread(
            target=_build_tile_overlays,
            args=(copy.copy(tile), do_bld, do_veg, link, do_grass),
            name="tile-overlays",
            daemon=True,
        )
        self.thread.start()
        if not _batch_pipelining():
            self.wait()

    def wait(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None


################################################################################
def _end_journal_on_stop():
    """Settle the journal of a batch that red_flag cut short.

    Stop means the user is done with the batch, so it is not offered for
    resume. Anything else that raised red_flag - closing the window, mid-build
    or while paused - leaves it resumable, as a crash does.
    """
    if UI.user_stopped:
        BSTATE.complete()
    else:
        BSTATE.set_status("stopped")

################################################################################
def build_tile_list(
    tile, list_lat_lon, do_osm, do_mesh, do_mask, do_dsf, do_ovl,
    do_bld_overlay=False, do_veg_overlay=False, override_cfg=False, resume_path=None,
    do_color=False, do_clouds=False, retry=None, tile_steps=None,
    do_grass_overlay=False,
):
    """Build the steps asked for on every tile of the list.

    retry: {(lat, lon): step keys} - only these steps of these tiles run (the
    progress panel's Retry); the batch's other steps count as done already.
    tile_steps: {(lat, lon): step keys} - each tile builds only its own steps
    (an airport batch); the progress panel shows only those.
    """
    try:
        return _build_tile_list(
            tile, list_lat_lon, do_osm, do_mesh, do_mask, do_dsf, do_ovl,
            do_bld_overlay, do_veg_overlay, override_cfg, resume_path,
            do_color, do_clouds, retry, tile_steps, do_grass_overlay,
        )
    finally:
        # However this ended - finished, stopped, or an error nobody caught -
        # the journal is no longer live work, so this instance (or another)
        # can offer to resume it.
        BSTATE.release()
        PROG.end_run()

################################################################################
def _build_tile_list(
    tile, list_lat_lon, do_osm, do_mesh, do_mask, do_dsf, do_ovl,
    do_bld_overlay=False, do_veg_overlay=False, override_cfg=False, resume_path=None,
    do_color=False, do_clouds=False, retry=None, tile_steps=None,
    do_grass_overlay=False,
):
    with UI.batch_session() as acquired:
        if not acquired:
            return 0
        UI.user_stopped = False
        timer = time.time()
        # The journal lets a batch that was stopped (or that died with the app)
        # pick up at the exact step it reached rather than rebuild from scratch.
        steps = {
            "osm": bool(do_osm),
            "mesh": bool(do_mesh),
            "mask": bool(do_mask),
            "dsf": bool(do_dsf),
            "color": bool(do_color),
            "clouds": bool(do_clouds),
            "ovl": bool(do_ovl),
            "bld_overlay": bool(do_bld_overlay),
            "veg_overlay": bool(do_veg_overlay),
            "grass_overlay": bool(do_grass_overlay),
        }
        BSTATE.begin(
            list_lat_lon,
            steps,
            tile.custom_build_dir,
            override_cfg,
            resume_path=resume_path,
            tile_steps=tile_steps,
        )
        only = retry if retry is not None else tile_steps
        if only is not None:
            for (lat, lon) in list_lat_lon:
                redo = only.get((lat, lon), ())
                for step, wanted in steps.items():
                    if wanted and step not in redo:
                        BSTATE.leave_out(lat, lon, step)
        PROG.begin_run(
            list_lat_lon,
            [step for step in BSTATE.STEPS if steps[step]],
            title="Retry" if retry is not None else "Batch",
            launch={"custom_build_dir": tile.custom_build_dir, "override_cfg": bool(override_cfg)},
            tile_steps=tile_steps,
        )
        UI.lvprint(
            0,
            "Retry" if retry is not None else
            "Batch build" + (" resumed" if resume_path else " launched"),
            "for a number of",
            len(list_lat_lon),
            "tiles.",
        )
        if do_dsf:
            # Zones of an airport near a tile edge reach into the neighbouring
            # tiles of the batch, so they are planned for all tiles at once.
            tile.airport_zone_plan = _batch_airport_zone_plan(
                tile, list_lat_lon, override_cfg
            )
        try:
            if _batch_pipelining():
                scheduler = _BatchScheduler(tile, list_lat_lon, override_cfg, steps)
                scheduler.run()
                if UI.red_flag:
                    _end_journal_on_stop()
                    UI.exit_message_and_bottom_line()
                    return 0
                BSTATE.complete()
                UI.lvprint(
                    0, "Batch process completed in", UI.nicer_timer(time.time() - timer)
                )
                _print_summary()
                return 1
            PROG.set_lane_config(prep_workers=1)
            overlays = _TileOverlays()
            try:
                return _build_tiles(
                    tile, list_lat_lon, do_osm, do_mesh, do_mask, do_dsf, do_ovl,
                    do_bld_overlay, do_veg_overlay, override_cfg, steps, timer, overlays,
                    do_color, do_clouds, do_grass_overlay,
                )
            finally:
                overlays.wait()
        finally:
            tile.__dict__.pop("airport_zone_plan", None)


def _build_tiles(
    tile, list_lat_lon, do_osm, do_mesh, do_mask, do_dsf, do_ovl,
    do_bld_overlay, do_veg_overlay, override_cfg, steps, timer, overlays,
    do_color=False, do_clouds=False, do_grass_overlay=False,
):
    k = 0
    for (lat, lon) in list_lat_lon:
        k += 1
        UI.check_pause()
        if UI.red_flag:
            _end_journal_on_stop()
            UI.exit_message_and_bottom_line()
            return 0
        if any(steps.values()) and all(
            BSTATE.is_done(lat, lon, step)
            for step, wanted in steps.items()
            if wanted
        ):
            UI.vprint(
                1,
                "Skipping tile",
                FNAMES.short_latlon(lat, lon),
                "- nothing left to build for it in this batch.",
            )
            PROG.tile_skipped(lat, lon)
            _clear_todo_marker(lat, lon)
            continue
        for step, wanted in steps.items():
            if wanted and BSTATE.is_done(lat, lon, step):
                PROG.step_skipped(lat, lon, step)
        UI.vprint(
            1,
            "Dealing with tile ",
            k,
            "/",
            len(list_lat_lon),
            ":",
            FNAMES.short_latlon(lat, lon),
        )
        UI.lvprint(1, "[Batch] Steps for this tile: " + ", ".join(
            PROG.STEP_NAMES[step] for step, wanted in steps.items()
            if wanted and not BSTATE.is_done(lat, lon, step)
        ) + ".")
        (tile.lat, tile.lon) = (lat, lon)
        tile.build_dir = FNAMES.build_dir(
            tile.lat, tile.lon, tile.custom_build_dir
        )
        tile.dem = None
        if override_cfg:
            tile.read_from_config(use_global=True)
        else:
            tile.read_from_config()
        if do_osm or do_mesh or do_dsf:
            tile.make_dirs()
        if do_osm and not BSTATE.is_done(lat, lon, "osm"):
            UI.check_pause()
            done = _step(lat, lon, "osm", VMAP.build_poly_file, tile)
            if UI.red_flag:
                _end_journal_on_stop()
                UI.exit_message_and_bottom_line()
                return 0
            if done:
                BSTATE.mark_done(lat, lon, "osm")
        if do_mesh and not BSTATE.is_done(lat, lon, "mesh"):
            UI.check_pause()
            done = _step(lat, lon, "mesh", MESH.build_mesh, tile)
            if UI.red_flag:
                _end_journal_on_stop()
                UI.exit_message_and_bottom_line()
                return 0
            if done:
                BSTATE.mark_done(lat, lon, "mesh")
        if do_mask and not BSTATE.is_done(lat, lon, "mask"):
            UI.check_pause()
            done = _step(lat, lon, "mask", MASK.build_masks, tile)
            if UI.red_flag:
                _end_journal_on_stop()
                UI.exit_message_and_bottom_line()
                return 0
            if done:
                BSTATE.mark_done(lat, lon, "mask")
        want_color = do_color and not BSTATE.is_done(lat, lon, "color")
        want_clouds = do_clouds and not BSTATE.is_done(lat, lon, "clouds")
        # Step 3 corrects inline when the colour steps follow it, so no
        # texture is converted twice; the steps below finish what it could not.
        tile.color_correction = want_color
        tile.color_fill_clouds = want_clouds
        # Step 3 links the tile itself; when it did not run here (not asked
        # for, or already done) the tile is linked once its other steps end.
        dsf_ran = do_dsf and not BSTATE.is_done(lat, lon, "dsf")
        if dsf_ran:
            UI.check_pause()
            done = _step(lat, lon, "dsf", _build_tile_retrying_white, tile)
            if UI.red_flag:
                _end_journal_on_stop()
                UI.exit_message_and_bottom_line()
                return 0
            if done:
                BSTATE.mark_done(lat, lon, "dsf")
        if want_color:
            UI.check_pause()
            # With Cloud removal also selected, one pass does both.
            done = _step(lat, lon, "color", build_color, tile, True, want_clouds)
            if UI.red_flag:
                _end_journal_on_stop()
                UI.exit_message_and_bottom_line()
                return 0
            if done:
                BSTATE.mark_done(lat, lon, "color")
        if want_clouds:
            UI.check_pause()
            done = _step(lat, lon, "clouds", build_color, tile, False, True)
            if UI.red_flag:
                _end_journal_on_stop()
                UI.exit_message_and_bottom_line()
                return 0
            if done:
                BSTATE.mark_done(lat, lon, "clouds")
        if do_ovl and not BSTATE.is_done(lat, lon, "ovl"):
            UI.check_pause()
            done = _step(lat, lon, "ovl", OVL.build_overlay, lat, lon)
            if UI.red_flag:
                _end_journal_on_stop()
                UI.exit_message_and_bottom_line()
                return 0
            if done:
                BSTATE.mark_done(lat, lon, "ovl")
        want_bld = do_bld_overlay and not BSTATE.is_done(lat, lon, "bld_overlay")
        want_veg = do_veg_overlay and not BSTATE.is_done(lat, lon, "veg_overlay")
        want_grass = do_grass_overlay and not BSTATE.is_done(lat, lon, "grass_overlay")
        # One tile's overlays at a time: wait for the previous tile's, which
        # ran while this tile's steps above were built.
        overlays.wait()
        if UI.red_flag:
            _end_journal_on_stop()
            UI.exit_message_and_bottom_line()
            return 0
        if want_bld or want_veg or want_grass:
            UI.check_pause()
            overlays.start(tile, want_bld, want_veg, link=not dsf_ran, do_grass=want_grass)
        else:
            if not dsf_ran:
                SLINK.auto_link_tile(tile)
            _clear_todo_marker(lat, lon)
    overlays.wait()
    if UI.red_flag:
        _end_journal_on_stop()
        UI.exit_message_and_bottom_line()
        return 0
    BSTATE.complete()
    UI.lvprint(
        0, "Batch process completed in", UI.nicer_timer(time.time() - timer)
    )
    _print_summary()
    return 1


def _print_summary():
    summary = PROG.summary_lines()
    if summary:
        UI.lvprint(0, "\nIssues and failures (right-click them in the progress panel to retry):")
        for line in summary:
            UI.lvprint(0, line)


def _step(lat, lon, key, function, *args):
    """Run one step of a tile under the progress panel; returns its result."""
    with PROG.step(lat, lon, key) as scope:
        return scope.result(function(*args))


def _build_tile_retrying_white(tile):
    """Step 3, once more for textures that came back with white squares.

    Textures left white by an earlier build of this session are redone up
    front; any still white after the second build are the step's issues.
    """
    tile_coords = FNAMES.short_latlon(tile.lat, tile.lon)
    delete_incomplete_imgs(tile)
    done = build_tile(tile)
    with IMG._incomplete_lock:
        white_list = list(IMG.incomplete_imgs.get(tile_coords, ()))
    if white_list and not UI.red_flag:
        UI.lvprint(
            1,
            f"Attempting to rebuild textures with white squares: {white_list}",
        )
        delete_incomplete_imgs(tile)
        done = build_tile(tile)
    if not UI.red_flag:
        with IMG._incomplete_lock:
            remaining = list(IMG.incomplete_imgs.get(tile_coords, ()))
        for name in remaining:
            PROG.issue(name, "download", "parts could not be obtained; filled with white")
    return done

################################################################################
def remove_unwanted_textures(tile):
    texture_list = []
    for f in os.listdir(os.path.join(tile.build_dir, "terrain")):
        if f[-4:] != ".ter":
            continue
        if f[-5] == "y":  # water overlay
            texture_list.append("_".join(f[:-4].split("_")[:-2]) + ".dds")
        if f[-5] == "a":  # sea
            texture_list.append("_".join(f[:-4].split("_")[:-1]) + ".dds")
        else:
            texture_list.append(f.replace(".ter", ".dds"))
    for f in os.listdir(os.path.join(tile.build_dir, "textures")):
        if f[-4:] != ".dds" or TMAT.is_map_name(f):  # maps: TMAT.prune_tile
            continue
        if f not in texture_list:
            print("Removing obsolete texture", f)
            try:
                os.remove(os.path.join(tile.build_dir, "textures", f))
            except:
                pass

def delete_incomplete_imgs(tile):
    """Delete orthophoto jpegs and dds that have white squares."""
    tile_coords = FNAMES.short_latlon(tile.lat, tile.lon)
    with IMG._incomplete_lock:
        file_name_list = list(IMG.incomplete_imgs.pop(tile_coords, ()))
    if not file_name_list:
        return
    for file_name in file_name_list:
        # Delete the orthophoto jpegs with white squares
        for root, _, files in os.walk(FNAMES.Imagery_dir):
            if file_name in files:
                file_path = os.path.join(root, file_name)
                os.remove(file_path)
                UI.lvprint(1, f"Deleted: {file_name} in {file_path}")

        # Delete the tile dds textures with white squares
        # file_name has .jpg extension, so create a variable for .dds extension as well
        base_name, _ = os.path.splitext(file_name)
        file_name_dds = f"{base_name}.dds"
        for root, _, files in os.walk(tile.build_dir):
            if file_name_dds in files:
                file_path = os.path.join(root, file_name_dds)
                os.remove(file_path)
                UI.lvprint(1, f"Deleted: {file_name_dds} in {file_path}")
