"""Driver for the reference-anchored colour correction (main process).

Colour correction and cloud removal are batch steps, run after Step 3 and
before the overlays (O4_Tile_Utils.build_color).  Each runs without the
other: cloud removal alone keeps the provider's colours and only replaces the
cloud, with the fill matched to the texture around it.  When the batch builds
the tile's Step 3 too, Step 3 does the work inline (tile.color_correction /
tile.color_fill_clouds, set by the batch) so no texture is converted twice;
the steps afterwards then only find what the inline pass could not do.

The correction itself (O4_Color_Correction.py) needs torch, which is not
bundled into the exe, so it runs in the overlay .venv python like the
overlays do.  This side does everything that needs Ortho4XP's imagery
machinery:

  1. group the textures the build is about to convert by (provider, ZL);
  2. download the Sentinel-2 cloudless reference (EOX, ZL14) around each group;
  3. worker job "fit": fit every group, report cloudy textures;
  4. worker job "fill", per fill source (Bing, then Google; never the
     texture's own provider): download its textures where cloud is left, fit
     them, report what is cloudy there too;
  5. worker job "apply": correct, fill and write the DDS of every texture.
     Cloud that every source shows is filled from the Sentinel-2 reference,
     much softer (~10 m); where the chosen year is cloudy itself, from the
     clearest of the nearest years.

Cloud removal works for every provider: the source of a combined or
colour-filtered one is built here first, the way the normal conversion would.
Colour correction leaves those two kinds alone (their colours were chosen).

Whatever the worker did not convert (an error, a missing .venv) goes through
the normal conversion, so a failure here never loses a texture.
"""
import json
import os
import re
import shutil
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

import O4_File_Names as FNAMES
import O4_Imagery_Utils as IMG
import O4_Terrain_Materials as TMAT
import O4_UI_Utils as UI

REF_PROVIDER = "EOX"      # base layer; the year comes from color_reference_year
REF_CAPABILITIES = "https://tiles.maps.eox.at/wmts/1.0.0/WMTSCapabilities.xml"
REF_DEFAULT_YEAR = 2025
REF_ZL = 14
MARGIN_TILES = 1
FILL_PROVIDERS = ("BI", "GO2")    # sources of the cloud fill, in order
FILL_YEARS = 4                    # other Sentinel-2 years looked at for the last-resort fill


# Corrected DDS carry a stamp in their header (DDS_HEADER.dwReserved1[0..2];
# nvcompress itself uses [7..10]), so Step 3 knows on a rebuild whether an
# existing texture already matches the colour settings.  Bump MARK_VERSION when
# the correction changes enough that existing textures should be redone.
MARK = b"O4CC"
MARK_VERSION = 3          # 2: per-year white point (no yellow cast); 3: S2 2025 calibrated to Esri
_MARK_OFFSET = 32
FLAG_FILL = 1             # clouds removed
FLAG_KEPT = 2             # colours kept: cloud removal without colour correction
FLAG_FILL_ANY = 4         # with FLAG_FILL: stamped since every provider can be filled.  Before,
                          # only BI and GO2 were; others got FLAG_FILL with nothing filled.


def unavailable_reason():
    """Why colour correction cannot run on this install, or None."""
    if not os.path.basename(IMG.dds_convert_cmd).lower().startswith("nvcompress"):
        return "it needs nvcompress"          # the worker drives nvcompress directly
    if REF_PROVIDER not in IMG.providers_dict:
        return f"the {REF_PROVIDER} provider is missing"
    import O4_Overlay_Pipeline as PIPELINE
    if not PIPELINE._venv_exists():
        return "the overlay .venv is not set up"
    return None


def enabled(tile):
    """True when Step 3 should correct or fill inline (the batch's colour steps follow it)."""
    return (_correct(tile) or _fill(tile)) and unavailable_reason() is None


def _correct(tile):
    return bool(getattr(tile, "color_correction", False))


def _fill(tile):
    return bool(getattr(tile, "color_fill_clouds", False))


def _mark_flags(tile, correct, fill):
    # bits 16+: Sentinel-2 year, so another year redoes a corrected texture
    return ((_reference_year(tile) << 16) | (FLAG_FILL | FLAG_FILL_ANY if fill else 0)
            | (0 if correct else FLAG_KEPT))


def _filled(flags, prov):
    return bool(flags & FLAG_FILL) and (prov in FILL_PROVIDERS or bool(flags & FLAG_FILL_ANY))


def texture_mode(dds_path, correct, fill):
    """(correct, fill) to do a texture with: what is asked plus what it already has.

    Not running a step never undoes it, so a corrected texture redone for
    cloud removal is corrected again, and a filled one is filled again.
    """
    mark = dds_mark(dds_path)
    if mark is not None:
        flags = mark[1]
        correct = correct or not flags & FLAG_KEPT
        fill = fill or bool(flags & FLAG_FILL)
    return correct, fill


def _reference_year(tile):
    return int(getattr(tile, "color_reference_year", REF_DEFAULT_YEAR))


_server_years = None
_server_years_lock = threading.Lock()


def server_years():
    """Sentinel-2 cloudless years the EOX server publishes, or None when it can't be reached."""
    global _server_years
    with _server_years_lock:
        if _server_years is None:
            try:
                r = IMG.requests.get(REF_CAPABILITIES, headers=IMG.request_headers_generic, timeout=30)
                r.raise_for_status()
                _server_years = sorted({int(y) for y in re.findall(
                    r"<ows:Identifier>s2cloudless-(\d{4})_3857<", r.text)})
            except Exception as e:
                UI.vprint(1, f"   Could not read the Sentinel-2 years from the EOX server ({e}).")
                return None
        return _server_years


def check_year(year):
    """(ok, message) for a Sentinel-2 cloudless year; ok is None when the server can't be reached."""
    years = server_years()
    if years is None:
        return None, f"Could not reach the EOX server to check Sentinel-2 cloudless {year}."
    if year in years:
        return True, f"Sentinel-2 cloudless {year} is available on the EOX server."
    return False, (f"Sentinel-2 cloudless {year} is not on the EOX server.\n"
                   f"Available years: {', '.join(map(str, years))}.")


def _reference_provider(tile, year=None):
    """Provider code of the configured yearly mosaic, registered on the fly from EOX.lay.

    The year is in the code so the downloaded reference JPEGs of different
    years never mix.
    """
    year = year or _reference_year(tile)
    code = f"{REF_PROVIDER}{year}"
    with IMG._providers_lock:
        if code not in IMG.providers_dict:
            base = IMG.providers_dict[REF_PROVIDER]
            prov = dict(base)
            prov["code"] = code
            prov["url_template"] = re.sub(r"s2cloudless-\d{4}_", f"s2cloudless-{year}_", base["url_template"])
            IMG.providers_dict[code] = prov
    return code


def dds_mark(path):
    """(version, flags) of a colour-corrected DDS, or None."""
    try:
        with open(path, "rb") as f:
            head = f.read(_MARK_OFFSET + 12)
    except OSError:
        return None
    if len(head) < _MARK_OFFSET + 12 or head[_MARK_OFFSET:_MARK_OFFSET + 4] != MARK:
        return None
    return struct.unpack_from("<II", head, _MARK_OFFSET + 4)


# Textures to correct from their existing DDS because the downloaded
# orthophoto is gone (people clear Orthophotos): {(build_dir, attrs): dds path}.
# Re-encoding a BC1 texture adds ~6% to its compression error, far cheaper
# than downloading the whole tile again.
_from_dds = {}
_from_dds_lock = threading.Lock()


def correction_reason(tile, attrs, dds_path, correct, fill):
    """Why a texture still needs colour correction (correct) or cloud removal (fill), or None.

    A step never undoes another: a filled texture is not redone by colour
    correction alone, nor a corrected one by cloud removal alone.  A texture
    with its colours kept does not depend on the correction's version or year.
    """
    correct, fill = _steps(attrs, tile, correct, fill)
    if not (correct or fill):
        return None
    mark = dds_mark(dds_path)
    if mark is None:
        return "not colour-corrected yet" if correct else "clouds not removed yet"
    version, flags = mark
    if not flags & FLAG_KEPT:
        if version != MARK_VERSION:
            return "colour correction changed"
        if flags >> 16 != _reference_year(tile):
            return "corrected against another Sentinel-2 year"
    elif correct:
        return "not colour-corrected yet"
    if fill and not _filled(flags, attrs[3]):
        return "clouds not removed yet"
    return None


def _provider_colours(dds_path):
    """True when a DDS still has the provider's colours (never corrected)."""
    mark = dds_mark(dds_path)
    return mark is None or bool(mark[1] & FLAG_KEPT)


def _use_existing_dds_if_needed(tile, attrs, dds_path):
    """Work from the DDS when the orthophoto is gone and the DDS still has the provider's colours."""
    if _provider_colours(dds_path) and not _has_jpeg(tile, attrs):
        with _from_dds_lock:
            _from_dds[(tile.build_dir, tuple(attrs))] = dds_path
        return True
    return False


def rebuild_reason(tile, attrs, dds_path):
    """Why Step 3 must redo an otherwise reusable DDS for its inline correction, or None."""
    if not enabled(tile):
        return None
    reason = correction_reason(tile, attrs, dds_path, _correct(tile), _fill(tile))
    if reason and _use_existing_dds_if_needed(tile, attrs, dds_path):
        reason += ", correcting the existing texture"
    return reason


def uses_existing_dds(tile, attrs):
    """True when this texture is corrected from its DDS: nothing to download or convert normally."""
    with _from_dds_lock:
        return bool(_from_dds) and (tile.build_dir, tuple(attrs)) in _from_dds


def has_source(tile, attrs):
    """True when there is imagery to correct the texture from.

    A combined texture's layers are not looked for: it has a source once
    build_jpeg_ortho has succeeded for it.
    """
    return uses_existing_dds(tile, attrs) or _has_jpeg(tile, attrs)


def forget(tile):
    """Drop the tile's correct-from-DDS records."""
    with _from_dds_lock:
        for key in [k for k in _from_dds if k[0] == tile.build_dir]:
            del _from_dds[key]


def tile_textures(tile):
    """(attrs, dds path) of the orthophoto textures the tile's terrain files use.

    None when the tile has no terrain folder (Step 3 never ran).
    """
    ter_dir = os.path.join(tile.build_dir, "terrain")
    if not os.path.isdir(ter_dir):
        return None
    found = {}
    prefix = "BASE_TEX_NOWRAP ../textures/"
    for name in os.listdir(ter_dir):
        if not name.endswith(".ter"):
            continue
        try:
            with open(os.path.join(ter_dir, name)) as f:
                tex = next((ln[len(prefix):].strip() for ln in f if ln.startswith(prefix)), None)
        except OSError:
            continue
        m = re.fullmatch(r"(\d+)_(\d+)_(.+)(\d\d)\.dds", tex or "")
        if not m:
            continue
        ty, tx, prov, zl = int(m[1]), int(m[2]), m[3], int(m[4])
        if prov not in IMG.providers_dict and prov not in IMG.combined_providers_dict:
            continue
        found[(tx, ty, zl, prov)] = os.path.join(tile.build_dir, "textures", tex)
    return sorted(found.items())


def plan_tile(tile, correct, fill):
    """Textures of a built tile the colour steps must do: [(attrs, reason, needs_download)]."""
    todo = []
    for attrs, dds in tile_textures(tile) or []:
        if not os.path.isfile(dds):
            # Step 3 in a pipelined batch defers DDS conversion of eligible
            # textures to the GPU colour step so they are never converted twice.
            c, f = _steps(attrs, tile, correct, fill)
            if c or f:
                reason = "not colour-corrected yet" if c else "clouds not removed yet"
                todo.append((attrs, reason, not _has_jpeg(tile, attrs)))
            continue
        reason = correction_reason(tile, attrs, dds, correct, fill)
        if reason:
            from_dds = _use_existing_dds_if_needed(tile, attrs, dds)
            todo.append((attrs, reason, not from_dds and not _has_jpeg(tile, attrs)))
    return todo


def is_combined(tile, prov):
    return prov in IMG.combined_providers_dict or prov in IMG.local_combined_providers(tile)


def _color_filter(prov):
    return IMG.providers_dict[prov].get("color_filters", "none")


def fill_sources(prov):
    """Providers whose imagery replaces the clouds of prov's textures, in the order they are tried."""
    layers = {rlayer["layer_code"] for rlayer in IMG.combined_providers_dict.get(prov, ())}
    # A layer of the texture itself most likely shows the same cloud: last.
    return sorted((p for p in FILL_PROVIDERS if p != prov and p in IMG.providers_dict),
                  key=lambda p: p in layers)


def _steps(attrs, tile, correct, fill):
    """(correct, fill) narrowed to the steps that apply to the texture's provider and zoom level."""
    _tx, _ty, zl, prov = attrs
    combined = is_combined(tile, prov)
    if zl < REF_ZL or prov == REF_PROVIDER or not (combined or prov in IMG.providers_dict):
        return False, False
    return bool(correct and not combined and _color_filter(prov) == "none"), bool(fill)


def is_eligible(attrs, tile):
    """True when the tile's inline colour steps apply to ``attrs``."""
    return any(_steps(attrs, tile, _correct(tile), _fill(tile)))


def prefetch_references(tile, texture_attrs):
    """Download the EOX Sentinel-2 reference JPEGs ahead of the GPU colour pass.

    Pure network work; safe to run on a CPU/network prep worker so the GPU lane
    does not stall waiting on EOX downloads.
    """
    groups = {}
    for attrs in texture_attrs:
        if is_eligible(attrs, tile):
            groups.setdefault((attrs[3], attrs[2]), set()).add((attrs[0], attrs[1]))
    if not groups:
        return
    try:
        year = _reference_year(tile)
        ok, _msg = check_year(year)
        if ok is False:
            return
        ref_prov = _reference_provider(tile)
        for (_prov, zl), tex in sorted(groups.items()):
            for (rtx, rty) in _reference_textures(zl, tex):
                if UI.red_flag:
                    return
                IMG.build_jpeg_ortho(tile, rtx, rty, REF_ZL, ref_prov)
    except Exception as exc:
        UI.vprint(2, f"   Reference prefetch skipped ({exc}).")


def _dds_path(tile, tx, ty, zl, prov):
    return os.path.join(tile.build_dir, "textures",
                        FNAMES.dds_file_name_from_attributes(tx, ty, zl, prov))


def _jpeg_path(tile, tx, ty, zl, prov):
    return os.path.join(
        FNAMES.jpeg_file_dir_from_attributes(tile.lat, tile.lon, zl, IMG.providers_dict[prov]),
        FNAMES.jpeg_file_name_from_attributes(tx, ty, zl, prov))


def _has_jpeg(tile, attrs):
    """True when the texture's own orthophoto is on disk; a combined provider has none."""
    return not is_combined(tile, attrs[3]) and os.path.isfile(_jpeg_path(tile, *attrs))


def _source_file(tile, attrs, work):
    """Image file with the texture's provider colours, built in ``work`` where no file has them."""
    with _from_dds_lock:
        dds = _from_dds.get((tile.build_dir, tuple(attrs)))
    if dds:
        return dds
    tx, ty, zl, prov = attrs
    if is_combined(tile, prov):
        img = IMG.combine_textures(tile, tx, ty, zl, prov)
    elif _color_filter(prov) != "none":
        with Image.open(_jpeg_path(tile, *attrs)) as im:
            img = IMG.color_transform(im.convert("RGB"), _color_filter(prov))
    else:
        return _jpeg_path(tile, *attrs)
    path = os.path.join(work, f"src_{ty}_{tx}_{prov}{zl}.jpg")
    img.convert("RGB").save(path, quality=95, subsampling=0)
    return path


def _source_files(tile, texture_attrs, work, workers):
    """{attrs: source file}, without the textures whose source could not be built."""
    def one(attrs):
        if UI.red_flag:
            return None
        try:
            return _source_file(tile, attrs, work)
        except Exception as e:
            UI.lvprint(1, f"   No source imagery for {os.path.basename(_dds_path(tile, *attrs))} ({e}).")
            return None
    with ThreadPoolExecutor(max(1, workers)) as ex:
        found = zip(texture_attrs, ex.map(one, texture_attrs))
        return {attrs: path for attrs, path in found if path}


def _reference_textures(zl, textures):
    """ZL14 reference textures covering a group plus one ZL14 tile of margin.

    Must match reference_window/reference_textures in O4_Color_Correction
    (the worker imports nothing from Ortho4XP, so the arithmetic lives twice).
    Worked in ZL14 pixels: a ZL19 group can start mid-tile.
    """
    f14 = 2 ** (zl - REF_ZL)
    xs = [t[0] for t in textures]
    ys = [t[1] for t in textures]
    x0, y0 = min(xs), min(ys)
    nx, ny = (max(xs) - x0) // 16 + 1, (max(ys) - y0) // 16 + 1
    m = MARGIN_TILES * 256
    rx0, ry0 = x0 * 256 // f14 - m, y0 * 256 // f14 - m
    rw, rh = nx * 4096 // f14 + 2 * m, ny * 4096 // f14 + 2 * m
    return [(tx, ty) for ty in range((ry0 // 4096) * 16, (ry0 + rh - 1) // 4096 * 16 + 1, 16)
            for tx in range((rx0 // 4096) * 16, (rx0 + rw - 1) // 4096 * 16 + 1, 16)]


def _other_years(tile, zl, textures):
    """Reference files of the nearest other years around the textures: one [[tx, ty, path], ...] per year."""
    year = _reference_year(tile)
    others = sorted((y for y in server_years() or () if y != year), key=lambda y: (abs(y - year), -y))
    refs = sorted({ref for t in textures for ref in _reference_textures(zl, [t])})
    found = []
    for y in others[:FILL_YEARS]:
        prov = _reference_provider(tile, y)
        found.append([[tx, ty, _jpeg_path(tile, tx, ty, REF_ZL, prov)] for tx, ty in refs
                      if not UI.red_flag and IMG.build_jpeg_ortho(tile, tx, ty, REF_ZL, prov)])
    return [files for files in found if files]


def _run_worker(job, job_path):
    import O4_Overlay_Pipeline as PIPELINE
    with open(job_path, "w") as f:
        json.dump(job, f)
    code = ("import O4_Color_Correction as CC\n"
            f"CC.main({job_path!r})\n")
    rc = PIPELINE._run_venv(code)
    if rc != 0 or not os.path.isfile(job["result"]):
        return None
    with open(job["result"]) as f:
        return json.load(f)


def run(tile, texture_attrs, workers=4, correct=None, fill=None, dds_current=False):
    """Colour-correct and/or remove clouds and convert what it can; return the converted attrs.

    correct / fill: None takes the tile's inline setting; a texture already
    corrected or filled stays so (texture_mode).  dds_current: the textures'
    DDS are the tile's current imagery (the batch steps), so one with its
    colours kept and no cloud found is only stamped, not encoded again.
    """
    import O4_Overlay_Pipeline as PIPELINE
    timer = time.time()
    correct = _correct(tile) if correct is None else bool(correct)
    fill = _fill(tile) if fill is None else bool(fill)
    groups = {}
    modes = {}
    for attrs in texture_attrs:
        steps = _steps(attrs, tile, correct, fill)
        if any(steps):
            groups.setdefault((attrs[3], attrs[2]), set()).add((attrs[0], attrs[1]))
            modes[tuple(attrs)] = texture_mode(_dds_path(tile, *attrs), *steps)
    if not groups:
        return set()
    if not PIPELINE._venv_exists():
        UI.vprint(1, "   Colour correction skipped: the overlay .venv is not set up.")
        return set()
    n_correct = sum(c for c, _ in modes.values())
    what = ("Colour correction" if n_correct == len(modes)
            else "Cloud removal (colours kept)" if not n_correct
            else "Colour correction and cloud removal")
    UI.vprint(1, f"-> {what} against the Sentinel-2 reference ({len(modes)} textures).")
    work = os.path.join(FNAMES.resource_path("tmp"), "colour_" + FNAMES.short_latlon(tile.lat, tile.lon))
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    try:
        # --- reference --------------------------------------------------
        year = _reference_year(tile)
        ok, msg = check_year(year)
        if ok is False:
            UI.lvprint(1, "   Colour correction skipped: " + msg.replace("\n", " ")
                       + " Set color_reference_year to one of them.")
            return set()
        ref_prov = _reference_provider(tile)
        UI.vprint(1, f"   Reference: Sentinel-2 cloudless {year}.")
        sources = _source_files(tile, sorted(modes), work, workers)
        if UI.red_flag:
            return set()
        jobs = []
        for (prov, zl), tex in sorted(groups.items()):
            tex = {t for t in tex if (*t, zl, prov) in sources}
            if not tex:
                continue
            refs = []
            for (rtx, rty) in _reference_textures(zl, tex):
                if not IMG.build_jpeg_ortho(tile, rtx, rty, REF_ZL, ref_prov):
                    raise RuntimeError(f"could not download reference texture {rty}_{rtx}")
                refs.append([rtx, rty, _jpeg_path(tile, rtx, rty, REF_ZL, ref_prov)])
                if UI.red_flag:
                    return set()
            jobs.append({
                "id": f"{prov}_{zl}", "provider": prov, "zl": zl, "lat": tile.lat + 0.5,
                "year": year,
                "textures": [[tx, ty, sources[(tx, ty, zl, prov)]] for (tx, ty) in sorted(tex)],
                "reference": refs,
                "clouds": any(modes[(tx, ty, zl, prov)][1] for (tx, ty) in tex),
                "fills": [],
            })
        if not jobs:
            return set()
        # --- fit ----------------------------------------------------------
        fit = _run_worker({"phase": "fit", "state_dir": work, "groups": jobs,
                           "result": os.path.join(work, "fit.json")}, os.path.join(work, "fit_job.json"))
        if fit is None or UI.red_flag:
            if not UI.red_flag:
                UI.lvprint(1, "   Colour correction failed (fit); converting without it.")
            return set()
        failed = [gj for gj in jobs if "failed" in fit.get(gj["id"], {})]
        if failed:
            UI.lvprint(1, "   Colour correction failed for " + ", ".join(
                f"{gj['provider']} ZL{gj['zl']}" for gj in failed) + "; those textures are converted without it.")
            jobs = [gj for gj in jobs if gj not in failed]
            if not jobs:
                return set()
        # --- fill sources -------------------------------------------------
        unfilled = set()      # with cloud, but a source could not be had: not filled from the reference
        need = {gj["id"]: fit[gj["id"]]["need"] if gj["clouds"] else [] for gj in jobs}
        left = {gj["id"]: fit[gj["id"]]["cloudy"] if gj["clouds"] else [] for gj in jobs}
        for gj in jobs:
            if need[gj["id"]]:
                UI.vprint(1, f"   Cloud removal: {len(fit[gj['id']]['cloudy'])} {gj['provider']} "
                             f"ZL{gj['zl']} texture(s) with cloud or missing tiles.")
        for n in range(len(FILL_PROVIDERS)):
            step = []
            for gj in jobs:
                alts = fill_sources(gj["provider"])
                wanted = need[gj["id"]]
                if not wanted or n >= len(alts):
                    continue
                UI.vprint(1, f"   Cloud removal: fetching {len(wanted)} {alts[n]} texture(s) to fill "
                             f"{gj['provider']} ZL{gj['zl']}.")
                got = []
                for tx, ty in wanted:
                    if IMG.build_jpeg_ortho(tile, tx, ty, gj["zl"], alts[n]):
                        got.append([tx, ty, _jpeg_path(tile, tx, ty, gj["zl"], alts[n])])
                    else:
                        unfilled.add((tx, ty, gj["zl"], gj["provider"]))
                    if UI.red_flag:
                        return set()
                need[gj["id"]] = []
                if got:
                    gj["fills"].append({"provider": alts[n], "textures": got})
                    step.append(gj)
            if not step:
                break
            res = _run_worker({"phase": "fill", "state_dir": work, "groups": step,
                               "result": os.path.join(work, f"fill{n}.json")},
                              os.path.join(work, f"fill{n}_job.json")) or {}
            if UI.red_flag:
                return set()
            for gj in step:
                r = res.get(gj["id"], {"failed": True})
                if "failed" in r:
                    bad = gj["fills"].pop()
                    unfilled.update((tx, ty, gj["zl"], gj["provider"]) for tx, ty, _ in bad["textures"])
                    continue
                need[gj["id"]], left[gj["id"]] = r["need"], r["left"]
        for gj in jobs:
            rest = [t for t in left[gj["id"]] if (*t, gj["zl"], gj["provider"]) not in unfilled]
            if rest:
                UI.vprint(1, f"   Cloud removal: {len(rest)} {gj['provider']} ZL{gj['zl']} texture(s) have cloud "
                             "in every source; Sentinel-2 fills the rest at low resolution.")
                gj["reference_years"] = _other_years(tile, gj["zl"], rest)
                if UI.red_flag:
                    return set()
        if unfilled:
            UI.lvprint(1, f"   Cloud removal: fill imagery is missing for {len(unfilled)} texture(s); they may "
                          "keep some cloud and are tried again the next time the step runs.")
        # --- apply --------------------------------------------------------
        for gj in jobs:
            targets = []
            for tx, ty, src in gj["textures"]:
                mask = None
                if tile.imprint_masks_to_dds:
                    mpath = os.path.join(tile.build_dir, "textures",
                                         FNAMES.mask_file(tx, ty, gj["zl"], gj["provider"]))
                    mask = mpath if os.path.exists(mpath) else None
                c, f = modes[(tx, ty, gj["zl"], gj["provider"])]
                complete = (tx, ty, gj["zl"], gj["provider"]) not in unfilled
                targets.append({"tx": tx, "ty": ty, "src": src,
                                "dds": _dds_path(tile, tx, ty, gj["zl"], gj["provider"]),
                                "mask": mask, "correct": c, "fill": f,
                                "reference_fill": f and complete,
                                "flags": _mark_flags(tile, c, f and complete),
                                "stamp_only": bool(dds_current) and not c})
            gj["targets"] = targets
        res = _run_worker({"phase": "apply", "state_dir": work, "groups": jobs, "workers": workers,
                           "nvcompress": IMG.dds_convert_cmd, "tmp_dir": work,
                           "mark": [MARK.decode("ascii"), MARK_VERSION],
                           "materials": ({"relief": TMAT.relief_of(tile)} if TMAT.enabled(tile) else None),
                           "result": os.path.join(work, "apply.json")}, os.path.join(work, "apply_job.json"))
        if res is None:
            if not UI.red_flag:
                UI.lvprint(1, "   Colour correction failed (apply); converting the rest without it.")
            return set()
        done = {tuple(d) for d in res.get("done", [])}
        UI.vprint(1, f" *{what}: {len(done)} textures done in {time.time() - timer:.0f}s.")
        return done
    except Exception as e:
        UI.lvprint(1, f"   Colour correction failed ({e}); converting without it.")
        return set()
    finally:
        shutil.rmtree(work, ignore_errors=True)
        forget(tile)
