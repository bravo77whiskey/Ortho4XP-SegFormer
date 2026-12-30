"""Airport layouts from apt.dat: pavement to keep overlays off, and boundaries.

X-Plane draws each airport from the highest-priority pack that defines it, so
apt.dat files are read in scenery_packs.ini order (enabled packs only), the
first definition of an airport wins, and *GLOBAL_AIRPORTS* is read at its own
place in that order.

Per airport:
  * pavement, as [(outer_ring, [hole_rings])] with rings of (lon, lat):
      - row 100 land runways: the rectangle between the two ends, extended by
        each end's blast pad length and widened by the shoulders on both
        sides (XP12 stores the shoulder width in metres as the hundreds of
        the shoulder code: 753 = 7 m of surface 53);
      - row 102 helipads: their rectangle;
      - row 110 pavement (taxiways, aprons, shoulders): its boundary loops,
        Bezier edges sampled; the first loop is the outline, later loops holes;
  * boundaries: the row 130 airport boundary polygons, same form -- or, when
    they hold under half of the airport's own runways, the convex outline of
    its pavement and runway strips (usable_boundaries);
  * runways: each row 100 land runway's two thresholds (Runway: position,
    displaced-threshold length and marking code of each end, width);
  * draped pavement polygons (.pol) in the DSFs of the airport's own pack,
    which apt.dat does not list (pack_pavement);
  * centre and reach: the mean pavement point and the distance from it to the
    furthest one -- a stand-in footprint for airports without a boundary.
"""

import math
import os
import pickle
import re
from collections import namedtuple

EARTH_M_PER_DEG_LAT = 110574.0
BEZIER_STEPS = 8
_CACHE_VERSION = 5
# A row 130 boundary that holds less than this share of its own runways' area
# is not the airfield (KMSP's pack draws one round the terminal only); the
# airport then takes the outline of its pavement and runway strips instead.
MIN_BOUNDARY_RUNWAY_SHARE = 0.5
# Runway strip (ICAO Annex 14, graded grass either side of a runway): half
# width for instrument-size runways (30 m wide or more) and smaller ones, and
# the length past each end.
STRIP_HALF_WIDTH_M = (140.0, 40.0)
STRIP_END_M = 60.0
# Shoulder codes from before XP12 carry no width: assume the ICAO-typical
# 7.5 m a side (60 m over all for a 45 m runway).
LEGACY_SHOULDER_M = 7.5
# apt.dat row 110 surface codes that are natural grass, not hard pavement
# (3 = Turf/grass).
APT_GRASS_SURFACES = frozenset({"3"})
# Draped polygons that are pavement, or painted on it, by their .pol path or,
# for a pack's own .pol, its texture name.
PAVEMENT_POL_RE = re.compile(r"pavement|asphalt|concrete|tarmac|apron|taxiway|runway|"
                             r"lib/airport/(markings|lines)/", re.I)
# .pol SURFACE / LAYER_GROUP values that are unpaved even when the path matches
# PAVEMENT_POL_RE (e.g. lib/airport/pavement/twy_grass_1.pol).
UNPAVED_POL_SURFACES = frozenset({"grass", "dirt", "gravel", "lakebed", "snow", "water"})
UNPAVED_POL_LAYERS = frozenset({"unpaved_taxiways", "unpaved_runways"})
UV_PARAM = 65535
# Texture alpha thresholds separating solid pavement from transparent effect /
# weathering / marking decals.  0.55 sits cleanly above 50% (128/255) uniform
# semi-transparent tint overlays while keeping genuinely opaque surfaces.
DEFAULT_ALPHA_CUTOFF = 0.55
SOLID_OPAQUE_SHARE = 0.85
TILED_OPAQUE_SHARE = 0.50
UV_MIN_OPAQUE_SHARE = 0.02

Airport = namedtuple("Airport", "icao pack pavement boundaries lat lon reach_m pack_dir runways")
# A UV-mapped draped pavement polygon whose texture has both opaque and
# transparent areas: rasterised per pixel so only opaque pixels exclude grass.
# rings: [outer, hole, ...], each an (n, 4) float64 array of (lon, lat, s, t).
# bbox: (lat_s, lon_w, lat_n, lon_e).
AlphaPavementPatch = namedtuple("AlphaPavementPatch", "texture rings bbox cutoff nowrap")
# One land runway: per end (1, 2) the runway end, displaced threshold length (m)
# and apt.dat marking code (0 none, 1 visual, 2 non-precision, 3 precision,
# 4 UK non-precision, 5 UK precision, 6 EASA non-precision, 7 EASA precision).
Runway = namedtuple("Runway", "width lat1 lon1 disp1 mark1 lat2 lon2 disp2 mark2")


def _m_per_deg_lon(lat):
    return 111320.0 * math.cos(math.radians(lat))


def _offset(lon, lat, east_m, north_m):
    return lon + east_m / _m_per_deg_lon(lat), lat + north_m / EARTH_M_PER_DEG_LAT


def shoulder_width_m(code):
    """Width of one runway shoulder from the row 100 shoulder code."""
    code = int(code)
    if code <= 0:
        return 0.0
    return float(code // 100) if code >= 100 else LEGACY_SHOULDER_M


def _runway_rect(width, lat1, lon1, blast1, lat2, lon2, blast2):
    lat_c = 0.5 * (lat1 + lat2)
    kx, ky = _m_per_deg_lon(lat_c), EARTH_M_PER_DEG_LAT
    dx, dy = (lon2 - lon1) * kx, (lat2 - lat1) * ky
    length = math.hypot(dx, dy)
    if length < 1.0:
        return None
    ux, uy = dx / length, dy / length           # along the runway, metres
    px, py = -uy, ux                            # across
    a = (lon1 - ux * blast1 / kx, lat1 - uy * blast1 / ky)
    b = (lon2 + ux * blast2 / kx, lat2 + uy * blast2 / ky)
    hw = 0.5 * width
    return [(a[0] + px * hw / kx, a[1] + py * hw / ky), (b[0] + px * hw / kx, b[1] + py * hw / ky),
            (b[0] - px * hw / kx, b[1] - py * hw / ky), (a[0] - px * hw / kx, a[1] - py * hw / ky)]


def _helipad_rect(lat, lon, heading, length, width):
    h = math.radians(heading)
    ax, ay = math.sin(h), math.cos(h)            # along the heading (east, north)
    px, py = ay, -ax
    return [_offset(lon, lat, sa * ax * length / 2 + sp * px * width / 2,
                    sa * ay * length / 2 + sp * py * width / 2)
            for sa, sp in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def _bezier_ring(nodes):
    """nodes: (lon, lat, ctrl_lon or None, ctrl_lat or None), closed loop."""
    ring = []
    n = len(nodes)
    for i in range(n):
        x0, y0, cx0, cy0 = nodes[i]
        x3, y3, cx3, cy3 = nodes[(i + 1) % n]
        if cx0 is None and cx3 is None:
            ring.append((x0, y0))
            continue
        p1 = (cx0, cy0) if cx0 is not None else (x0, y0)
        # A node's control point steers the curve leaving it; the curve
        # arriving at it uses the mirror image.
        p2 = (2 * x3 - cx3, 2 * y3 - cy3) if cx3 is not None else (x3, y3)
        for s in range(BEZIER_STEPS):
            t = s / BEZIER_STEPS
            mt = 1 - t
            ring.append((mt ** 3 * x0 + 3 * mt * mt * t * p1[0] + 3 * mt * t * t * p2[0] + t ** 3 * x3,
                         mt ** 3 * y0 + 3 * mt * mt * t * p1[1] + 3 * mt * t * t * p2[1] + t ** 3 * y3))
    return ring


def parse_apt_dat(path):
    """Yield (icao, pavement, boundaries) for every airport in one apt.dat."""
    for icao, pavement, boundaries, _runways in parse_airports(path):
        yield icao, pavement, boundaries


_APT_INDEX_VERSION = 1
_APT_INDEX_MIN_BYTES = 1 << 20  # build offset+bbox index for files >= 1 MB (Global apt.dat is ~380 MB)


def _scan_apt_bbox_index(path):
    """Fast single-pass byte-offset + lat/lon bbox index for a large apt.dat.

    Avoids Bezier tessellation and full float parsing for out-of-tile airports:
    each tile later seeks directly to its nearby airports in milliseconds.
    """
    entries = []
    icao = None
    start_off = 0
    min_lat = 91.0
    max_lat = -91.0
    min_lon = 181.0
    max_lon = -181.0
    in_geom = False
    pos = 0
    with open(path, "rb") as f:
        for raw in f:
            line_len = len(raw)
            s = raw.lstrip()
            if not s:
                pos += line_len
                continue
            sp = s.find(b" ")
            tb = s.find(b"\t")
            if sp < 0 or (0 <= tb < sp):
                sp = tb
            code = s if sp < 0 else s[:sp]
            if code in (b"1", b"16", b"17", b"99"):
                if icao is not None and min_lat <= max_lat:
                    entries.append((icao, start_off, pos - start_off,
                                    min_lat, max_lat, min_lon, max_lon))
                if code == b"99":
                    icao = None
                else:
                    parts = s.split(None, 5)
                    icao = parts[4].decode("utf-8", errors="replace") if len(parts) > 4 else None
                start_off = pos
                min_lat, max_lat = 91.0, -91.0
                min_lon, max_lon = 181.0, -181.0
                in_geom = False
            elif icao is not None:
                if code in (b"111", b"112", b"113", b"114", b"115", b"116"):
                    if in_geom:
                        parts = s.split(None, 3)
                        if len(parts) >= 3:
                            try:
                                la = float(parts[1])
                                lo = float(parts[2])
                                if la < min_lat: min_lat = la
                                if la > max_lat: max_lat = la
                                if lo < min_lon: min_lon = lo
                                if lo > max_lon: max_lon = lo
                            except ValueError:
                                pass
                else:
                    in_geom = False
                    if code == b"110":
                        in_geom = True
                    elif code == b"100":
                        parts = s.split()
                        if len(parts) >= 20:
                            try:
                                for li, loi in ((9, 10), (18, 19)):
                                    la = float(parts[li])
                                    lo = float(parts[loi])
                                    if la < min_lat: min_lat = la
                                    if la > max_lat: max_lat = la
                                    if lo < min_lon: min_lon = lo
                                    if lo > max_lon: max_lon = lo
                            except ValueError:
                                pass
                    elif code == b"102":
                        parts = s.split(None, 4)
                        if len(parts) >= 4:
                            try:
                                la = float(parts[2])
                                lo = float(parts[3])
                                if la < min_lat: min_lat = la
                                if la > max_lat: max_lat = la
                                if lo < min_lon: min_lon = lo
                                if lo > max_lon: max_lon = lo
                            except ValueError:
                                pass
            pos += line_len
    if icao is not None and min_lat <= max_lat:
        entries.append((icao, start_off, pos - start_off,
                        min_lat, max_lat, min_lon, max_lon))
    return entries


def _load_or_build_apt_index(path, cache_dir=None):
    """Return cached bbox index for ``path`` when >= 1 MB, else None."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    if st.st_size < _APT_INDEX_MIN_BYTES:
        return None
    stamp = (_APT_INDEX_VERSION, os.path.realpath(path), st.st_size, st.st_mtime_ns)
    idx_path = None
    if cache_dir:
        import hashlib
        h = hashlib.sha1(os.path.realpath(path).encode("utf-8")).hexdigest()[:12]
        idx_path = os.path.join(cache_dir, f"apt_index_{h}.pkl")
        try:
            with open(idx_path, "rb") as f:
                cached = pickle.load(f)
            if cached.get("stamp") == stamp:
                return cached["entries"]
        except (OSError, pickle.UnpicklingError, EOFError, KeyError, TypeError):
            pass
    entries = _scan_apt_bbox_index(path)
    if idx_path:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            tmp = f"{idx_path}.{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                pickle.dump({"stamp": stamp, "entries": entries}, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, idx_path)
        except OSError:
            pass
    return entries


def _parse_airport_lines(lines):
    """Yield (icao, pavement, boundaries, runways) from an iterable of text lines."""
    icao, pavement, boundaries, runways = None, [], [], []
    loops, nodes, in_pavement, in_boundary = [], [], False, False

    def close_loops():
        nonlocal loops, nodes, in_pavement, in_boundary
        if in_pavement and loops:
            pavement.append((loops[0], loops[1:]))
        if in_boundary and loops:
            boundaries.append((loops[0], loops[1:]))
        loops, nodes, in_pavement, in_boundary = [], [], False, False

    for line in lines:
        parts = line.split()
        if not parts:
            continue
        code = parts[0]
        if code in ("1", "16", "17", "99"):
            close_loops()
            if icao is not None:
                yield icao, pavement, boundaries, runways
            icao = parts[4] if len(parts) > 4 and code != "99" else None
            pavement, boundaries, runways = [], [], []
            continue
        if icao is None:
            continue
        if code in ("111", "112", "113", "114", "115", "116"):
            if not (in_pavement or in_boundary):
                continue
            lat, lon = float(parts[1]), float(parts[2])
            if code in ("112", "114", "116"):
                nodes.append((lon, lat, float(parts[4]), float(parts[3])))
            else:
                nodes.append((lon, lat, None, None))
            if code in ("113", "114", "115", "116"):
                if len(nodes) >= 3:
                    loops.append(_bezier_ring(nodes))
                nodes = []
            continue
        close_loops()
        try:
            if code == "110":
                in_pavement = not (len(parts) > 1 and parts[1] in APT_GRASS_SURFACES)
            elif code == "130":
                in_boundary = True
            elif code == "100":
                width = float(parts[1]) + 2 * shoulder_width_m(float(parts[3]))
                lat1, lon1, blast1 = float(parts[9]), float(parts[10]), float(parts[12])
                lat2, lon2, blast2 = float(parts[18]), float(parts[19]), float(parts[21])
                r = _runway_rect(width, lat1, lon1, blast1, lat2, lon2, blast2)
                if r:
                    pavement.append((r, []))
                    runways.append(Runway(float(parts[1]), lat1, lon1, float(parts[11]),
                                          int(float(parts[13])), lat2, lon2, float(parts[20]),
                                          int(float(parts[22]))))
            elif code == "102":
                pavement.append((_helipad_rect(float(parts[2]), float(parts[3]), float(parts[4]),
                                               float(parts[5]), float(parts[6])), []))
        except (IndexError, ValueError):
            pass
    close_loops()
    if icao is not None:
        yield icao, pavement, boundaries, runways


def parse_airports(path, near_bbox=None, index_cache_dir=None):
    """Yield (icao, pavement, boundaries, runways) for airports in one apt.dat.

    When ``near_bbox=(lat_s, lat_n, lon_w, lon_e)`` is given on a large file
    (e.g. Global Airports' 380 MB apt.dat), a byte-offset bbox index skips
    unrelated airports without parsing or Bezier-sampling them.
    """
    if near_bbox is not None:
        entries = _load_or_build_apt_index(path, index_cache_dir)
        if entries is not None:
            bs, bn, bw, be = near_bbox
            with open(path, "rb") as f:
                for _icao, off, length, emin_la, emax_la, emin_lo, emax_lo in entries:
                    if emax_la < bs or emin_la > bn or emax_lo < bw or emin_lo > be:
                        continue
                    f.seek(off)
                    chunk = f.read(length).decode("utf-8", errors="replace")
                    yield from _parse_airport_lines(chunk.splitlines())
            return
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        yield from _parse_airport_lines(f)


def _apt_sources(xplane_dir):
    """(pack name, apt.dat path) in scenery_packs.ini priority order; the
    pack's folder is two levels above its apt.dat."""
    ini = os.path.join(xplane_dir, "Custom Scenery", "scenery_packs.ini")
    sources = []
    with open(ini, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("SCENERY_PACK "):
                continue                         # SCENERY_PACK_DISABLED and headers
            entry = line[len("SCENERY_PACK "):].strip()
            if entry == "*GLOBAL_AIRPORTS*":
                sources.append(("Global Airports", os.path.join(
                    xplane_dir, "Global Scenery", "Global Airports", "Earth nav data", "apt.dat")))
                continue
            path = entry if os.path.isabs(entry) else os.path.join(xplane_dir, entry)
            sources.append((os.path.basename(entry.rstrip("/\\")), os.path.join(path, "Earth nav data", "apt.dat")))
    return sources


def _local_polygon(outer, holes, lat0):
    from shapely.geometry import Polygon
    kx = _m_per_deg_lon(lat0)
    return Polygon([(x * kx, y * EARTH_M_PER_DEG_LAT) for x, y in outer],
                   [[(x * kx, y * EARTH_M_PER_DEG_LAT) for x, y in h] for h in holes]).buffer(0)


def boundary_runway_share(boundaries, runways, lat0):
    """Share of the runways' area (as drawn, without shoulders) inside the
    boundaries, or None without runways or boundaries."""
    from shapely.ops import unary_union
    rects = [_runway_rect(r.width, r.lat1, r.lon1, 0.0, r.lat2, r.lon2, 0.0) for r in runways]
    rects = [r for r in rects if r]
    if not rects or not boundaries:
        return None
    rw = unary_union([_local_polygon(r, [], lat0) for r in rects])
    if rw.area <= 0:
        return None
    b = unary_union([_local_polygon(o, h, lat0) for o, h in boundaries])
    return rw.intersection(b).area / rw.area


def pavement_outline(pavement, runways, lat0):
    """Convex outline of an airport's pavement and its runway strips, as a
    boundary [(outer, [])], or [] without anything to outline."""
    from shapely.geometry import MultiPoint
    pts = [p for outer, _ in pavement for p in outer]
    for r in runways:
        half = STRIP_HALF_WIDTH_M[0] if r.width >= 30.0 else STRIP_HALF_WIDTH_M[1]
        strip = _runway_rect(2 * half, r.lat1, r.lon1, STRIP_END_M, r.lat2, r.lon2, STRIP_END_M)
        if strip:
            pts.extend(strip)
    if len(pts) < 3:
        return []
    kx = _m_per_deg_lon(lat0)
    hull = MultiPoint([(x * kx, y * EARTH_M_PER_DEG_LAT) for x, y in pts]).convex_hull
    if hull.geom_type != "Polygon":
        return []
    return [([(x / kx, y / EARTH_M_PER_DEG_LAT) for x, y in list(hull.exterior.coords)[:-1]], [])]


def usable_boundaries(icao, pavement, boundaries, runways, lat0, log=print):
    """The airport's boundaries, or its pavement outline when they miss most
    of its runways (a boundary drawn round one part of the airport)."""
    try:
        share = boundary_runway_share(boundaries, runways, lat0)
    except Exception:                            # degenerate geometry: keep what apt.dat says
        return boundaries
    if share is None or share >= MIN_BOUNDARY_RUNWAY_SHARE:
        return boundaries
    outline = pavement_outline(pavement, runways, lat0)
    log(f"{icao}: apt.dat boundary holds {share:.0%} of the runways; "
        f"using the pavement and runway-strip outline instead")
    return outline


def _near(rings, lat0, lon0, radius_m):
    kx = _m_per_deg_lon(lat0)
    r2 = radius_m * radius_m
    return any(((lon - lon0) * kx) ** 2 + ((lat - lat0) * EARTH_M_PER_DEG_LAT) ** 2 <= r2
               for outer, _ in rings for lon, lat in outer)


def airports_near(xplane_dir, lat0, lon0, radius_m, log=print, index_cache_dir=None):
    """Every airport with pavement within radius_m of the point, using the
    highest-priority definition of each.  Returns a list of Airport."""
    d_lat = radius_m / EARTH_M_PER_DEG_LAT + 0.1
    d_lon = radius_m / max(1.0, _m_per_deg_lon(lat0)) + 0.1
    near_bbox = (lat0 - d_lat, lat0 + d_lat, lon0 - d_lon, lon0 + d_lon)
    seen, out = set(), []
    for name, apt in _apt_sources(xplane_dir):
        try:
            if not os.path.isfile(apt):
                continue
            for icao, pavement, bounds, runways in parse_airports(
                apt, near_bbox=near_bbox, index_cache_dir=index_cache_dir
            ):
                if icao in seen or not pavement or not _near(pavement, lat0, lon0, radius_m):
                    continue
                seen.add(icao)
                pts = [p for outer, _ in pavement for p in outer]
                clat = sum(p[1] for p in pts) / len(pts)
                clon = sum(p[0] for p in pts) / len(pts)
                kx = _m_per_deg_lon(clat)
                reach = max(math.hypot((p[0] - clon) * kx, (p[1] - clat) * EARTH_M_PER_DEG_LAT) for p in pts)
                pack_dir = os.path.dirname(os.path.dirname(apt)) if name != "Global Airports" else None
                bounds = usable_boundaries(icao, pavement, bounds, runways, clat, log=log)
                out.append(Airport(icao, name, pavement, bounds, clat, clon, reach, pack_dir,
                                   list(runways)))
        except OSError as exc:                   # unreadable disk sectors: skip, don't abort
            log(f"apt.dat unreadable, skipped: {apt}: {exc}")
    return out


def airports_for_tile(xplane_dir, tile_lat, tile_lon, cache_dir=None, log=print):
    """Airports whose centre lies in (or within ~5 km of) the one-degree tile.

    Parsing every apt.dat (the global one is ~380 MB) takes 10-25 s, so the
    result is cached per tile against scenery_packs.ini and the global apt.dat
    (size and mtime): any change to either re-reads them.
    """
    gapt = os.path.join(xplane_dir, "Global Scenery", "Global Airports", "Earth nav data", "apt.dat")
    ini = os.path.join(xplane_dir, "Custom Scenery", "scenery_packs.ini")
    stamp = (_CACHE_VERSION,) + tuple(
        (os.path.getsize(p), int(os.path.getmtime(p))) if os.path.exists(p) else None for p in (ini, gapt))
    cpath = None
    if cache_dir:
        cpath = os.path.join(cache_dir, f"airports_{tile_lat:+03d}{tile_lon:+04d}.pkl")
        try:
            with open(cpath, "rb") as f:
                cached = pickle.load(f)
            if cached.get("stamp") == stamp:
                return [Airport(*a) for a in cached["airports"]]
        except (OSError, pickle.UnpicklingError, EOFError, KeyError, TypeError):
            pass
    # 80 km from the tile centre reaches every corner of a one-degree tile.
    found = airports_near(xplane_dir, tile_lat + 0.5, tile_lon + 0.5, 80000.0,
                          log=log, index_cache_dir=cache_dir)
    margin = 0.05
    airports = [a for a in found if tile_lat - margin <= a.lat <= tile_lat + 1 + margin
                and tile_lon - margin <= a.lon <= tile_lon + 1 + margin]
    if cpath:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            tmp = cpath + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump({"stamp": stamp, "airports": [tuple(a) for a in airports]}, f)
            os.replace(tmp, cpath)
        except OSError:
            pass
    return airports


def _resolve_pol_texture(pol_path, tex_rel):
    """Resolve a .pol's TEXTURE path, honouring X-Plane's .dds/.png fallback."""
    if not tex_rel:
        return None
    base = os.path.join(os.path.dirname(pol_path), tex_rel.replace("\\", "/"))
    if os.path.isfile(base):
        return base
    root, _ = os.path.splitext(base)
    for ext in (".dds", ".png", ".DDS", ".PNG"):
        cand = root + ext
        if os.path.isfile(cand):
            return cand
    return None


def _read_pol_info(pol_path):
    """Parse directives of one .pol file needed to decide whether it is solid pavement."""
    info = {
        "texture": None,
        "nowrap": False,
        "surface": None,
        "layer_group": None,
        "no_alpha": False,
        "cutoff": DEFAULT_ALPHA_CUTOFF,
    }
    try:
        with open(pol_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                key = parts[0]
                if key in ("TEXTURE", "TEXTURE_NOWRAP") and len(parts) > 1:
                    info["texture"] = s.split(None, 1)[1].strip()
                    info["nowrap"] = (key == "TEXTURE_NOWRAP")
                elif key == "SURFACE" and len(parts) > 1:
                    info["surface"] = parts[1].lower()
                elif key == "LAYER_GROUP" and len(parts) > 1:
                    info["layer_group"] = parts[1].lower()
                elif key == "NO_ALPHA":
                    info["no_alpha"] = True
                elif key == "GLOBAL_no_blend":
                    if len(parts) > 1:
                        try:
                            val = float(parts[1])
                            if 0.0 < val <= 1.0:
                                info["cutoff"] = val
                        except ValueError:
                            pass
                    else:
                        info["cutoff"] = 0.5
    except OSError:
        return None
    return info


def _texture_alpha_stats(tex_path, cutoff, alpha_cache=None):
    """Subsampled alpha coverage of tex_path, or None if the image cannot be read."""
    key = (tex_path, round(float(cutoff), 3))
    if alpha_cache is not None and key in alpha_cache:
        return alpha_cache[key]
    res = None
    try:
        import numpy as np
        from PIL import Image
        with Image.open(tex_path) as im:
            if "A" not in im.mode:
                res = {"has_alpha": False, "opaque_share": 1.0, "max_a": 1.0}
            else:
                a = np.asarray(im.getchannel("A"), dtype=np.uint8)
                step = max(1, min(a.shape) // 128)
                sub = a[::step, ::step].astype(np.float32) / 255.0
                res = {
                    "has_alpha": True,
                    "opaque_share": float((sub >= cutoff).mean()),
                    "max_a": float(sub.max()) if sub.size else 0.0,
                }
    except Exception:
        res = None
    if alpha_cache is not None:
        alpha_cache[key] = res
    return res


class _PolLibraryResolver:
    """Lazy virtual-path -> real .pol resolver over Custom Scenery & default scenery.

    Honours X-Plane ``REGION_DEFINE`` / ``REGION_RECT`` / ``REGION_ALL`` /
    ``REGION`` blocks for ``(tile_lat, tile_lon)`` so a tile-local override
    (e.g. a blank .pol replacing a library surface at one airport) never leaks
    to other tiles.
    """

    _EXPORT_CMDS = frozenset({"EXPORT", "EXPORT_EXCLUDE", "EXPORT_BACKUP",
                              "EXPORT_RATIO", "EXPORT_EXTEND", "EXPORT_SEASON"})

    def __init__(self, xplane_dir, tile_lat=None, tile_lon=None):
        self._xplane_dir = xplane_dir
        self._tile_lat = tile_lat
        self._tile_lon = tile_lon
        self._primary = None
        self._backup = None

    def _build(self):
        self._primary, self._backup = {}, {}
        if not self._xplane_dir:
            return
        pack_dirs = []
        cs = os.path.join(self._xplane_dir, "Custom Scenery")
        if os.path.isdir(cs):
            try:
                import O4_Scenery_Packs as PACKS
                pack_dirs.extend(p for _, p in PACKS.active_scenery_pack_dirs(cs))
            except Exception:
                pass
        def_root = os.path.join(self._xplane_dir, "Resources", "default scenery")
        if os.path.isdir(def_root):
            try:
                for entry in sorted(os.scandir(def_root), key=lambda e: e.name.lower()):
                    if entry.is_dir():
                        pack_dirs.append(entry.path)
            except OSError:
                pass
        for pdir in pack_dirs:
            lib = os.path.join(pdir, "library.txt")
            if not os.path.isfile(lib):
                continue
            try:
                with open(lib, "r", encoding="utf-8", errors="ignore") as f:
                    data = f.read()
            except OSError:
                continue
            if ".pol" not in data.lower():
                continue
            regions = {"all": True}
            cur_def = None
            cur_active = True
            for raw in data.splitlines():
                s = raw.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split(None, 1)
                cmd = parts[0]
                if cmd == "REGION_DEFINE" and len(parts) > 1:
                    cur_def = parts[1].split()[0].lower()
                    regions[cur_def] = False
                    continue
                if cmd == "REGION_ALL":
                    if cur_def is not None:
                        regions[cur_def] = True
                    continue
                if cmd == "REGION_RECT" and len(parts) > 1:
                    if cur_def is not None and self._tile_lat is not None and self._tile_lon is not None:
                        rp = parts[1].split()
                        if len(rp) >= 4:
                            try:
                                w, so, e, n = int(rp[0]), int(rp[1]), int(rp[2]), int(rp[3])
                                if w <= self._tile_lon <= e and so <= self._tile_lat <= n:
                                    regions[cur_def] = True
                            except ValueError:
                                pass
                    continue
                if cmd == "REGION" and len(parts) > 1:
                    cur_active = regions.get(parts[1].split()[0].lower(), False)
                    continue
                if not cur_active or len(parts) < 2 or cmd not in self._EXPORT_CMDS:
                    continue
                if ".pol" not in parts[1].lower():
                    continue
                rest = parts[1].strip()
                if cmd in ("EXPORT_RATIO", "EXPORT_SEASON"):
                    rparts = rest.split(None, 2)
                    if len(rparts) < 3:
                        continue
                    vpath, real_rel = rparts[1], rparts[2]
                else:
                    rparts = rest.split(None, 1)
                    if len(rparts) < 2:
                        continue
                    vpath, real_rel = rparts[0], rparts[1]
                vkey = vpath.replace("\\", "/").lower()
                if not vkey.endswith(".pol"):
                    continue
                target = self._backup if cmd == "EXPORT_BACKUP" else self._primary
                if vkey in target:
                    continue
                real_abs = os.path.join(pdir, real_rel.strip().replace("\\", "/"))
                if os.path.isfile(real_abs):
                    target[vkey] = real_abs

    def __call__(self, vpath):
        if self._primary is None:
            self._build()
        vkey = vpath.replace("\\", "/").lower()
        return self._primary.get(vkey) or self._backup.get(vkey)


def _infer_xplane_dir(airports):
    """Best-effort X-Plane root from an airport pack inside Custom Scenery."""
    for a in airports:
        if not a.pack_dir:
            continue
        parent = os.path.dirname(os.path.abspath(a.pack_dir))
        if os.path.basename(parent).lower() == "custom scenery":
            return os.path.dirname(parent)
    return None


def _classify_pol(pol_def, pack_dir, pol_resolver=None, alpha_cache=None):
    """Classify a DSF POLYGON_DEF entry for grass exclusion.

    Returns:
      - ("skip", reason): not pavement (reason=None), or unpaved/transparent
        effect polygon that should allow grass (reason="transparent"|"unpaved");
      - ("solid", None): opaque pavement polygon (exclude the whole polygon);
      - ("mixed", (tex_path, cutoff, nowrap, opaque_share, max_a, layer_group)):
        partially transparent texture -- UV-mapped polygons are rasterised per
        pixel by alpha, tiled polygons are kept only when opaque_share >=
        TILED_OPAQUE_SHARE.
    """
    path = pol_def.replace("\\", "/")
    if not path.lower().endswith(".pol"):
        return ("skip", None)
    path_match = bool(PAVEMENT_POL_RE.search(path))
    pol_path = None
    if pack_dir:
        cand = os.path.join(pack_dir, path)
        if os.path.isfile(cand):
            pol_path = cand
    if pol_path is None and path_match and pol_resolver is not None:
        pol_path = pol_resolver(path)
    if pol_path is None:
        # Unresolved library .pol: fall back to the path heuristic.
        return ("solid", None) if path_match else ("skip", None)
    info = _read_pol_info(pol_path)
    if info is None:
        return ("solid", None) if path_match else ("skip", None)
    tex_match = bool(info["texture"] and PAVEMENT_POL_RE.search(info["texture"]))
    if not (path_match or tex_match):
        return ("skip", None)
    if info["surface"] in UNPAVED_POL_SURFACES or info["layer_group"] in UNPAVED_POL_LAYERS:
        return ("skip", "unpaved")
    if info["no_alpha"]:
        return ("solid", None)
    tex_path = _resolve_pol_texture(pol_path, info["texture"])
    if tex_path is None:
        # Texture missing on disk (e.g. stripped test fixture): stay conservative.
        return ("solid", None)
    stats = _texture_alpha_stats(tex_path, info["cutoff"], alpha_cache=alpha_cache)
    if stats is None:
        return ("solid", None)
    if not stats["has_alpha"] or stats["opaque_share"] >= SOLID_OPAQUE_SHARE:
        return ("solid", None)
    if stats["max_a"] < info["cutoff"] or stats["opaque_share"] < UV_MIN_OPAQUE_SHARE:
        return ("skip", "transparent")
    return ("mixed", (tex_path, info["cutoff"], info["nowrap"],
                      stats["opaque_share"], stats["max_a"], info["layer_group"]))


def _pol_is_pavement(pol_def, pack_dir, pol_resolver=None, alpha_cache=None):
    """True for a draped polygon that is solid pavement (or majority-opaque tiled pavement)."""
    kind, info = _classify_pol(pol_def, pack_dir, pol_resolver=pol_resolver, alpha_cache=alpha_cache)
    if kind == "solid":
        return True
    if kind == "mixed":
        return info[3] >= TILED_OPAQUE_SHARE
    return False


def _dsf_pavement_layers_with_stats(text_path, pack_dir, pol_resolver=None, alpha_cache=None):
    """Parse one disassembled DSF into (solid_polys, alpha_patches, n_skipped)."""
    import numpy as np
    defs, solid, alpha = [], [], []
    mode, cur_info, windings, ring = "skip", None, [], None
    n_skipped = 0
    with open(text_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("POLYGON_POINT "):
                if ring is not None:
                    parts = line.split()
                    if mode == "alpha":
                        if len(parts) >= 5:
                            ring.append([float(v) for v in parts[1:5]])
                    elif len(parts) >= 3:
                        ring.append((float(parts[1]), float(parts[2])))
            elif line.startswith("BEGIN_WINDING"):
                ring = [] if mode != "skip" else None
            elif line.startswith("END_WINDING"):
                if mode != "skip" and ring and len(ring) >= 3:
                    windings.append(np.asarray(ring, np.float64) if mode == "alpha" else ring)
                ring = None
            elif line.startswith("BEGIN_POLYGON "):
                parts = line.split()
                idx = int(parts[1])
                param = int(parts[2]) if len(parts) > 2 else 0
                kind, info = defs[idx] if idx < len(defs) else ("skip", None)
                mode, cur_info, windings = "skip", None, []
                if kind == "solid":
                    mode = "solid"
                elif kind == "mixed":
                    tex_path, cutoff, nowrap, opaque_share, max_a, layer_group = info
                    if param == UV_PARAM:
                        if layer_group == "markings" and opaque_share < 0.15 and max_a < 0.9:
                            n_skipped += 1
                        else:
                            mode = "alpha"
                            cur_info = (tex_path, cutoff, nowrap)
                    elif opaque_share >= TILED_OPAQUE_SHARE:
                        mode = "solid"
                    else:
                        n_skipped += 1
                elif info in ("transparent", "unpaved"):
                    n_skipped += 1
            elif line.startswith("END_POLYGON"):
                if mode == "solid" and windings:
                    solid.append((windings[0], windings[1:]))
                elif mode == "alpha" and windings:
                    outer = windings[0]
                    bbox = (float(outer[:, 1].min()), float(outer[:, 0].min()),
                            float(outer[:, 1].max()), float(outer[:, 0].max()))
                    tex_path, cutoff, nowrap = cur_info
                    alpha.append(AlphaPavementPatch(tex_path, windings, bbox, cutoff, nowrap))
                mode, cur_info, windings = "skip", None, []
            elif line.startswith("POLYGON_DEF "):
                defs.append(_classify_pol(line.split(" ", 1)[1].strip(), pack_dir,
                                          pol_resolver=pol_resolver, alpha_cache=alpha_cache))
    return solid, alpha, n_skipped


def dsf_pavement_layers(text_path, pack_dir, pol_resolver=None, alpha_cache=None):
    """Draped pavement of one disassembled DSF: (solid [(outer, holes)], alpha [AlphaPavementPatch])."""
    solid, alpha, _ = _dsf_pavement_layers_with_stats(
        text_path, pack_dir, pol_resolver=pol_resolver, alpha_cache=alpha_cache)
    return solid, alpha


def dsf_pavement(text_path, pack_dir, pol_resolver=None, alpha_cache=None):
    """Solid draped pavement polygons of one disassembled DSF, as [(outer, holes)]."""
    solid, _, _ = _dsf_pavement_layers_with_stats(
        text_path, pack_dir, pol_resolver=pol_resolver, alpha_cache=alpha_cache)
    return solid


def pack_pavement_layers(airports, tile_lat, tile_lon, dsftool_path, cache_dir,
                         xplane_dir=None, log=print):
    """Draped pavement from the DSFs of the airports' own packs covering the tile
    or its neighbours.  Returns (solid_polys, alpha_patches)."""
    import O4_Scenery_Packs as PACKS
    xp = xplane_dir or _infer_xplane_dir(airports)
    pol_resolver = _PolLibraryResolver(xp, tile_lat=tile_lat, tile_lon=tile_lon) if xp else None
    alpha_cache = {}
    solid_out, alpha_out, seen = [], [], set()
    for a in airports:
        if not a.pack_dir or a.pack_dir in seen:
            continue
        seen.add(a.pack_dir)
        nav = os.path.join(a.pack_dir, "Earth nav data")
        n_solid = n_alpha = n_skipped = 0
        for la in (tile_lat - 1, tile_lat, tile_lat + 1):
            for lo in (tile_lon - 1, tile_lon, tile_lon + 1):
                sub = f"{la - la % 10:+03d}{lo - lo % 10:+04d}"
                dsf = os.path.join(nav, sub, f"{la:+03d}{lo:+04d}.dsf")
                if not os.path.isfile(dsf):
                    continue
                try:
                    text = PACKS.ensure_cached_dsf_text(dsf, dsftool_path, cache_dir)
                    solid, alpha, skipped = _dsf_pavement_layers_with_stats(
                        text, a.pack_dir, pol_resolver=pol_resolver, alpha_cache=alpha_cache)
                except Exception as exc:            # unreadable DSF: keep the apt.dat pavement
                    log(f"[Grass] {a.pack}: DSF unreadable, skipped: {dsf}: {exc}")
                    continue
                solid_out.extend(solid)
                alpha_out.extend(alpha)
                n_solid += len(solid)
                n_alpha += len(alpha)
                n_skipped += skipped
        if n_solid or n_alpha or n_skipped:
            parts = []
            if n_solid:
                parts.append(f"{n_solid} solid")
            if n_alpha:
                parts.append(f"{n_alpha} alpha-masked")
            if n_skipped:
                parts.append(f"{n_skipped} transparent/unpaved skipped")
            log(f"[Grass] {a.pack}: draped pavement ({', '.join(parts)})")
    return solid_out, alpha_out


def pack_pavement(airports, tile_lat, tile_lon, dsftool_path, cache_dir,
                  xplane_dir=None, log=print):
    """Solid draped pavement from the DSFs of the airports' own packs."""
    solid, _ = pack_pavement_layers(
        airports, tile_lat, tile_lon, dsftool_path, cache_dir,
        xplane_dir=xplane_dir, log=log)
    return solid
