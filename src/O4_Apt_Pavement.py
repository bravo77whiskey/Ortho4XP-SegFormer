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
_CACHE_VERSION = 4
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
# Draped polygons that are pavement, or painted on it, by their .pol path or,
# for a pack's own .pol, its texture name.
PAVEMENT_POL_RE = re.compile(r"pavement|asphalt|concrete|tarmac|apron|taxiway|runway|"
                             r"lib/airport/(markings|lines)/", re.I)

Airport = namedtuple("Airport", "icao pack pavement boundaries lat lon reach_m pack_dir runways")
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
                in_pavement = True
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


def _pol_is_pavement(pol_def, pack_dir):
    """True for a draped polygon that is pavement or painted on it."""
    path = pol_def.replace("\\", "/")
    if not path.lower().endswith(".pol"):
        return False
    if PAVEMENT_POL_RE.search(path):
        return True
    local = os.path.join(pack_dir, path)
    if not os.path.isfile(local):
        return False                                # a library .pol by another name
    try:
        with open(local, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.split(None, 1)
                if parts and parts[0] in ("TEXTURE", "TEXTURE_NOWRAP") and len(parts) > 1:
                    return bool(PAVEMENT_POL_RE.search(parts[1]))
    except OSError:
        pass
    return False


def dsf_pavement(text_path, pack_dir):
    """Draped pavement polygons of one disassembled DSF, as [(outer, holes)]."""
    defs, out = [], []
    keep, windings, ring = False, [], None
    with open(text_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("POLYGON_POINT "):
                if keep and ring is not None:
                    parts = line.split()
                    ring.append((float(parts[1]), float(parts[2])))
            elif line.startswith("BEGIN_WINDING"):
                ring = [] if keep else None
            elif line.startswith("END_WINDING"):
                if keep and ring and len(ring) >= 3:
                    windings.append(ring)
                ring = None
            elif line.startswith("BEGIN_POLYGON "):
                keep = defs[int(line.split()[1])] if int(line.split()[1]) < len(defs) else False
                windings = []
            elif line.startswith("END_POLYGON"):
                if keep and windings:
                    out.append((windings[0], windings[1:]))
                keep, windings = False, []
            elif line.startswith("POLYGON_DEF "):
                defs.append(_pol_is_pavement(line.split(" ", 1)[1].strip(), pack_dir))
    return out


def pack_pavement(airports, tile_lat, tile_lon, dsftool_path, cache_dir, log=print):
    """Draped pavement from the DSFs of the airports' own packs that cover the
    tile or its neighbours (an airport near the edge reaches across)."""
    import O4_Scenery_Packs as PACKS
    out, seen = [], set()
    for a in airports:
        if not a.pack_dir or a.pack_dir in seen:
            continue
        seen.add(a.pack_dir)
        nav = os.path.join(a.pack_dir, "Earth nav data")
        found = 0
        for la in (tile_lat - 1, tile_lat, tile_lat + 1):
            for lo in (tile_lon - 1, tile_lon, tile_lon + 1):
                sub = f"{la - la % 10:+03d}{lo - lo % 10:+04d}"
                dsf = os.path.join(nav, sub, f"{la:+03d}{lo:+04d}.dsf")
                if not os.path.isfile(dsf):
                    continue
                try:
                    text = PACKS.ensure_cached_dsf_text(dsf, dsftool_path, cache_dir)
                    polys = dsf_pavement(text, a.pack_dir)
                except Exception as exc:            # unreadable DSF: keep the apt.dat pavement
                    log(f"[Grass] {a.pack}: DSF unreadable, skipped: {dsf}: {exc}")
                    continue
                out.extend(polys)
                found += len(polys)
        if found:
            log(f"[Grass] {a.pack}: {found} draped pavement polygons")
    return out
