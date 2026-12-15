"""
O4_Vegetation_Overlay.py — Per-DDS vegetation DSF overlay from SegFormer inference.

Reuses the inference cache written by the building overlay.

Pipeline
--------
1. Discover ZL16 DDS files in tex_dir
2. Load cached SegFormer veg_map per DDS at native resolution (~2.4 m/px at ZL16)
3. SegFormer tree detection, and at ZL18+ also canopy trees. With
   veg_texture_tree_check on (default off), ZL16 and up instead use the
   texture tree check (O4_Veg_Lowzoom: green, leafy-looking pixels of the
   ortho) plus SegFormer forest
4. Other zooms: morphological close → open (kernel sizes in metres)
5. Vectorise (OpenCV contours) → Douglas-Peucker → lat/lon polygons
6. Per polygon: shape ratio → area-fill | treeline
7. Leaf-type map zones (O4_Leaf_Type) split each tree mask into broad /
   conifer / mixed; pixel fill fraction → simHeaven .for path + density
8. Write DSF text, compile with DSFTool

Usage:
    python src/scripts/generate_veg_overlay.py <tex_dir> <lat> <lon> [options]

Options:
    --cache-dir DIR   Inference cache (default: <o4xp_root>/Overlay_cache/<tile>)
    --close-m  M      Morphological close radius in metres (default 10)
    --open-m   M      Morphological open  radius in metres (default 3)
    --min-area M2     Minimum polygon area in m² (default 50)
    --simplify M      Douglas-Peucker tolerance in metres (default 3)
    --density  D      Override DSF density for all polygons (0.0–1.0)
    --no-viz          Skip overview image

Example:
    python src/scripts/generate_veg_overlay.py \\
        "dist/Ortho4XP/Tiles/zOrtho4XP_+36+101/textures" 36 101 \\
        --cache-dir "cache_zl16_36_101"
"""

from O4_Overlay_Logging import verbose_print, with_verbose_logging
import os, argparse, warnings, time, math, json
warnings.filterwarnings('ignore')

import hashlib
import numpy as np
import cv2
from math import pi, atan, exp
from PIL import Image

import O4_Forest_Assets as FOREST_ASSETS
import O4_Climate_Regions as CLIMATE_REGIONS
import O4_Leaf_Type as LEAF_TYPE
import O4_Bounds_Index as BBOX
import O4_Persistent_Cache as PCACHE
import O4_Progress as PROG
import O4_Landcover_Inference as SEGFORMER
import O4_Veg_Density as DENSITY
import O4_Forest_Stands as STANDS
import O4_Veg_Lowzoom as LOWZOOM
import O4_Veg_Woody_Texture as WOODY
import O4_Wild_Plants as WILD
import O4_Canopy_Height as CANOPY
import O4_Forest_Spacing as FOREST_SPACING
import O4_Tree_Sizes as TREE_SIZES
import O4_Forest_Heights as FOREST_HEIGHTS
import O4_Height_Relief as HRELIEF
import O4_Approach_Heights as APPROACH
import O4_Apt_Pavement as APT
import O4_Texture_Selection as TEXSEL
from O4_Building_Overlay import (
    _load_simheaven_building_exclusions,
    _load_simheaven_network as _load_simheaven_network_typed,
    _load_mesh_water_index,
    _mesh_file_for_tile,
    _mesh_water_signature,
    _prepare_simheaven_objects,
    _rasterize_mesh_water_mask,
    _rasterize_simheaven_objects,
    _simheaven_objects_for_bounds,
    covered_rects_to_px,
    mask_covered_regions,
    overlay_temp_dir,
)
from O4_Scenery_Packs import (
    AIRPORT_PACK_MAX_DSFS,
    ensure_cached_dsf_text,
    find_active_custom_scenery_dsfs,
    find_simheaven_forest_dsfs,
    find_simheaven_network_dsfs,
    is_airport_scenery_pack as _is_airport_scenery_pack,
    read_dsf_binary_properties as _read_dsf_binary_properties,
    read_dsf_text_properties as _read_dsf_text_properties,
)
from O4_Region_Boundaries import asset_region_for_latlon

# ── Defaults (all spatial params in metres) ───────────────────────────────────
CLOSE_M       = 10.0   # close kernel radius — fill gaps within a patch
OPEN_M        = 3.0    # open  kernel radius — remove sub-pixel noise
MIN_AREA_M2   = 50.0   # minimum polygon area (~7×7 m)
SIMPLIFY_M    = 3.0    # Douglas-Peucker tolerance
TREELINE_RATIO= 5.0    # perimeter² / (4π × area) ≥ this → candidate treeline
# X-Plane plants a treeline polygon (+256) only along its outline, so a band
# wider than about a crown either side shows two rows and an empty middle
# (RCKH, 2026-10-18: 20-30 m bands as rings of trees). Shrubs are narrower.
TREELINE_MAX_WIDTH_M = 12.0  # max inscribed width — wider cores stay filled forest
SHRUB_TREELINE_MAX_WIDTH_M = 6.0
# Shrub planting rule: 2 = shrubs took the tree density rules (2026-11-15);
# 3 = back to full-forest density on the close shrub grid (2026-11-22).
SHRUB_RULE_VERSION = 3
TREELINE_MIN_ASPECT  = 3.0   # min length/width — compact patches stay filled forest
MAX_RING_PTS  = 8000   # hard vertex cap per DSF winding
MAX_POLYGON_WINDINGS = 255   # DSFTool: "too many intervals in polygon" above this
MAX_POLYGON_POINTS = 65535   # DSFTool: "Could not sink polygon point" above this
EXCL_BUFFER_M = 5.0    # dilation buffer around SegFormer buildings/roads before exclusion

# Per-type road exclusion half-widths in metres (one side from centre).
# These represent road surface + verge/shoulder so trees don't overlap tarmac.
ROAD_EXCL_HALF_WIDTH_M = {
    'motorway':       18, 'motorway_link':  10,
    'trunk':          14, 'trunk_link':      8,
    'primary':        10, 'primary_link':    6,
    'secondary':       8, 'secondary_link':  5,
    'tertiary':        6, 'tertiary_link':   4,
    'residential':     5, 'living_street':   4,
    'service':         4, 'unclassified':    5, 'road': 5,
    'network':         8,   # simHeaven full street network
    'rail':            7, 'light_rail':       5,
    'subway':          5, 'tram':             4,
    'narrow_gauge':    4, 'monorail':         4,
}
_ROAD_DEFAULT_HALF_M = 5   # fallback for unrecognised highway types

RESIDENTIAL_HIGHWAY_TYPES = {
    'living_street',
    'residential',
    'service',
    'unclassified',
}
RESIDENTIAL_FALLBACK_BUFFER_M = 45.0
RESIDENTIAL_FALLBACK_BUFFER_PX_MIN = 16
TREE_ROW_WIDTH_M = 8.0
CONTEXT_RING_M = 18.0

# Exclusion half-widths for typed simHeaven network segments (road.net subtype
# → OSM class, see O4_Building_Overlay._XP_ROAD_SUBTYPE_RANGES): the carriageway
# X-Plane draws plus about a metre, so kerbside street trees survive. Untyped
# 'network' segments are simHeaven's powerlines and cableways.
SIMHEAVEN_ROAD_HALF_WIDTH_M = {
    'motorway': 13, 'trunk': 10, 'motorway_link': 6,
    'primary': 8, 'secondary': 6, 'residential': 4, 'service': 3,
    'rail': 4, 'network': 3,
}

# Small canopy blobs become point-mode forests: X-Plane's forests plant on a
# SPACING grid (12 m for lib/g8), so a blob under a few grid cells usually gets
# no tree at all. Instead one tree goes on each crown, picked greedily from the
# deepest canopy pixel outwards, at least POINT_TREE_SPACING_M apart.
POINT_TREE_MAX_AREA_M2 = 600.0
POINT_TREE_SPACING_M = 8.0
# Shorter trees have narrower crowns (X-Plane's tree meshes: crown ~0.8 x
# height), so where the trees' height is measured or capped they stand
# closer: POINT_TREE_CROWN_RATIO x height, down to POINT_TREE_MIN_SPACING_M.
POINT_TREE_CROWN_RATIO = 0.8
POINT_TREE_MIN_SPACING_M = 4.0


def _point_tree_spacing(height_m):
    """Distance between single trees about ``height_m`` tall (None: unknown)."""
    if height_m is None:
        return POINT_TREE_SPACING_M
    return float(min(POINT_TREE_SPACING_M,
                     max(POINT_TREE_MIN_SPACING_M, POINT_TREE_CROWN_RATIO * height_m)))
POINT_TREE_MIN_DEPTH_M = 1.5
POINT_MODE = 512
LINE_MODE = 256


def _veg_flag(name, default=True):
    """Vegetation experiment switches: ``default`` unless the env var says on/off."""
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _texture_density_enabled():
    """O4_VEG_TEXTURE_DENSITY=0: forests keep the fixed density of their type."""
    return _veg_flag("O4_VEG_TEXTURE_DENSITY")


def _road_widths_enabled():
    """O4_VEG_ROAD_WIDTHS=0: every simHeaven segment excludes a flat 16 m."""
    return _veg_flag("O4_VEG_ROAD_WIDTHS")


def _road_width_scale():
    """O4_VEG_ROAD_WIDTH_SCALE: multiplies every road clearance.

    Default 0: roads remove no canopy, so street trees and canopy over the
    carriageway are planted (user choice after the 2026-10-07 review). 1 uses
    the road-type widths in SIMHEAVEN_ROAD_HALF_WIDTH_M / ROAD_EXCL_HALF_WIDTH_M.
    """
    try:
        return max(0.0, float(os.environ.get("O4_VEG_ROAD_WIDTH_SCALE", "0")))
    except ValueError:
        return 0.0


def _road_clip_enabled():
    """O4_VEG_ROAD_CLIP=0: clamp road points to the texture edge (old bug)."""
    return _veg_flag("O4_VEG_ROAD_CLIP")


def _point_trees_enabled():
    """O4_VEG_POINT_TREES=0: small canopy blobs stay area-fill forests."""
    return _veg_flag("O4_VEG_POINT_TREES")


# On canopy textures each single (point-mode) tree is planted as one of
# X-Plane's sized single-species trees (O4_Tree_Sizes), sized to the tallest
# canopy height within CROWN_RADIUS_M of its crown centre, plus
# CROWN_HEIGHT_OFFSET_M: against 2019 Brandenburg LiDAR (3,600 crowns in two
# garden suburbs) the canopy network reads single crowns ~2 m low, most on
# the smallest patches, where its output blurs the crown into the ground.
CROWN_RADIUS_M = 3.0
CROWN_HEIGHT_OFFSET_M = 1.5


# Around ZHHH (2026-10-17) the shorter forests read as thin and short from a
# distance, then full-height trees popped in near the camera: the copies
# scaled the billboards but not the 3-d meshes (O4_Forest_Heights v1), and
# kept a 13 m understory. With the meshes scaled too, both are on again.
def _tree_sizes_enabled():
    """O4_VEG_TREE_SIZES=0: single trees keep the forest instead of sizes from canopy height."""
    return _veg_flag("O4_VEG_TREE_SIZES")


# Forest polygons on canopy textures take a copy of their climate forest with
# shorter canopy trees (O4_Forest_Heights) where the canopy is well under the
# forest's own height. One forest outline often holds young and old stands,
# so the canopy is first split into height zones: crown-top height (max within
# CROWN_RADIUS_M) averaged over the canopy with a FOREST_ZONE_SIGMA_M Gaussian,
# cut at FOREST_ZONE_EDGES_M (midway between the copies' heights, and at the
# smallest tree X-Plane has); zone patches under FOREST_ZONE_MIN_M2 join the
# zone around them. Each zone's polygons take the copy (or the original)
# nearest to their median smoothed height, or under that smallest tree
# (TREE_SIZES.MIN_TREE_ASSET_M) the shrubs nearest to it.
# Against 2019 Brandenburg LiDAR this cut the forest height error from 5.5 to
# 3.8 m in a garden suburb and from 13-16 m to 4-6 m in EDDB's hedges and
# belts, with no change in a suburb of tall old forest.
FOREST_ZONE_SIGMA_M = 20.0
FOREST_ZONE_EDGES_M = (TREE_SIZES.MIN_TREE_ASSET_M, 7.5, 10.5, 13.5, 16.5, 20.0)
FOREST_ZONE_MIN_M2 = 2000.0


def _forest_heights_enabled():
    """O4_VEG_FOREST_HEIGHTS=0: forests keep their full height instead of copies from canopy height."""
    return _veg_flag("O4_VEG_FOREST_HEIGHTS")


def _summer_leaves_enabled():
    """O4_VEG_SUMMER_LEAVES=0: forests are X-Plane's own files, whose summer blends toward
    autumn colours as the season goes on, instead of their summer-leaves copies
    (FOREST_HEIGHTS.SUMMER_KIND)."""
    return _veg_flag("O4_VEG_SUMMER_LEAVES")


# Forest edge thickets: X-Plane's forests are tall trees with bare trunks on
# a 9-20 m grid and a sparse understory that fades out within 2-5 km, so from
# the oblique views of flight a forest edge shows a row of bare trunks over
# the photo's canopy. A real edge has a mantle of shrubs and young trees.
# Every area forest gets one: a band about FOREST_EDGE_WIDTH_M wide inside
# its open edges (not along texture edges or where another of our forest
# polygons carries on), its width varying by +-FOREST_EDGE_WIDTH_SPREAD over
# about FOREST_EDGE_NOISE_M, planted with the edge thicket copy of the
# polygon's forest (O4_Forest_Heights.mantle_trees: its own species as young
# trees and shrubs, at MANTLE_SHARE of its height) on top of the
# forest's own trees, which stay as they are. Bands under FOREST_EDGE_MIN_M2
# are left out. Bands are simplified by FOREST_EDGE_SIMPLIFY_RATIO of their
# narrowest width, between FOREST_EDGE_SIMPLIFY_PX and the forest's own
# simplification (szx_e ZL16, 2026-11-09: 0.6 px -> 1 px kept the band area
# within 1 % and cut its points from 133k to 84k).
# The thicket copies plant on a MANTLE_SPACING_M grid; next to a forest whose
# trees stand far apart (X-Plane's 12 m default at ZL16) that is ten times
# the forest's plants per hectare, so the band's DSF density thins it to a
# spacing of FOREST_EDGE_SPACING_RATIO x the forest's own, at most
# FOREST_EDGE_MAX_SPACING_M (measured 2026-11-09 on szx_e: +65 % plants
# at full density). Thinning drops random cells, which also breaks the band up.
FOREST_EDGE_WIDTH_M = 6.0
FOREST_EDGE_WIDTH_SPREAD = 0.5
FOREST_EDGE_NOISE_M = 40.0
FOREST_EDGE_MIN_M2 = 30.0
FOREST_EDGE_SIMPLIFY_PX = 0.6
FOREST_EDGE_SIMPLIFY_RATIO = 0.8
FOREST_EDGE_SPACING_RATIO = 0.5
FOREST_EDGE_MAX_SPACING_M = 6.0
FOREST_EDGE_VERSION = 4
# Inset (opt-in): X-Plane plants trunks up to a forest polygon's edge, so its
# full-size crowns (a 6-8 m radius on 15-25 m trees) hang out over the road
# or field beyond the photo's canopy edge, which reads wrong from above.
# With FOREST_EDGE_INSET_M > 0 the forest's own trees stand that far in from
# open ground and the thicket (at least as wide) fills the strip, so the 3-d
# canopy edge sits nearer the photo's and the edge steps down to it from the
# side. Strips narrower than twice the inset keep their trees.
FOREST_EDGE_INSET_M = 0.0


def _merge_rare_copies_enabled():
    """O4_VEG_MERGE_RARE_COPIES=0: every leaf colour and thicket height a tile
    plants keeps its own forest copy (FOREST_HEIGHTS.merge_rare_copies)."""
    return _veg_flag("O4_VEG_MERGE_RARE_COPIES")


def _polygon_weight(dsf_den, ring, lat):
    """How much a tree polygon plants, for comparing copies of one forest:
    area (m2) x density, or a crown cell per point of a point-mode polygon."""
    if dsf_den >= POINT_MODE:
        return len(ring) * POINT_TREE_SPACING_M ** 2
    if len(ring) < 3:
        return 0.0
    kx = 111320.0 * math.cos(math.radians(lat))
    ky = 110574.0

    def area(r):
        a = 0.0
        for (x0, y0), (x1, y1) in zip(r, list(r[1:]) + [r[0]]):
            a += x0 * y1 - x1 * y0
        return abs(a) / 2 * kx * ky

    total = area(ring) - sum(area(h) for h in getattr(ring, "holes", ()))
    return max(0.0, total) * (dsf_den % LINE_MODE) / 255.0


def _merge_rare_copies(polygons, lat):
    """``polygons`` with rare forest copies moved to a close one the tile keeps
    (FOREST_HEIGHTS.merge_rare_copies), and the moves made."""
    weights = {}
    for fpath, dsf_den, ring in polygons:
        if fpath.startswith(FOREST_HEIGHTS.VIRTUAL_PREFIX):
            weights[fpath] = weights.get(fpath, 0.0) + _polygon_weight(dsf_den, ring, lat)
    moves = FOREST_HEIGHTS.merge_rare_copies(weights)
    if not moves:
        return polygons, moves
    return [(moves.get(p, p), d, r) for p, d, r in polygons], moves


def _forest_edges_enabled():
    """O4_VEG_FOREST_EDGES=0: no edge thickets; forest edges are the forest's own trees."""
    return _veg_flag("O4_VEG_FOREST_EDGES")


def _forest_edge_width_m():
    """Mean thicket width, metres; O4_VEG_FOREST_EDGE_M overrides."""
    return _env_cells("O4_VEG_FOREST_EDGE_M", FOREST_EDGE_WIDTH_M) or FOREST_EDGE_WIDTH_M


def _forest_edge_inset_m():
    """Tall trees kept this far in from open forest edges, metres (0 = up to the edge);
    O4_VEG_FOREST_EDGE_INSET_M overrides."""
    return _env_cells("O4_VEG_FOREST_EDGE_INSET_M", FOREST_EDGE_INSET_M)


def _forest_edge_sig():
    """Polygon cache-key part for the edge thickets."""
    return (
        _forest_edges_enabled(), _forest_edge_width_m(), _forest_edge_inset_m(),
        FOREST_EDGE_WIDTH_SPREAD,
        FOREST_EDGE_NOISE_M, FOREST_EDGE_MIN_M2, FOREST_EDGE_SIMPLIFY_PX,
        FOREST_EDGE_SIMPLIFY_RATIO, FOREST_EDGE_SPACING_RATIO, FOREST_EDGE_MAX_SPACING_M,
        FOREST_EDGE_VERSION, FOREST_HEIGHTS.MANTLE_LEVELS_M, FOREST_HEIGHTS.MANTLE_SHARE,
        FOREST_HEIGHTS.MANTLE_SPACING_M,
    )


def _edge_density(forest_spacing_m, density_override=None):
    """DSF density (0-255) of a thicket band next to a forest whose trees stand
    ``forest_spacing_m`` apart (None: unknown, full density)."""
    full = 1.0 if density_override is None else float(density_override)
    if forest_spacing_m:
        grid = FOREST_HEIGHTS.MANTLE_SPACING_M
        target = min(FOREST_EDGE_MAX_SPACING_M,
                     max(grid, FOREST_EDGE_SPACING_RATIO * float(forest_spacing_m)))
        full *= (grid / target) ** 2
    return max(1, min(255, int(round(full * 255))))


def _edge_width_map(shape, m_per_px, seed):
    """Thicket width per pixel, metres: the mean width varying smoothly by
    +-FOREST_EDGE_WIDTH_SPREAD over about FOREST_EDGE_NOISE_M."""
    h, w = shape
    cell_px = max(1.0, FOREST_EDGE_NOISE_M / max(m_per_px, 1e-6))
    gh = max(2, int(math.ceil(h / cell_px)) + 1)
    gw = max(2, int(math.ceil(w / cell_px)) + 1)
    grid = np.random.default_rng(seed).random((gh, gw)).astype(np.float32)
    noise = np.clip(cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
    spread = FOREST_EDGE_WIDTH_SPREAD
    return (_forest_edge_width_m() * (1.0 - spread + 2.0 * spread * noise)).astype(np.float32)


def _mask_rings(mask, x0, y0, min_px, eps, img_w, img_h, lat_n, lat_s, lon_w, lon_e):
    """The parts of a crop ``mask`` (crop origin x0, y0 in the texture) at least ``min_px``
    big, as HoledRings in (lon, lat), simplified by ``eps`` pixels."""
    cnts, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    holes_of = {}
    for i, (_n, _p, _c, parent) in enumerate(hier[0]):
        if parent >= 0:
            holes_of.setdefault(parent, []).append(i)
    shift = np.array([[[x0, y0]]], dtype=np.int32)

    def _ll(c):
        c_s = cv2.approxPolyDP(c, eps, closed=True) if eps > 0 else c
        if len(c_s) < 3:
            return None
        ring = _contour_to_latlon(c_s + shift.astype(c_s.dtype),
                                  img_w, img_h, lat_n, lat_s, lon_w, lon_e)
        return ring if len(ring) >= 4 else None

    rings = []
    for i, c in enumerate(cnts):
        if hier[0][i][3] >= 0 or cv2.contourArea(c) < min_px:
            continue
        ring = _ll(c)
        if ring is None:
            continue
        outer_sign = _signed_area(ring[:-1]) >= 0
        holes = []
        for j in holes_of.get(i, ()):
            if cv2.contourArea(cnts[j]) < 1.0:
                continue
            hr = _ll(cnts[j])
            if hr is None:
                continue
            if (_signed_area(hr[:-1]) >= 0) == outer_sign:
                hr = hr[::-1]
            holes.append(hr)
        rings.append(HoledRing(ring, holes) if holes else ring)
    return rings


_DISK_DIST_THRESHOLD_PX = 12


def _dilate_disk(mask_u8, radius_px):
    """Binary disk dilation: O(HW) via L2 distanceTransform for large radii."""
    r = int(radius_px)
    if r <= 0:
        return mask_u8
    if not mask_u8.any():
        return np.zeros_like(mask_u8)
    if r < _DISK_DIST_THRESHOLD_PX:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.dilate(mask_u8, k)
    dist = cv2.distanceTransform((mask_u8 == 0).astype(np.uint8), cv2.DIST_L2, 5)
    return (dist <= float(r)).astype(np.uint8)


def _erode_disk(mask_u8, radius_px):
    """Binary disk erosion: O(HW) via L2 distanceTransform for large radii."""
    r = int(radius_px)
    if r <= 0:
        return mask_u8
    if not mask_u8.any():
        return np.zeros_like(mask_u8)
    if r < _DISK_DIST_THRESHOLD_PX:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.erode(mask_u8, k)
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    return (dist > float(r)).astype(np.uint8)


def _close_disk(mask_u8, radius_px):
    r = int(radius_px)
    if r <= 0 or not mask_u8.any():
        return mask_u8
    if r < _DISK_DIST_THRESHOLD_PX:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k)
    return _erode_disk(_dilate_disk(mask_u8, r), r)


def _open_disk(mask_u8, radius_px):
    r = int(radius_px)
    if r <= 0 or not mask_u8.any():
        return mask_u8
    if r < _DISK_DIST_THRESHOLD_PX:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k)
    return _dilate_disk(_erode_disk(mask_u8, r), r)


def _edge_band_rings(cnt, hole_cnts, extent, width_m, m_per_px, img_w, img_h,
                     lat_n, lat_s, lon_w, lon_e, inset_m=0.0, core_simplify_px=1.0,
                     core_min_m2=0.0, extent_dist_m=None, width_max_m=None):
    """The thicket band along the open edges of one forest polygon (outline ``cnt``,
    kept clearings ``hole_cnts``, pixel contours), as HoledRings in (lon, lat).

    Open is ground that is neither this polygon nor ``extent`` (all planted
    forest of the texture); beyond the texture edge counts as forest. A pixel
    of the polygon is in the band within ``width_m`` (per pixel) of open ground.

    Returns (band rings, core rings): with ``inset_m`` the core is the polygon
    without its outer ``inset_m`` along open ground (pieces under
    ``core_min_m2`` left out), the band then at least that wide; the core is
    None without an inset, when nothing borders open ground, or when nothing
    of the polygon is left (a strip narrower than twice the inset).
    """
    x, y, w, h = cv2.boundingRect(cnt)
    reach = max(float(width_m.max()) if width_max_m is None else float(width_max_m), inset_m)
    pad = int(math.ceil(reach / max(m_per_px, 1e-6))) + 2
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img_w, x + w + pad), min(img_h, y + h + pad)
    offset = np.array([[[x0, y0]]], dtype=cnt.dtype)
    poly = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.drawContours(poly, [cnt - offset], -1, 1, -1)
    cleared = np.zeros_like(poly)
    if hole_cnts:
        cv2.drawContours(cleared, [hc - offset.astype(hc.dtype) for hc in hole_cnts], -1, 1, -1)
    inside = (poly > 0) & (cleared == 0)
    ext_roi = extent[y0:y1, x0:x1]
    open_ground = ~inside & ((cleared > 0) | ~ext_roi)
    if not open_ground.any():
        return [], None
    # Reuse the texture-wide distance transform whenever open_ground matches
    # ~extent in this ROI (always true when no kept hole overlaps another forest
    # zone and inside is a subset of extent).
    if (extent_dist_m is not None
            and not ((cleared > 0) & ext_roi).any()
            and not (inside & ~ext_roi).any()):
        dist_m = extent_dist_m[y0:y1, x0:x1]
    else:
        # Distance to the nearest open pixel (the crop's own edge is not open).
        dist_m = cv2.distanceTransform((~open_ground).astype(np.uint8), cv2.DIST_L2, 5) * m_per_px
    width = width_m[y0:y1, x0:x1]
    if inset_m > 0:
        width = np.maximum(width, inset_m)
    band = inside & (dist_m <= width)
    if not band.any():
        return [], None
    geo = (img_w, img_h, lat_n, lat_s, lon_w, lon_e)
    narrowest_px = max(float(width.min()), 0.0) / max(m_per_px, 1e-6)
    eps = min(max(FOREST_EDGE_SIMPLIFY_PX, core_simplify_px),
              max(FOREST_EDGE_SIMPLIFY_PX, FOREST_EDGE_SIMPLIFY_RATIO * narrowest_px))
    bands = _mask_rings(band, x0, y0, FOREST_EDGE_MIN_M2 / (m_per_px * m_per_px), eps, *geo)
    core = None
    if inset_m > 0:
        core_mask = inside & (dist_m > inset_m)
        if core_mask.any():
            core = _mask_rings(core_mask, x0, y0, max(1.0, core_min_m2 / (m_per_px * m_per_px)),
                               core_simplify_px, *geo) or None
    return bands, core


# Forest stands (O4_Forest_Stands): the canopy is cut into irregular stands
# about FOREST_STAND_M across and each stand is measured on its own, instead
# of the 20 m Gaussian zones above, which planted a broad forest whose height
# drifted inside one 3 m zone at one height from edge to edge. Same-height
# patches under FOREST_STAND_MIN_M2 join the patch around them (review set
# 2026-11-05: without it, unmeasured canopy that a few measured trees used to
# pull down to their height went full height; at 2000 m2, as for the zones,
# one ZL19 park became a single bigger height polygon than before stands).
FOREST_STAND_M = STANDS.STAND_M
FOREST_STAND_MIN_M2 = 600.0


def _forest_stands_enabled():
    """O4_VEG_FOREST_STANDS=0: forest heights from the smoothed zones instead of stands."""
    return _veg_flag("O4_VEG_FOREST_STANDS")


def _forest_stand_params():
    """(stand size m, shape, smallest same-height patch m2); O4_VEG_FOREST_STAND_M /
    O4_VEG_FOREST_STAND_SHAPE / O4_VEG_FOREST_STAND_MIN_M2 override."""
    size = _env_cells("O4_VEG_FOREST_STAND_M", FOREST_STAND_M) or FOREST_STAND_M
    shape = os.environ.get("O4_VEG_FOREST_STAND_SHAPE", "").strip().lower()
    if shape not in STANDS.SHAPES:
        shape = STANDS.SHAPES[0]
    return size, shape, _env_cells("O4_VEG_FOREST_STAND_MIN_M2", FOREST_STAND_MIN_M2)


# Outside airport boundaries the trees come from SegFormer, and where the
# canopy network reads them flat (under CANOPY_MIN_TREE_H_M) it has not seen
# them at all as often as they are really low: planting them as shrubs turned
# whole SegFormer forests beyond the fence into 1-3 m bushes (review set,
# 2026-10-19: every forest of the Wenzhou ZL18 texture). Their height counts
# as unknown there, so they keep the full-height forest; measured canopy
# around them still sizes them. Unknown where less than this share of the
# canopy around (FOREST_ZONE_SIGMA_M) is measured.
FOREST_MEASURED_MIN_SHARE = 0.1


def _forest_height_map(canopy_height, tree_mask, m_per_px, flat_unknown=None, tops=None):
    """Smoothed crown-top height over the canopy (metres, mask-sized).

    Canopy the network reads as flat counts as low (inside airports that is
    scrub and bushes the canopy network itself kept), except where
    ``flat_unknown`` is set: there it is not measured, and the height is NaN
    (unknown) where little measured canopy is around.
    """
    if tops is None:
        r = max(1, int(round(CROWN_RADIUS_M / m_per_px)))
        tops = cv2.dilate(canopy_height, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    on = tree_mask > 0
    if flat_unknown is not None:
        on &= ~(flat_unknown & (tops < CANOPY_MIN_TREE_H_M))
    m = on.astype(np.float32)
    h, w = m.shape
    # The blur runs on a grid ~1/8 sigma per cell: same result, not 30 s a texture.
    k = max(1, int(FOREST_ZONE_SIGMA_M / m_per_px / 8))
    size = (max(1, w // k), max(1, h // k))
    sigma = FOREST_ZONE_SIGMA_M / (m_per_px * w / size[0])
    num = cv2.GaussianBlur(cv2.resize(tops * m, size, interpolation=cv2.INTER_AREA), (0, 0), sigma)
    den = cv2.GaussianBlur(cv2.resize(m, size, interpolation=cv2.INTER_AREA), (0, 0), sigma)
    out = cv2.resize(num / np.maximum(den, 1e-3), (w, h), interpolation=cv2.INTER_LINEAR)
    if flat_unknown is not None:
        canopy = cv2.GaussianBlur(cv2.resize((tree_mask > 0).astype(np.float32), size,
                                             interpolation=cv2.INTER_AREA), (0, 0), sigma)
        share = cv2.resize(den / np.maximum(canopy, 1e-3), (w, h), interpolation=cv2.INTER_LINEAR)
        out[share < FOREST_MEASURED_MIN_SHARE] = np.nan
    return out


def _forest_stand_height_map(canopy_height, tree_mask, m_per_px, flat_unknown=None, seed=0):
    """Like _forest_height_map, but each stand's median crown-top height
    (O4_Forest_Stands); stands with too little measured canopy take the
    smoothed map's height (NaN where that doesn't know either)."""
    r = max(1, int(round(CROWN_RADIUS_M / m_per_px)))
    tops = cv2.dilate(canopy_height, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    on = tree_mask > 0
    measured = on.copy()
    if flat_unknown is not None:
        measured &= ~(flat_unknown & (tops < CANOPY_MIN_TREE_H_M))
    size, shape, _min_m2 = _forest_stand_params()
    heights, _labels = STANDS.stand_height_map(
        tops, on, measured, m_per_px,
        FOREST_MEASURED_MIN_SHARE if flat_unknown is not None else 0.0,
        stand_m=size, shape=shape, seed=seed)
    if flat_unknown is not None:
        # A stand with too little measured canopy for a height of its own: its
        # measured trees keep the local estimate of the smoothed map, as
        # before stands (else a clump of low trees in an unmeasured stand
        # would go full height).
        gap = np.isnan(heights) & on
        if gap.any():
            local = _forest_height_map(canopy_height, tree_mask, m_per_px, flat_unknown, tops=tops)
            heights[gap] = local[gap]
    return heights


def _forest_height_zones(height_map, tree_mask, m_per_px, min_m2=None):
    """Zone index per canopy pixel, 0 elsewhere: 1..len(FOREST_ZONE_EDGES_M)+1 by
    height, one more for canopy whose height is unknown (NaN)."""
    unknown = np.isnan(height_map)
    zone_of = np.digitize(np.where(unknown, 0.0, height_map), FOREST_ZONE_EDGES_M) + 1
    zone_of[unknown] = len(FOREST_ZONE_EDGES_M) + 2
    zones = np.where(tree_mask > 0, zone_of, 0).astype(np.uint8)
    return _merge_small_zones(zones, m_per_px, min_m2)


def _merge_small_zones(zones, m_per_px, min_m2=None):
    """Zones under min_m2 (FOREST_ZONE_MIN_M2) join the nearest bigger zone."""
    min_px = (FOREST_ZONE_MIN_M2 if min_m2 is None else min_m2) / (m_per_px * m_per_px)
    small = np.zeros(zones.shape, bool)
    counts = np.bincount(zones.ravel())
    for z in np.nonzero(counts[1:])[0] + 1:
        n, lab, st, _ = cv2.connectedComponentsWithStats((zones == z).astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        is_tiny = st[:, cv2.CC_STAT_AREA] < min_px
        is_tiny[0] = False
        if is_tiny.any():
            small |= is_tiny[lab]
    keep = (zones > 0) & ~small
    if small.any() and keep.any():
        # Each small patch pixel takes the zone of the nearest kept canopy pixel.
        _d, near = cv2.distanceTransformWithLabels(
            (~keep).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        zones[small] = zones[keep][near[small] - 1]
    return zones


def _polygon_forest_height(height_map, mask, prepared):
    """Median smoothed height over the polygon's measured canopy pixels, or None."""
    x, y, w, h = prepared['x'], prepared['y'], prepared['w'], prepared['h']
    sel = prepared['fill'].astype(bool) & (mask[y:y + h, x:x + w] > 0)
    values = height_map[y:y + h, x:x + w][sel]
    values = values[~np.isnan(values)]
    if not values.size:
        return None
    return float(np.median(values))


# Approach paths (O4_Approach_Heights): under a runway's approach surface no
# tree may reach the surface. Forests there take a copy of their forest with
# every taller tree cut down to the cap level (O4_Forest_Heights), single
# trees a size that fits. Under TREE_SIZES.SHRUB_CAP_M forests become shrubs
# of the size that fits, and vegetation under an even lower limit (the strip
# before the threshold) becomes TREE_SIZES.SHRUB_FLOOR_M shrubs.
def _approach_heights_enabled():
    """O4_VEG_APPROACH_HEIGHTS=0: trees under runway approaches keep their full height."""
    return _veg_flag("O4_VEG_APPROACH_HEIGHTS")


_NO_CAP = 255


def _cap_level_index(cap):
    """Per pixel: number of FOREST_HEIGHTS.CAP_LEVELS_M at or under its cap (caps under
    TREE_SIZES.SHRUB_FLOOR_M count as that), _NO_CAP where uncapped."""
    levels = np.asarray(FOREST_HEIGHTS.CAP_LEVELS_M, np.float32)
    capped = np.isfinite(cap)
    floor = np.maximum(np.where(capped, cap, 0.0), TREE_SIZES.SHRUB_FLOOR_M)
    idx = np.searchsorted(levels, floor + 1e-4, side='right')
    return np.where(capped, idx, _NO_CAP).astype(np.uint8)


def _process_tree_mask(mask, **kwargs):
    """_process_dds_mask for the tree class, split into forest height zones when it
    has heights and into approach cap levels where runway approaches limit them;
    with ``summer_leaves`` (the forest copies) every forest takes its summer-leaves copy."""
    summer = kwargs.pop('summer_leaves', None)
    polys = _process_tree_zones(mask, **kwargs)
    if summer is not None:
        polys = [(summer.summer_path(p), d, r) for p, d, r in polys]
    return polys


def _process_tree_zones(mask, **kwargs):
    height_map = kwargs.get('forest_height_map')
    cap = kwargs.pop('height_cap_map', None)
    cover = kwargs.pop('density_cover', None)
    stands = kwargs.pop('forest_stands', False)
    if kwargs.get('forest_edges') is not None and kwargs.get('forest_extent') is None:
        kwargs['forest_extent'] = mask > 0
    zones = None
    if height_map is not None and kwargs.get('forest_heights') is not None:
        zones = _forest_height_zones(
            height_map, mask, kwargs['m_per_px'],
            _forest_stand_params()[2] if stands else None)
    levels = _cap_level_index(cap) if cap is not None else None
    bands = None
    if cover is not None:
        bands = _merge_small_zones(DENSITY.density_bands(cover, mask), kwargs['m_per_px'])
    if zones is None and levels is None and bands is None:
        return _process_dds_mask(mask, SEGFORMER.CLASS_TREE, **kwargs)
    key = (zones.astype(np.int64) if zones is not None else (mask > 0).astype(np.int64)) * 256
    if levels is not None:
        key += levels
        mask = np.where(levels > 0, mask, 0).astype(np.uint8)   # under the lowest cap: no tree
        if kwargs.get('forest_extent') is not None:
            kwargs['forest_extent'] = kwargs['forest_extent'] & (levels > 0)
    if bands is not None:
        key += bands.astype(np.int64) * 65536
    on = mask > 0
    if kwargs.get('forest_edges') is not None and kwargs.get('forest_extent') is not None:
        if kwargs.get('forest_extent_dist_m') is None:
            kwargs['forest_extent_dist_m'] = (
                cv2.distanceTransform(kwargs['forest_extent'].astype(np.uint8), cv2.DIST_L2, 5)
                * float(kwargs['m_per_px'])
            )
        if kwargs.get('edge_width') is not None and kwargs.get('edge_width_max_m') is None:
            kwargs['edge_width_max_m'] = float(kwargs['edge_width'].max())
    polys = []
    for k in np.unique(key[on]):
        part_on = on & (key == k)
        ys_k, xs_k = np.nonzero(part_on)
        if not ys_k.size:
            continue
        x0, x1 = int(xs_k.min()), int(xs_k.max()) + 1
        y0, y1 = int(ys_k.min()), int(ys_k.max()) + 1
        part = np.where(part_on, mask, 0).astype(np.uint8)
        part_kwargs = dict(kwargs, search_bbox=(x0, y0, x1, y1))
        level = int(k) % 256
        if levels is not None and level != _NO_CAP:
            part_kwargs['height_cap'] = FOREST_HEIGHTS.CAP_LEVELS_M[level - 1]
        if bands is not None:
            override = kwargs.get('density_override')
            part_kwargs['texture_density'] = DENSITY.band_density(
                (int(k) & 0xFFFFFFFF) // 65536,
                DENSITY.FULL_DENSITY if override is None else int(round(override * 255)))
        if kwargs.get('gap_certain') is not None:
            # Another zone's forest is planted by its own polygon.
            part_kwargs['gap_certain'] = kwargs['gap_certain'] | (on & ~part_on)
        polys.extend(_process_dds_mask(part, SEGFORMER.CLASS_TREE, **part_kwargs))
    return polys


# Clearings inside a forest outline are written as holes (extra windings), so
# X-Plane leaves fields, houses and meadows in them bare instead of spreading
# the forest's trees across the whole outline at a lower density. Smaller
# gaps stay part of the forest. FOREST_HOLE_MIN_AREA_M2 is only the fallback
# when the forest's spacing is unknown (no Custom Scenery folder given).
FOREST_HOLE_MIN_AREA_M2 = 200.0


def _forest_holes_enabled():
    """O4_VEG_FOREST_HOLES=0: forests are outer outlines only (no clearings)."""
    return _veg_flag("O4_VEG_FOREST_HOLES")


# Sizes in grid cells of the forest's own .for SPACING (O4_Forest_Spacing):
# under POINT_TREE_MAX_CELLS a polygon often gets no tree from X-Plane's grid
# (simulated on real patches: P(no tree) ~0 from 2 cells up), so it becomes
# single trees (and every patch under POINT_TREE_MAX_AREA_M2); a hole removes
# about one tree per cell, so a clearing with a known cause is cut from 1 cell
# and one that is only "not confidently tree" from HOLE_UNSURE_CELLS.
POINT_TREE_MAX_CELLS = 2.0
HOLE_CERTAIN_CELLS = 1.0
# Gaps that are only "not confidently tree" stay forest (0 = never cut): in
# dense SegFormer forests they are mostly canopy in shadow or of another
# texture, and cutting them took 4-7 % of the forest (review set, 2026-10-19).
HOLE_UNSURE_CELLS = 0.0
HOLE_CERTAIN_FRAC = 0.5
GAP_CERTAIN_CLASSES = (
    SEGFORMER.CLASS_BUILDING, SEGFORMER.CLASS_ROAD, SEGFORMER.CLASS_DEVELOPED,
    SEGFORMER.CLASS_WATER, SEGFORMER.CLASS_AGRICULTURE, SEGFORMER.CLASS_BARELAND,
)


def _spacing_rules_enabled():
    """O4_VEG_SPACING_RULES=0: fixed POINT_TREE_MAX_AREA_M2 / hole size instead."""
    return _veg_flag("O4_VEG_SPACING_RULES")


def _forest_hole_min_m2():
    """Fixed hole size, used only when the forest's spacing is unknown."""
    return FOREST_HOLE_MIN_AREA_M2


def _env_cells(name, default):
    try:
        return max(0.0, float(os.environ.get(name, "")))
    except ValueError:
        return default


def _cell_rules():
    """(point-tree max, certain hole min, unsure hole min) in grid cells.

    O4_VEG_POINT_MAX_CELLS / O4_VEG_HOLE_CERTAIN_CELLS / O4_VEG_HOLE_UNSURE_CELLS
    override; the pipeline sets them from the tile config.
    """
    return (
        _env_cells("O4_VEG_POINT_MAX_CELLS", POINT_TREE_MAX_CELLS),
        _env_cells("O4_VEG_HOLE_CERTAIN_CELLS", HOLE_CERTAIN_CELLS),
        _env_cells("O4_VEG_HOLE_UNSURE_CELLS", HOLE_UNSURE_CELLS),
    )


class HoledRing(list):
    """A forest outline (lon, lat) list that also carries its hole outlines."""

    def __init__(self, ring, holes=()):
        super().__init__(ring)
        self.holes = list(holes)

    def __reduce__(self):
        return (HoledRing, (list(self), self.holes))


def _signed_area(ring):
    a = 0.0
    for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
        a += x0 * y1 - x1 * y0
    return a / 2.0


def _osm_forest_rescue_enabled():
    """O4_VEG_OSM_FOREST_RESCUE=0: trust SegFormer alone inside OSM forests."""
    return _veg_flag("O4_VEG_OSM_FOREST_RESCUE")


# SegFormer sees a 512-px patch at a time, and on dense pine plantations or
# leaf-off broadleaf it can call a whole patch farmland or water with ~0.97
# confidence — a square hole with straight edges where the patches meet, made
# visible by the tile-wide forest exclusion. Inside a simHeaven (OSM) forest
# polygon those classes are read as canopy.
OSM_FOREST_RESCUE_CLASSES = (
    SEGFORMER.CLASS_AGRICULTURE,
    SEGFORMER.CLASS_WATER,
    -1,  # under the confidence threshold
)
# Rangeland too: SegFormer calls whole wooded hillsides rangeland at ~1 %
# tree probability, which left most of an OSM-mapped forest hill bare
# (review set, Wenzhou SW, 2026-10-19). OSM forest outlines also take in
# grass, scrub and rock, which SegFormer calls rangeland as well, so only
# rangeland that looks like canopy is planted: at least
# CANOPY_LOOK_MIN_SHARE of the pixels within CANOPY_LOOK_WINDOW_M dark
# (brightness <= CANOPY_LOOK_MAX_LUM) and green (2G-R-B >= CANOPY_LOOK_MIN_EXG).
# Measured on Wenzhou SW: forest 73 % of pixels pass (brightness 0.24,
# greenness 0.15), hill scrub 27 % (0.29, 0.09). Bare ground, buildings and
# roads in the polygon (quarries, villages) stay open.
CANOPY_LOOK_MAX_LUM = 0.28
CANOPY_LOOK_MIN_EXG = 0.10
CANOPY_LOOK_WINDOW_M = 20.0
CANOPY_LOOK_MIN_SHARE = 0.5


def _canopy_look(img_rgb, m_per_px, shape):
    """Pixels whose surroundings look like tree canopy in the ortho (``shape``-sized)."""
    f = img_rgb.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    lum = cv2.blur(0.299 * r + 0.587 * g + 0.114 * b, (3, 3))
    exg = cv2.blur(2 * g - r - b, (3, 3))
    dark_green = ((lum <= CANOPY_LOOK_MAX_LUM) & (exg >= CANOPY_LOOK_MIN_EXG)).astype(np.float32)
    if dark_green.shape != tuple(shape):
        dark_green = cv2.resize(dark_green, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    win = max(3, int(round(CANOPY_LOOK_WINDOW_M / m_per_px)) | 1)
    return cv2.blur(dark_green, (win, win)) >= CANOPY_LOOK_MIN_SHARE


def _osm_rescue_rangeland_enabled():
    """O4_VEG_OSM_RESCUE_RANGELAND=0: rangeland inside OSM forests stays open."""
    return _veg_flag("O4_VEG_OSM_RESCUE_RANGELAND")


# At ZL18+ (0.4 m/px and finer) the landcover model reads patchy meadow — the
# grass around runways — as tree, and flips whole patches to water or
# farmland. Shrunk to ZL17 scale it sees the same textures as grassland, and
# real tree rows survive. The class map is cached apart from the building
# pass's full-resolution one (<stem>_z17_veg.npy), which is left untouched.
VEG_INFER_MAX_ZL = 17


def _veg_infer_factor(zl):
    """O4_VEG_ZL17_INFERENCE=0: infer every texture at its own resolution."""
    if not _veg_flag("O4_VEG_ZL17_INFERENCE"):
        return 1
    return 2 ** max(0, int(zl) - VEG_INFER_MAX_ZL)


# At ZL16 (2.4 m/px) SegFormer reads land use more than objects: tree clumps
# and orchards between fields go with the fields (agriculture), garden and
# street trees with the houses (building / developed), at under 20 % tree
# probability. Read again enlarged UPSCALE_FACTOR times, the same model sees
# many of them as trees while green crops stay fields (review set,
# 2026-10-19: +3.5-6 % of a texture). Those trees are added to the tree mask
# and win over the 1x building / road / developed exclusion. ~4x the
# vegetation inference time (cfg veg_upscale_gap_trees).
# With the texture tree check (O4_Veg_Lowzoom, veg_texture_tree_check) on,
# ZL16 is left to it and this pass only runs below ZL16; UPSCALE_MAX_ZL is
# the upper cap either way.
UPSCALE_FACTOR = 2
UPSCALE_MAX_ZL = 16


def _load_shared_npy(path, attempts=20, delay_s=0.25):
    """np.load a class map the building overlay may be replacing right now.

    Windows refuses to open a file while os.replace swaps it in
    (PermissionError), which used to fail the whole vegetation tile.
    """
    for attempt in range(attempts):
        try:
            return np.load(path)
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay_s)


def _upscale_gap_trees_enabled():
    """O4_VEG_UPSCALE_TREES=0: no second SegFormer pass on textures up to UPSCALE_MAX_ZL enlarged 2x."""
    return _veg_flag("O4_VEG_UPSCALE_TREES")


def _texture_tree_check_enabled():
    """Setting veg_texture_tree_check, passed in as O4_VEG_TEXTURE_TREES; off unless 1."""
    return _veg_flag("O4_VEG_TEXTURE_TREES", default=False)


def _texture_woody_enabled():
    """Setting veg_texture_woody, passed in as O4_VEG_TEXTURE_WOODY; off unless 1."""
    return _veg_flag("O4_VEG_TEXTURE_WOODY", default=False)


def _texture_woody_airports():
    """Setting veg_texture_woody_airports, passed in as O4_VEG_TEXTURE_WOODY_AIRPORTS; off unless 1."""
    return _veg_flag("O4_VEG_TEXTURE_WOODY_AIRPORTS", default=False)


def _crown_plants_enabled():
    return _veg_flag("O4_VEG_CROWN_PLANTS", default=False)


def _crown_plant_polys(sites, lat_n, lat_s, lon_w, lon_e, tile_lat, tile_lon):
    """One native ground mix per detected crown. Point forests use full density."""
    groups = {}
    for fy, fx, kind in sites:
        lo, la = lon_w + fx * (lon_e - lon_w), lat_n - fy * (lat_n - lat_s)
        if tile_lon <= lo < tile_lon + 1 and tile_lat <= la < tile_lat + 1:
            groups.setdefault(WILD.FORESTS[kind], []).append((lo, la))
    return [(path, POINT_MODE + 255, points) for path, points in groups.items()]


def _woody_blocked(canopy_inside, airports, lat_n, lat_s, lon_w, lon_e, airfield_mask=None):
    """Where woods from the texture may not go: where the canopy network
    decides, or with veg_texture_woody_airports only the airfield part of it
    (runway strips and pavement). None: nowhere."""
    if canopy_inside is None:
        return None
    if not _texture_woody_airports():
        return canopy_inside
    af = (airfield_mask if airfield_mask is not None and airfield_mask.shape == canopy_inside.shape
          else _airfield_mask(airports, lat_n, lat_s, lon_w, lon_e, *canopy_inside.shape))
    blocked = canopy_inside & af
    return blocked if blocked.any() else None


def _use_texture_tree_check(zl):
    """ZL16 and up get the green-texture tree check when the setting is on."""
    return LOWZOOM.applies(zl) and _texture_tree_check_enabled()


def _upscaled_trees(model, device, img, proc, skip_mask=None):
    """Tree pixels (class or tree support) of ``img`` read UPSCALE_FACTOR times larger,
    at ``img``'s size: a pixel is tree when at least half of its enlarged pixels are.

    ``skip_mask`` (optional 1x bool array) marks pixels whose 2x prediction
    cannot change the output (already tree, mesh water, or covered by higher-ZL
    textures). Patches lying wholly inside ``skip_mask`` are skipped before
    SegFormer inference.
    """
    h, w = img.shape[:2]
    skip_patch = None
    if skip_mask is not None and skip_mask.shape == (h, w):
        need = (~skip_mask).astype(np.uint8)
        if not need.any():
            return np.zeros((h, w), dtype=bool)
        need_int = cv2.integral(need, sdepth=cv2.CV_32S)
        f = int(UPSCALE_FACTOR)

        def skip_patch(row, col, ph, pw):
            y0 = row // f
            x0 = col // f
            y1 = min(h, (row + ph + f - 1) // f)
            x1 = min(w, (col + pw + f - 1) // f)
            return (
                int(need_int[y1, x1]) - int(need_int[y0, x1])
                - int(need_int[y1, x0]) + int(need_int[y0, x0])
            ) == 0

    big = cv2.resize(img, (w * UPSCALE_FACTOR, h * UPSCALE_FACTOR), interpolation=cv2.INTER_CUBIC)
    if skip_patch is not None:
        cls_map, weak = SEGFORMER.run_inference(
            model, device, big, proc, tree_support=True, skip_patch=skip_patch
        )
    else:
        cls_map, weak = SEGFORMER.run_inference(model, device, big, proc, tree_support=True)
    tree = cls_map == SEGFORMER.CLASS_TREE
    if weak is not None:
        tree |= weak
    return cv2.resize(tree.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.5


# Above VEG_INFER_MAX_ZL (the airport zones) trees come from the canopy-height
# network instead (O4_Canopy_Height): it measures height from the ortho, so
# the meadow around runways is ~0 m while hedges and tree rows stand out. The
# SegFormer class map is still made, for roads, buildings, context and grass.
# A pixel is tree when its mean canopy height reaches CANOPY_MIN_TREE_H_M or,
# with a confidence set, when the network gives at least that much
# probability to the canopy being that tall (O4_VEG_CANOPY_MIN_H must then be
# one of O4_Canopy_Height.LEVELS_M).
CANOPY_MIN_TREE_H_M = 2.0
CANOPY_MIN_CONFIDENCE = 0.2
# Low tropical scrub, young plantation rows and bush clusters read 0.2-1 m to
# the canopy network, under the tree rule above, while flat meadow reads ~0 m.
# SegFormer's trees are kept wherever the canopy has at least this much height,
# so they come back and the airfield grass stays clear (VVPQ / EDDB, 2026-10).
CANOPY_SEG_MIN_H_M = 0.25
# Outside airport boundaries, ZL18/19 textures also plant trees wherever the
# canopy reaches CANOPY_ADD_MIN_H_M, on top of SegFormer's forests. The
# canopy finds street-tree rows, courtyard trees and gully tree lines that
# SegFormer misses, but reads them low (0.5-2 m) and misses dense uniform
# plantations, so it adds to the forests rather than replacing them (Wenzhou,
# 2026-10-20). What it adds on buildings and roads is cut by the exclusions.
CANOPY_ADD_MIN_H_M = 0.1


def _canopy_seg_min_h():
    """O4_VEG_CANOPY_SEG_MIN_H: height gate for SegFormer trees; 'off' keeps canopy only."""
    raw = os.environ.get("O4_VEG_CANOPY_SEG_MIN_H", "").strip().lower()
    if raw in ("off", "none", "no", "false"):
        return None
    try:
        return float(raw) if raw else CANOPY_SEG_MIN_H_M
    except ValueError:
        return CANOPY_SEG_MIN_H_M


def _woody_known_ignore(veg_map, tree_support, upscale_trees, lowzoom_tree, canopy_maps,
                        mesh_water_mask, tile_airports, lat_n, lat_s, lon_w, lon_e,
                        canopy_inside=None, airfield_mask=None):
    """(trees the models plant, pixels whose woody result does not matter) at
    the class map's size, so the texture crown search only looks where it
    can add trees. Mirrors how the tree mask is put together below, without
    its smoothing; ignored are water, SegFormer buildings / roads / developed
    land (the exclusion removes trees there anyway) and where the canopy
    network decides."""
    shape = veg_map.shape
    seg = veg_map == SEGFORMER.CLASS_TREE
    if tree_support is not None:
        seg = seg | tree_support
    if upscale_trees is not None:
        seg = seg | upscale_trees
    add_min_h = _canopy_add_min_h()
    canopy_add = (CANOPY.tree_mask(canopy_maps, shape, add_min_h)
                  if canopy_maps is not None and add_min_h is not None else None)
    if lowzoom_tree is not None:
        # the texture tree check replaces SegFormer's trees, keeping canopy additions
        known = lowzoom_tree > 0
        if canopy_add is not None:
            known = known | seg | canopy_add
    else:
        known = seg if canopy_add is None else seg | canopy_add
    ignore = ((veg_map == SEGFORMER.CLASS_WATER) | (veg_map == SEGFORMER.CLASS_BUILDING)
              | (veg_map == SEGFORMER.CLASS_ROAD) | (veg_map == SEGFORMER.CLASS_DEVELOPED))
    if upscale_trees is not None:
        ignore &= ~upscale_trees | (veg_map == SEGFORMER.CLASS_WATER)
    if mesh_water_mask is not None and mesh_water_mask.shape == shape:
        ignore |= mesh_water_mask > 0
    if canopy_maps is not None:
        if canopy_inside is not None and canopy_inside.shape == shape:
            inside = canopy_inside
        elif _canopy_airports_only():
            inside = _canopy_decides_mask(tile_airports, lat_n, lat_s, lon_w, lon_e, *shape)
        else:
            inside = np.ones(shape, bool)
        if inside is not None:
            # there the canopy network's own trees are what gets planted
            known = np.where(inside, CANOPY.tree_mask(canopy_maps, shape, *_canopy_rule()), known)
            blocked = _woody_blocked(inside, tile_airports, lat_n, lat_s, lon_w, lon_e,
                                     airfield_mask=airfield_mask)
            if blocked is not None:
                ignore |= blocked
    return known, ignore


def _canopy_add_min_h():
    """O4_VEG_CANOPY_ADD_MIN_H: canopy height that adds trees outside airports; 'off' or 0: none."""
    raw = os.environ.get("O4_VEG_CANOPY_ADD_MIN_H", "").strip().lower()
    if raw in ("off", "none", "no", "false"):
        return None
    try:
        value = float(raw) if raw else CANOPY_ADD_MIN_H_M
    except ValueError:
        return CANOPY_ADD_MIN_H_M
    return value if value > 0 else None


def _canopy_rule():
    """(min height m, min confidence or None), O4_VEG_CANOPY_MIN_H / _MIN_CONF override."""
    def _num(name, default):
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            return default
    min_h = _num("O4_VEG_CANOPY_MIN_H", CANOPY_MIN_TREE_H_M)
    min_conf = _num("O4_VEG_CANOPY_MIN_CONF", CANOPY_MIN_CONFIDENCE)
    if min_conf is not None and min_conf <= 0:
        min_conf = None   # 0: the mean height decides
    if min_conf is not None and float(min_h) not in CANOPY.LEVELS_M:
        nearest = min(CANOPY.LEVELS_M, key=lambda level: abs(level - float(min_h)))
        print(f"[Canopy] confidence needs a height in {CANOPY.LEVELS_M}; using {nearest} m "
              f"instead of {min_h} m", flush=True)
        min_h = nearest
    return float(min_h), (None if min_conf is None else float(min_conf))


# The canopy network misses single rows of roadside trees. SegFormer finds
# them, so its narrow canopy is kept on top: what remains of its tree mask
# after an opening ROW_MAX_WIDTH_M across, in pieces at least ROW_MIN_LENGTH_M
# long. Broad SegFormer blobs — the false trees on airfield grass — fall out.
ROW_MAX_WIDTH_M = 20.0
ROW_MIN_LENGTH_M = 40.0
ROW_MIN_AREA_M2 = 60.0


def _narrow_rows(tree_mask, m_per_px):
    """The parts of ``tree_mask`` narrower than ROW_MAX_WIDTH_M, as long strips."""
    r = max(1, int(ROW_MAX_WIDTH_M / 2.0 / m_per_px))
    opened = _open_disk(tree_mask, r)
    thin = cv2.bitwise_and(tree_mask, cv2.bitwise_not(opened))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(thin, 8)
    if n <= 1:
        return np.zeros(tree_mask.shape, bool)
    length_m = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * m_per_px
    area_m2 = stats[:, cv2.CC_STAT_AREA] * m_per_px * m_per_px
    keep = (length_m >= ROW_MIN_LENGTH_M) & (area_m2 >= ROW_MIN_AREA_M2)
    keep[0] = False
    return keep[labels]


def _canopy_enabled():
    """O4_VEG_CANOPY=0: ZL18+ trees come from SegFormer at ZL17 scale."""
    return _veg_flag("O4_VEG_CANOPY")


# The canopy network decides where trees are only inside airport boundaries
# (apt.dat row 130, else the circle around the airport's pavement the grass
# uses): outside them a ZL18/19 texture takes its trees from SegFormer at
# ZL17 scale and the OSM-forest rescue, as ZL16/17 textures do. Its canopy
# heights still size the trees everywhere on the texture. ZL16/17 textures
# have no canopy heights: against the 2019 Brandenburg LiDAR the network
# reads 19 m woods as ~3 m at ZL16 scale and ~8 m at ZL17 scale (also when
# that imagery is upsampled), so their forests keep X-Plane's own height.
def _canopy_airports_only():
    """O4_VEG_CANOPY_AIRPORTS_ONLY=0: the canopy network decides trees on the whole texture."""
    return _veg_flag("O4_VEG_CANOPY_AIRPORTS_ONLY")


# X-Plane runs its seasons by the hemisphere's calendar, also on the equator:
# its temperate-band forests, which it plants on tropical highlands (Eldoret,
# Addis Ababa: lib/g8/*_wrm_wet), turn autumn brown there in October. Between
# the tropics every forest X-Plane changes by season is planted as its
# evergreen copy (O4_Forest_Heights): the summer forest, all year.
TROPICS_LAT = 23.44


def _tropics_evergreen_enabled():
    """O4_VEG_TROPICS_EVERGREEN=0: tropical forests keep X-Plane's seasons."""
    return _veg_flag("O4_VEG_TROPICS_EVERGREEN")


def _tile_reaches_tropics(lat):
    return lat < TROPICS_LAT and lat + 1 > -TROPICS_LAT


def _evergreen_in_tropics(polygons, forest_copies):
    """``polygons`` with seasonal forests between the tropics swapped for evergreen copies."""
    out, n = [], 0
    for fpath, dsf_den, ring in polygons:
        if ring and abs(ring[0][1]) < TROPICS_LAT and forest_copies.is_seasonal(fpath):
            fpath, n = FOREST_HEIGHTS.evergreen_virtual_path(fpath), n + 1
        out.append((fpath, dsf_den, ring))
    return out, n


def _airport_inside_mask(airports, lat_n, lat_s, lon_w, lon_e, img_h, img_w):
    """Pixels inside an airport boundary (or reach circle without one), or None if none."""
    out = None
    mpp_y = (lat_n - lat_s) * 110574.0 / img_h
    for a in airports:
        rings = [outer for outer, _holes in (a.boundaries or ())]
        if not rings:
            r_deg = a.reach_m / 110574.0
            if (a.lat - r_deg > lat_n or a.lat + r_deg < lat_s
                    or a.lon - 2 * r_deg > lon_e or a.lon + 2 * r_deg < lon_w):
                continue
        else:
            lons = [p[0] for r in rings for p in r]
            lats = [p[1] for r in rings for p in r]
            if min(lons) > lon_e or max(lons) < lon_w or min(lats) > lat_n or max(lats) < lat_s:
                continue
        if out is None:
            out = np.zeros((img_h, img_w), np.uint8)

        def px(lon, lat):
            return [int(round((lon - lon_w) / (lon_e - lon_w) * img_w)),
                    int(round((lat_n - lat) / (lat_n - lat_s) * img_h))]

        if rings:
            for outer, holes in a.boundaries:
                cv2.fillPoly(out, [np.array([px(*p) for p in outer], np.int32)], 1)
                for hole in holes:
                    cv2.fillPoly(out, [np.array([px(*p) for p in hole], np.int32)], 0)
        else:
            cv2.circle(out, tuple(px(a.lon, a.lat)), int(round(a.reach_m / mpp_y)), 1, -1)
    if out is None or not out.any():
        return None
    return out.astype(bool)


# The canopy network reads dense, dark West African bush and forest as flat
# ground (DNMM, DNAA: 0-0.3 m where the ortho shows closed canopy), so a
# boundary drawn round a whole estate left its woods bare. It keeps deciding
# only on the airfield proper: the runway strips (O4_Apt_Pavement
# STRIP_HALF_WIDTH_M / STRIP_END_M) and within AIRFIELD_CLEAR_M of any
# pavement. The rest of the boundary takes its trees as outside airports.
# Setting veg_canopy_airfield_only, off by default.
AIRFIELD_CLEAR_M = 40.0


def _canopy_airfield_only():
    """Setting veg_canopy_airfield_only, passed in as O4_VEG_CANOPY_AIRFIELD_ONLY; off unless 1."""
    return _veg_flag("O4_VEG_CANOPY_AIRFIELD_ONLY", default=False)


def _airfield_mask(airports, lat_n, lat_s, lon_w, lon_e, img_h, img_w):
    """Runway strips and pavement grown by AIRFIELD_CLEAR_M, as a bool mask."""
    out = np.zeros((img_h, img_w), np.uint8)
    mpp_y = (lat_n - lat_s) * 110574.0 / img_h
    mpp_x = (lon_e - lon_w) * 111320.0 * math.cos(math.radians((lat_n + lat_s) / 2)) / img_w

    def px(lon, lat):
        return [int(round((lon - lon_w) / (lon_e - lon_w) * img_w)),
                int(round((lat_n - lat) / (lat_n - lat_s) * img_h))]

    for a in airports:
        for outer, holes in a.pavement or ():
            if len(outer) >= 3:
                cv2.fillPoly(out, [np.array([px(*p) for p in outer], np.int32)], 1)
    grow = max(1, int(round(AIRFIELD_CLEAR_M / max(1e-6, min(mpp_x, mpp_y)))))
    if out.any():
        out = _dilate_disk(out, grow)
    for a in airports:
        for r in a.runways or ():
            half = APT.STRIP_HALF_WIDTH_M[0] if r.width >= 30.0 else APT.STRIP_HALF_WIDTH_M[1]
            strip = APT._runway_rect(2 * half, r.lat1, r.lon1, APT.STRIP_END_M,
                                     r.lat2, r.lon2, APT.STRIP_END_M)
            if strip:
                cv2.fillPoly(out, [np.array([px(*p) for p in strip], np.int32)], 1)
    return out.astype(bool)


def _canopy_decides_mask(airports, lat_n, lat_s, lon_w, lon_e, img_h, img_w):
    """Where the canopy network decides the trees: the airports' airfields
    inside their boundaries, or None where that is nowhere on the texture."""
    inside = _airport_inside_mask(airports, lat_n, lat_s, lon_w, lon_e, img_h, img_w)
    if inside is None or not _canopy_airfield_only():
        return inside
    inside &= _airfield_mask(airports, lat_n, lat_s, lon_w, lon_e, img_h, img_w)
    return inside if inside.any() else None


def _airports_signature(airports):
    """Cache-key part for the airport boundaries one texture sees."""
    return tuple(sorted(
        (a.icao, tuple(tuple((round(x, 7), round(y, 7)) for x, y in outer)
                       for outer, _h in (a.boundaries or ())),
         round(a.lat, 6), round(a.lon, 6), round(a.reach_m, 1)) for a in airports))


def _veg_feature_sig():
    """Cache-key part for the switches above and the tree-support rule."""
    return (
        _road_widths_enabled(),
        _road_clip_enabled(),
        _road_width_scale(),
        _point_trees_enabled(),
        _tree_sizes_enabled(), CROWN_RADIUS_M, CROWN_HEIGHT_OFFSET_M, TREE_SIZES.SIGNATURE,
        _forest_heights_enabled(), FOREST_ZONE_SIGMA_M, FOREST_ZONE_EDGES_M, FOREST_ZONE_MIN_M2,
        _forest_stands_enabled(), _forest_stand_params(), STANDS.SIGNATURE,
        FOREST_HEIGHTS.SIGNATURE,
        FOREST_HEIGHTS.BAND_HEIGHTS_M, FOREST_HEIGHTS.MIN_GAIN_M,
        _summer_leaves_enabled(), FOREST_HEIGHTS.SUMMER_KIND,
        _approach_heights_enabled(), FOREST_HEIGHTS.CAP_LEVELS_M, APPROACH.SIGNATURE,
        _canopy_airports_only(), _canopy_airfield_only(), AIRFIELD_CLEAR_M,
        APT.STRIP_HALF_WIDTH_M, APT.STRIP_END_M,
        _forest_holes_enabled(), _forest_hole_min_m2(),
        _spacing_rules_enabled(), _cell_rules(), HOLE_CERTAIN_FRAC,
        _osm_forest_rescue_enabled(), _osm_rescue_rangeland_enabled(),
        CANOPY_LOOK_MAX_LUM, CANOPY_LOOK_MIN_EXG, CANOPY_LOOK_WINDOW_M, CANOPY_LOOK_MIN_SHARE,
        _veg_flag("O4_VEG_ZL17_INFERENCE"), VEG_INFER_MAX_ZL,
        _upscale_gap_trees_enabled(), UPSCALE_FACTOR, UPSCALE_MAX_ZL,
        _canopy_enabled(), _canopy_rule(), _canopy_seg_min_h(), CANOPY.INFER_ZL, CANOPY.LEVELS_M,
        _canopy_add_min_h(),
        ROW_MAX_WIDTH_M, ROW_MIN_LENGTH_M, ROW_MIN_AREA_M2,
        TREELINE_MAX_WIDTH_M, SHRUB_TREELINE_MAX_WIDTH_M, SHRUB_RULE_VERSION,
        tuple(sorted(FOREST_HEIGHTS.KIND_REVISIONS.items())),
        SEGFORMER.tree_support_enabled(),
        tuple(sorted(SIMHEAVEN_ROAD_HALF_WIDTH_M.items())),
        POINT_TREE_MAX_AREA_M2, POINT_TREE_SPACING_M, POINT_TREE_MIN_DEPTH_M,
        POINT_TREE_CROWN_RATIO, POINT_TREE_MIN_SPACING_M,
        SEGFORMER.TREE_SUPPORT_MIN_PROB,
    )


# DSF density (0–255 integer) + fill-mode bits (treeline +256, point +512)
_BASE_DENSITY = {
    'tree':     {100: 230, 75: 190, 50: 150, 25: 110},
    'woodland': {100: 150, 75: 110, 50:  80, 25:  50},
    'shrub':    {100:  80, 75:  60, 50:  45, 25:  30},
}

# ── Coordinate helpers ────────────────────────────────────────────────────────
def _gtile_to_wgs84(til_x, til_y, zl):
    rat_x = til_x / (2 ** (zl - 1)) - 1
    rat_y = 1 - til_y / (2 ** (zl - 1))
    return 360 / pi * atan(exp(pi * rat_y)) - 90, rat_x * 180


def dds_bounds(til_y_top, til_x_left, zl=16):
    lat_n, lon_w = _gtile_to_wgs84(til_x_left,      til_y_top,      zl)
    lat_s, lon_e = _gtile_to_wgs84(til_x_left + 16, til_y_top + 16, zl)
    return lat_n, lat_s, lon_w, lon_e


def dds_m_per_px(lat_n, lat_s, lon_w, lon_e, img_h, img_w):
    """Approximate metres per pixel for a DDS tile."""
    mid_lat  = math.radians((lat_n + lat_s) / 2)
    lon_m    = (lon_e - lon_w) * 111320 * math.cos(mid_lat)
    lat_m    = (lat_n - lat_s) * 110540
    return (lon_m / img_w + lat_m / img_h) / 2


def px_to_latlon(px, py, img_w, img_h, lat_n, lat_s, lon_w, lon_e):
    """Convert DDS pixel (px, py) → (lon, lat)."""
    lon = lon_w + px / img_w * (lon_e - lon_w)
    lat = lat_n - py / img_h * (lat_n - lat_s)
    return lon, lat


# ── Road / network data loading ──────────────────────────────────────────────
def _load_osm_roads(osm_bz2_path, cache_dir=None):
    """Parse an Ortho4XP *_big_roads.osm.bz2 file.
    Returns list of {'pts': [(lat,lon),...], 'type': highway_value}.
    """
    import bz2, xml.etree.ElementTree as ET
    if not os.path.exists(osm_bz2_path):
        return []
    def _parse():
        with bz2.open(osm_bz2_path, 'rb') as f:
            root = ET.parse(f).getroot()
        nodes = {}
        for node in root.iter('node'):
            nodes[node.get('id')] = (float(node.get('lat')), float(node.get('lon')))
        roads = []
        for way in root.iter('way'):
            hw = None
            for tag in way.iter('tag'):
                if tag.get('k') == 'highway':
                    hw = tag.get('v')
                    break
            if hw is None:
                continue
            pts = [nodes[nd.get('ref')] for nd in way.iter('nd') if nd.get('ref') in nodes]
            if len(pts) >= 2:
                roads.append({'pts': pts, 'type': hw})
        return roads

    return PCACHE.load_or_build(
        osm_bz2_path,
        cache_dir,
        "osm_parse",
        _parse,
        version="roads-v1",
    )


def _veg_context_from_simheaven(forest_records):
    """Forest-asset context from the installed simHeaven 7-forests polygons.

    SegFormer alone decides where trees go; this context only steers which
    forest assets a tree patch gets (see ``_classify_tree_cover``).
    """
    context = {
        'forest_polys': [],
        'woodland_hint_polys': [],
        'orchard_polys': [],
        'managed_polys': [],
        'residential_polys': [],
        'farmland_polys': [],
        'water_polys': [],
        'tree_rows': [],
    }
    for record in forest_records or ():
        path = (record.get('path') or '').replace('\\', '/').lower()
        if 'orchard' in path:
            key = 'orchard_polys'
        elif 'wetland' in path:
            key = 'water_polys'
        elif 'shrub' in path or 'scrub' in path:
            key = 'woodland_hint_polys'
        elif 'hedge' in path or 'random_tree' in path:
            continue
        else:
            key = 'forest_polys'
        context[key].append(record['pts'])
    return context


def _load_simheaven_network(custom_scenery_dir, tile_lat, tile_lon, dsftool_path, cache_dir):
    """Parse simHeaven X-World network DSFs for road exclusion."""
    road_ways = []
    for folder_name, dsf_path in find_simheaven_network_dsfs(custom_scenery_dir, tile_lat, tile_lon):
        segment_count_before = len(road_ways)
        try:
            cached_text_path = ensure_cached_dsf_text(
                dsf_path,
                dsftool_path,
                cache_dir,
                create_no_window=SEGFORMER._CREATE_NO_WINDOW,
            )
            def _parse():
                parsed_ways = []
                current_points = None
                with open(cached_text_path, "r", encoding="utf-8", errors="ignore") as text_file:
                    for raw_line in text_file:
                        line = raw_line.strip()
                        if line.startswith("BEGIN_SEGMENT "):
                            parts = line.split()
                            try:
                                current_points = [(float(parts[5]), float(parts[4]))]
                            except (IndexError, ValueError):
                                current_points = None
                        elif line.startswith("SHAPE_POINT ") and current_points is not None:
                            parts = line.split()
                            try:
                                current_points.append((float(parts[2]), float(parts[1])))
                            except (IndexError, ValueError):
                                pass
                        elif line.startswith("END_SEGMENT ") and current_points is not None:
                            parts = line.split()
                            try:
                                current_points.append((float(parts[3]), float(parts[2])))
                            except (IndexError, ValueError):
                                pass
                            if len(current_points) >= 2:
                                parsed_ways.append({"pts": current_points, "type": "network"})
                            current_points = None
                return parsed_ways

            road_ways.extend(
                PCACHE.load_or_build(
                    cached_text_path,
                    cache_dir,
                    "dsf_parse",
                    _parse,
                    version="simheaven-network-v1",
                )
            )
            verbose_print(f"  [simHeaven] {folder_name}: +{len(road_ways) - segment_count_before} segments")
        except Exception as exc:
            print(f"  [simHeaven] failed {dsf_path}: {exc}")
    return road_ways


def _rasterize_roads_typed(roads, lat_n, lat_s, lon_w, lon_e,
                            img_h, img_w, mpp):
    """Rasterize road/railway polylines with per-type half-widths (in metres).

    Each road segment is drawn at 2 × half_width_m / mpp pixels wide, giving
    granular exclusion zones that match the actual road surface + verge.
    """
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    scale = _road_width_scale()
    if scale <= 0:
        return mask

    clip = _road_clip_enabled()

    def ll_to_px(lat, lon):
        x = int((lon - lon_w) / (lon_e - lon_w) * img_w)
        y = int((lat_n - lat) / (lat_n - lat_s) * img_h)
        if clip:
            # cv2.line clips to the image itself; clamping each end to the
            # edge separately bends lines into phantom wedges along it.
            return (x, y)
        return (max(0, min(img_w - 1, x)),
                max(0, min(img_h - 1, y)))

    for road in roads:
        half_m   = road.get('half_m') or ROAD_EXCL_HALF_WIDTH_M.get(road['type'], _ROAD_DEFAULT_HALF_M)
        half_m  *= scale
        thickness = max(1, int(2 * half_m / mpp))
        pts_px    = [ll_to_px(lat, lon) for lat, lon in road['pts']]
        for i in range(len(pts_px) - 1):
            cv2.line(mask, pts_px[i], pts_px[i + 1], 1, thickness=thickness)
    return mask


def _road_bounds(road):
    pts = road.get('pts', ())
    if not pts:
        return (0.0, 0.0, 0.0, 0.0)
    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    return min(lats), max(lats), min(lons), max(lons)


def _prepare_roads(roads):
    prepared = []
    for road in roads or []:
        pts = road.get('pts', ())
        if len(pts) < 2:
            continue
        item = dict(road)
        item['_bounds'] = _road_bounds(item)
        prepared.append(item)
    return prepared


def _roads_signature(roads):
    """Small deterministic signature for cache invalidation."""
    n_roads = 0
    n_pts = 0
    checksum = 0.0
    for road in roads or []:
        pts = road.get('pts', ())
        n_roads += 1
        n_pts += len(pts)
        r_s, r_n, r_w, r_e = road.get('_bounds') or _road_bounds(road)
        checksum += (r_s * 3.0) + (r_n * 5.0) + (r_w * 7.0) + (r_e * 11.0) + len(pts)
    return (n_roads, n_pts, round(checksum, 6))


def _roads_for_bounds(roads, lat_n, lat_s, lon_w, lon_e, pad_deg=0.0):
    if not roads:
        return []
    s = lat_s - pad_deg
    n = lat_n + pad_deg
    w = lon_w - pad_deg
    e = lon_e + pad_deg
    if isinstance(roads, dict) and {'items', 'south', 'north', 'west', 'east'} <= set(roads):
        return BBOX.query_bounds(roads, s, n, w, e)
    result = []
    for road in roads:
        r_s, r_n, r_w, r_e = road.get('_bounds') or _road_bounds(road)
        if r_n >= s and r_s <= n and r_e >= w and r_w <= e:
            result.append(road)
    return result


def _poly_bounds(poly):
    if not poly:
        return (0.0, 0.0, 0.0, 0.0)
    lons = [pt[0] for pt in poly]
    lats = [pt[1] for pt in poly]
    return min(lats), max(lats), min(lons), max(lons)


def _prepare_polygons(polys):
    prepared = []
    for poly in polys or []:
        if isinstance(poly, dict):
            pts = poly.get('pts', ())
            source_path = poly.get('path')
        else:
            pts = poly
            source_path = None
        if len(pts) < 3:
            continue
        record = {'pts': pts, '_bounds': _poly_bounds(pts)}
        if source_path:
            record['path'] = source_path
        prepared.append(record)
    return prepared


def _polys_signature(polys):
    """Small deterministic signature for polygon-mask cache invalidation."""
    n_polys = 0
    n_pts = 0
    checksum = 0.0
    path_checksum = 0
    for poly in polys or []:
        if isinstance(poly, dict):
            pts = poly.get('pts', ())
            bounds = poly.get('_bounds')
            path = poly.get('path')
        else:
            pts = poly
            bounds = None
            path = None
        if not pts:
            continue
        n_polys += 1
        n_pts += len(pts)
        if bounds is None:
            bounds = _poly_bounds(pts)
        south, north, west, east = bounds
        checksum += (
            south * 3.0 + north * 5.0 +
            west * 7.0 + east * 11.0 +
            len(pts)
        )
        if path:
            for char in str(path):
                path_checksum = ((path_checksum * 33) + ord(char)) & 0xFFFFFFFF
    return (n_polys, n_pts, round(checksum, 6), path_checksum)


def _polys_for_bounds(polys, lat_n, lat_s, lon_w, lon_e, pad_deg=0.0):
    if not polys:
        return []
    s = lat_s - pad_deg
    n = lat_n + pad_deg
    w = lon_w - pad_deg
    e = lon_e + pad_deg
    if isinstance(polys, dict) and {'items', 'south', 'north', 'west', 'east'} <= set(polys):
        return [poly.get('pts', poly) for poly in BBOX.query_bounds(polys, s, n, w, e)]
    result = []
    for poly in polys:
        p_s, p_n, p_w, p_e = poly.get('_bounds') or _poly_bounds(poly.get('pts', ()))
        if p_n >= s and p_s <= n and p_e >= w and p_w <= e:
            result.append(poly.get('pts', poly))
    return result


def _rasterize_polygons(polys, lat_n, lat_s, lon_w, lon_e, img_h, img_w):
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    if not polys:
        return mask

    def ll_to_px(lat, lon):
        x = int((lon - lon_w) / (lon_e - lon_w) * img_w)
        y = int((lat_n - lat) / (lat_n - lat_s) * img_h)
        return x, y

    for poly in polys:
        pts_px = np.array([ll_to_px(lat, lon) for lon, lat in poly], dtype=np.int32)
        if len(pts_px) >= 3:
            cv2.fillPoly(mask, [pts_px], 1)
    return mask


def _rasterize_ways_constant_width(ways, lat_n, lat_s, lon_w, lon_e,
                                   img_h, img_w, width_px):
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    if not ways:
        return mask

    clip = _road_clip_enabled()

    def ll_to_px(lat, lon):
        x = int((lon - lon_w) / (lon_e - lon_w) * img_w)
        y = int((lat_n - lat) / (lat_n - lat_s) * img_h)
        if clip:
            # cv2.line clips to the image itself; clamping each end to the
            # edge separately bends lines into phantom wedges along it.
            return (x, y)
        return (max(0, min(img_w - 1, x)),
                max(0, min(img_h - 1, y)))

    for way in ways:
        pts = way.get('pts', ())
        if len(pts) < 2:
            continue
        pts_px = [ll_to_px(lat, lon) for lat, lon in pts]
        for i in range(len(pts_px) - 1):
            cv2.line(mask, pts_px[i], pts_px[i + 1], 1, thickness=width_px)
    return mask


def _residential_roads(roads):
    return [road for road in (roads or []) if road.get('type') in RESIDENTIAL_HIGHWAY_TYPES]


def _build_residential_context_mask(residential_polys, residential_roads,
                                    lat_n, lat_s, lon_w, lon_e,
                                    img_h, img_w, mpp):
    if residential_polys:
        return _rasterize_polygons(
            residential_polys, lat_n, lat_s, lon_w, lon_e, img_h, img_w
        ), 'OSM residential landuse'

    if residential_roads:
        road_mask = _rasterize_ways_constant_width(
            residential_roads, lat_n, lat_s, lon_w, lon_e, img_h, img_w, width_px=1
        )
        road_buffer_px = max(
            RESIDENTIAL_FALLBACK_BUFFER_PX_MIN,
            int(round(RESIDENTIAL_FALLBACK_BUFFER_M / max(mpp, 1e-6))),
        )
        return _dilate_disk(road_mask, road_buffer_px), 'OSM neighborhood roads'

    return None, 'unavailable'


def _dds_mask_cache_key(fname, lat_n, lat_s, lon_w, lon_e, img_h, img_w, mpp,
                        road_sig, res_road_sig, tree_row_sig, context_poly_sigs,
                        forest_layer_sigs, sh_bld_poly_sig, sh_bld_obj_sig,
                        bld_excl_m, bld_cache_stat,
                        simheaven_building_buffer_m, mesh_water_sig=None,
                        excl_zone_sig=None):
    return {
        # 4: 0/1 masks stored bit-packed (see _pack_cache_mask)
        'version': 4,
        'fname': fname,
        'bounds': tuple(round(v, 8) for v in (lat_n, lat_s, lon_w, lon_e)),
        'shape': (int(img_h), int(img_w)),
        'mpp': round(float(mpp), 6),
        'road_sig': road_sig,
        'res_road_sig': res_road_sig,
        'tree_row_sig': tree_row_sig,
        'context_poly_sigs': tuple(sorted(context_poly_sigs.items())),
        'forest_layer_sigs': forest_layer_sigs,
        'excl_zone_sig': excl_zone_sig,
        'sh_bld_poly_sig': sh_bld_poly_sig,
        'sh_bld_obj_sig': sh_bld_obj_sig,
        'bld_excl_m': round(float(bld_excl_m), 4),
        'bld_cache_stat': bld_cache_stat,
        'simheaven_building_buffer_m': round(float(simheaven_building_buffer_m), 4),
        'mesh_water_sig': mesh_water_sig,
        'residential_buffer_m': float(RESIDENTIAL_FALLBACK_BUFFER_M),
        'residential_buffer_px_min': int(RESIDENTIAL_FALLBACK_BUFFER_PX_MIN),
        'tree_row_width_m': float(TREE_ROW_WIDTH_M),
        'veg_features': _veg_feature_sig(),
    }


def _or_optional_masks(lhs, rhs):
    if lhs is None:
        return rhs
    if rhs is None:
        return lhs
    return cv2.bitwise_or(lhs, rhs)


def _bld_cache_objects(bld_data):
    """Placed objects ``(lon, lat, heading, path)`` from a ``*_bld.pkl``.

    The building pass nests them under ``'placements'``; older caches kept
    ``'objects'`` at the top level.
    """
    if not isinstance(bld_data, dict):
        return ()
    placements = bld_data.get('placements')
    if isinstance(placements, dict) and placements.get('objects'):
        return placements['objects']
    return bld_data.get('objects') or ()


def _pack_cache_mask(mask):
    """Bit-pack a 2-D 0/1 uint8 mask for the mask cache; anything else as is.

    The cached masks are full-texture rasters (16 MB each at 4096 px), a
    tile's worth was ~10 GB of writes per run; packed they are 1/8 of that
    and round-trip exactly.
    """
    if (
        isinstance(mask, np.ndarray) and mask.dtype == np.uint8 and
        mask.ndim == 2 and not np.any(mask > 1)
    ):
        return {'__bits__': np.packbits(mask, axis=None), 'shape': mask.shape}
    return mask


def _unpack_cache_mask(value):
    if isinstance(value, dict) and '__bits__' in value:
        h, w = value['shape']
        return np.unpackbits(value['__bits__'], count=h * w).reshape(h, w)
    return value


def _load_dds_mask_cache(cache_path, key):
    import pickle as _pickle
    if not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path, 'rb') as f:
            data = _pickle.load(f)
        if data.get('key') == key:
            for name, value in list(data.items()):
                if name == 'context_masks' and isinstance(value, dict):
                    data[name] = {
                        k: _unpack_cache_mask(v) for k, v in value.items()
                    }
                elif name != 'key':
                    data[name] = _unpack_cache_mask(value)
            return data
    except Exception:
        return None
    return None


def _save_dds_mask_cache(cache_path, key, payload):
    import pickle as _pickle
    packed = {}
    for name, value in payload.items():
        if name == 'context_masks' and isinstance(value, dict):
            packed[name] = {k: _pack_cache_mask(v) for k, v in value.items()}
        else:
            packed[name] = _pack_cache_mask(value)
    try:
        with open(cache_path, 'wb') as f:
            _pickle.dump({'key': key, **packed}, f, protocol=_pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass


def _dds_polygon_cache_key(
    fname,
    lat_n,
    lat_s,
    lon_w,
    lon_e,
    img_h,
    img_w,
    veg_cache_stat,
    mask_cache_key,
    close_px,
    open_px,
    min_area_px,
    simplify_px,
    density_override,
    excl_buffer_m,
    region,
    climate_code=None,
    asset_selection_mode="simheaven_climate",
    forest_type_source_path=None,
    forest_type_sig=None,
    covered_fracs=None,
    airport_sig=None,
    lowzoom_sig=None,
    density_sig=None,
):
    return {
        'version': 9,
        'forest_type_sig': forest_type_sig,
        'covered_fracs': covered_fracs,
        'airport_sig': airport_sig,
        'lowzoom_sig': lowzoom_sig,
        'density_sig': density_sig,
        'fname': fname,
        'bounds': tuple(round(v, 8) for v in (lat_n, lat_s, lon_w, lon_e)),
        'shape': (int(img_h), int(img_w)),
        'veg_cache_stat': veg_cache_stat,
        'mask_cache_key': mask_cache_key,
        'close_px': int(close_px),
        'open_px': int(open_px),
        'min_area_px': round(float(min_area_px), 4),
        'simplify_px': round(float(simplify_px), 4),
        'density_override': None if density_override is None else round(float(density_override), 6),
        'excl_buffer_m': round(float(excl_buffer_m), 4),
        'region': region,
        'climate_code': climate_code,
        'asset_selection_mode': asset_selection_mode,
        'forest_type_source_path': forest_type_source_path,
        'veg_features': _veg_feature_sig(),
        'forest_edges': _forest_edge_sig(),
    }


def _load_dds_polygon_cache(cache_path, key):
    import pickle as _pickle
    if not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path, 'rb') as f:
            data = _pickle.load(f)
        if data.get('key') == key:
            return data
    except Exception:
        return None
    return None


def _save_dds_polygon_cache(cache_path, key, polygons, type_counts):
    import pickle as _pickle
    try:
        with open(cache_path, 'wb') as f:
            _pickle.dump(
                {
                    'key': key,
                    'polygons': polygons,
                    'type_counts': dict(type_counts or {}),
                },
                f,
                protocol=_pickle.HIGHEST_PROTOCOL,
            )
    except Exception:
        pass


def _is_forest_polygon_path(path):
    p = (path or '').replace('\\', '/').lower()
    return p.endswith('.for') or '/forest' in p or 'forest/' in p


def _load_forest_polygons(layer_name, dsf_matches, dsftool_path, cache_dir):
    """Parse forest polygons from a list of DSFs."""
    polys = []
    seen_layers = set()

    for folder_name, dsf_path in dsf_matches:
        layer_key = folder_name.lower()
        if layer_key in seen_layers:
            continue
        seen_layers.add(layer_key)

        n_poly0 = len(polys)
        try:
            cached_text_path = ensure_cached_dsf_text(
                dsf_path,
                dsftool_path,
                cache_dir,
                create_no_window=SEGFORMER._CREATE_NO_WINDOW,
            )
            def _parse():
                parsed_polys = []
                polygon_defs = []
                current_polygon_is_forest = False
                current_winding = None
                current_polygon_path = None

                with open(cached_text_path, "r", encoding="utf-8", errors="ignore") as text_file:
                    for raw_line in text_file:
                        line = raw_line.strip()
                        if line.startswith("POLYGON_DEF "):
                            polygon_defs.append(line.split(" ", 1)[1])
                        elif line.startswith("BEGIN_POLYGON "):
                            parts = line.split()
                            current_polygon_is_forest = False
                            current_winding = None
                            current_polygon_path = None
                            try:
                                polygon_index = int(parts[1])
                                current_polygon_path = polygon_defs[polygon_index]
                                current_polygon_is_forest = _is_forest_polygon_path(current_polygon_path)
                            except (IndexError, ValueError):
                                current_polygon_is_forest = False
                        elif line == "BEGIN_WINDING" and current_polygon_is_forest:
                            current_winding = []
                        elif line.startswith("POLYGON_POINT ") and current_winding is not None:
                            parts = line.split()
                            try:
                                current_winding.append((float(parts[1]), float(parts[2])))
                            except (IndexError, ValueError):
                                pass
                        elif line == "END_WINDING" and current_winding is not None:
                            if len(current_winding) >= 3:
                                parsed_polys.append({
                                    'pts': current_winding,
                                    'path': current_polygon_path,
                                })
                            current_winding = None
                        elif line == "END_POLYGON":
                            current_polygon_is_forest = False
                            current_winding = None
                            current_polygon_path = None
                return parsed_polys

            polys.extend(
                PCACHE.load_or_build(
                    cached_text_path,
                    cache_dir,
                    "dsf_parse",
                    _parse,
                    version="forest-polygons-v2",
                )
            )

            verbose_print(
                f"  [{layer_name}] {folder_name}: +{len(polys) - n_poly0} forest polys"
            )
        except Exception as exc:
            print(f"  [{layer_name}] failed {dsf_path}: {exc}")

    return polys


# ── Custom-scenery exclusion zones ───────────────────────────────────────────
# A DSF exclusion zone is a header property, one per excluded type:
#
#     PROPERTY sim/exclude_for  lon_west/lat_south/lon_east/lat_north
#
# WED writes one such line per type ticked on a single exclusion rectangle, so
# one zone that excludes forests, objects and facades appears here as three
# lines sharing the same rectangle under three different keys. Only the keys in
# `FOREST_EXCLUSION_PROPERTY_KEYS` suppress vegetation: this overlay emits
# nothing but `.for` polygons, so an object- or facade-only zone must be left
# alone, and a mixed zone counts once.
FOREST_EXCLUSION_PROPERTY_KEYS = ("sim/exclude_for",)
_EXCLUSION_PROPERTY_KEY_PREFIX = "sim/exclude_"

# Only a custom scenery *airport* may veto vegetation. Regional and global packs
# use a tile-sized `sim/exclude_for` as a "my forests replace the stock ones"
# marker rather than as an authored keep-out zone — Global Forests v2 stamps
# `38/11/39/12` on every one of its 37k tiles — and honouring that erases the
# whole generated overlay instead of a clearing inside it.
#
# A pack counts as an airport when it defines airports (`Earth nav data/apt.dat`)
# and stays inside a handful of degree tiles. Both halves are needed: regional
# VFR packs ship an apt.dat too, and at least one of them (Bhutan_VFR, 15 tiles)
# declares a whole-tile forest exclusion. (O4_Scenery_Packs.is_airport_scenery_pack)


def _parse_exclusion_rect(value):
    """Parse an exclusion property value into a lon/lat ring, or None."""
    parts = (value or "").split("/")
    if len(parts) != 4:
        return None
    try:
        west, south, east, north = (float(part) for part in parts)
    except ValueError:
        return None
    west, east = min(west, east), max(west, east)
    south, north = min(south, north), max(south, north)
    if east <= west or north <= south:
        return None
    return [(west, south), (east, south), (east, north), (west, north)]


def _zones_from_property_pairs(pairs):
    """Group ``(key, value)`` header properties into exclusion rings by type."""
    zones = {}
    for key, value in pairs:
        if not key.startswith(_EXCLUSION_PROPERTY_KEY_PREFIX):
            continue
        ring = _parse_exclusion_rect(value)
        if ring is None:
            continue
        zones.setdefault(key, []).append(ring)
    return zones


def effective_avoid_simheaven_forests(avoid_simheaven_forests,
                                      exclude_lower_forests):
    """Resolve the overlap/replacement conflict for one generation run.

    Avoidance keeps generated trees out of the existing simHeaven forests;
    replacement then excludes those same forests. Honouring both would leave a
    bare hole exactly where the old forest was, so replacement wins. Only the
    value used for this run changes; the user's saved setting is untouched and
    resumes its normal behaviour as soon as replacement is off.
    """
    if exclude_lower_forests:
        return False
    return bool(avoid_simheaven_forests)


def tile_exclusion_property_value(lat, lon):
    """Return the ``west/south/east/north`` value covering one whole 1x1 tile.

    Floor, not truncation, so the tile south/west of the equator or prime
    meridian still gets the degree square it actually occupies: lat -34.2 is
    tile -35..-34, and ``int()`` would have produced -34..-33.
    """
    lat_i = int(math.floor(float(lat)))
    lon_i = int(math.floor(float(lon)))
    return f"{lon_i}/{lat_i}/{lon_i + 1}/{lat_i + 1}"


def validate_compiled_overlay(dsf_path, expected_exclusion_value=None):
    """Check a freshly compiled overlay before it replaces the installed one.

    Returns None when the file is usable, otherwise a short reason. DSFTool
    reports success on some inputs it has not actually turned into a loadable
    tile, and a tile-wide exclusion is worth proving rather than assuming: an
    overlay that silently lost its `sim/exclude_for` would leave the old
    forests and the new trees stacked on top of each other.
    """
    try:
        size = os.path.getsize(dsf_path)
    except OSError as exc:
        return f"{dsf_path} is missing ({exc})"
    if size < 64:
        return f"{dsf_path} is only {size} bytes"
    try:
        pairs = _read_dsf_binary_properties(dsf_path)
    except Exception as exc:
        return f"header unreadable ({exc})"
    if pairs is None:
        return "not a plain uncompressed DSF"
    properties = dict(pairs)
    if properties.get("sim/overlay") != "1":
        return "sim/overlay is not 1"
    key = FOREST_EXCLUSION_PROPERTY_KEYS[0]
    found = [value for name, value in pairs if name == key]
    if expected_exclusion_value is None:
        if found:
            return f"unexpected {key} {found[0]}"
        return None
    if not found:
        return f"{key} missing"
    if len(found) != 1:
        return f"{len(found)} {key} properties, expected 1"
    if _parse_exclusion_rect(found[0]) != _parse_exclusion_rect(expected_exclusion_value):
        return f"{key} is {found[0]}, expected {expected_exclusion_value}"
    return None


def write_generation_status(status_path, payload):
    """Record how this generation run ended, for the caller across a subprocess.

    The overlay runs inside the .venv subprocess, so an exit code is all the
    pipeline would otherwise see. It needs more than that: whether the tile was
    really processed, whether a tile-wide exclusion was installed, and whether
    the compile succeeded, because embedded-tree cleanup must not start after a
    partial or failed run.
    """
    if not status_path:
        return
    import json as _json
    try:
        os.makedirs(os.path.dirname(os.path.abspath(status_path)), exist_ok=True)
        tmp = status_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            _json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, status_path)
    except Exception as exc:  # a status file is never worth failing a build for
        print(f"[Veg] could not write status file {status_path}: {exc}")


def _pack_dir_of(dsf_path):
    """<pack>/Earth nav data/<grid>/<tile>.dsf -> <pack>."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(dsf_path))))


def _load_custom_scenery_forest_exclusions(custom_scenery_dir, tile_lat, tile_lon,
                                           out_dsf, dsftool_path, cache_dir):
    """Collect forest exclusion rectangles from the active airport scenery packs.

    Returns ``(rings, type_counts)`` where ``rings`` are the zones that exclude
    forests and ``type_counts`` tallies every exclusion type seen, so the caller
    can report how much of a mixed zone set actually applies to vegetation.

    Only custom airports are consulted (see ``_is_airport_scenery_pack``); the
    zones of regional and global packs describe layer ownership, not ground the
    author cleared, and cover whole tiles.
    """
    rings = []
    type_counts = {}
    seen_rects = set()
    skipped_packs = []
    dsf_name = os.path.basename(out_dsf or "")
    if not dsf_name:
        lat_i, lon_i = int(tile_lat), int(tile_lon)
        dsf_name = (
            f"{'+' if lat_i >= 0 else '-'}{abs(lat_i):02d}"
            f"{'+' if lon_i >= 0 else '-'}{abs(lon_i):03d}.dsf"
        )

    dsf_matches = find_active_custom_scenery_dsfs(
        custom_scenery_dir,
        dsf_name,
        skip_dsf_path=out_dsf,
    )
    for folder_name, dsf_path, package_dir in dsf_matches:
        # Checked before the header is read: it also spares us a DSFTool
        # disassembly of the 7z-packed global packs, which is the slow path.
        if not _is_airport_scenery_pack(package_dir):
            skipped_packs.append(folder_name)
            continue
        try:
            pairs = _read_dsf_binary_properties(dsf_path)
            if pairs is None:
                # Not a plain DSF (7z-packed, or a format we don't recognise) —
                # pay for a full disassembly only in that case.
                if not dsftool_path or not os.path.exists(dsftool_path):
                    print(
                        f"  [excl zones] {folder_name}: unreadable DSF and no "
                        f"DSFTool at {dsftool_path} — zones ignored"
                    )
                    continue
                cached_text_path = ensure_cached_dsf_text(
                    dsf_path,
                    dsftool_path,
                    cache_dir,
                    create_no_window=SEGFORMER._CREATE_NO_WINDOW,
                )
                pairs = _read_dsf_text_properties(cached_text_path)
            zones = _zones_from_property_pairs(pairs)
        except Exception as exc:
            print(f"  [excl zones] failed {dsf_path}: {exc}")
            continue

        n_pack_forest = 0
        for key, key_rings in (zones or {}).items():
            type_counts[key] = type_counts.get(key, 0) + len(key_rings)
            if key not in FOREST_EXCLUSION_PROPERTY_KEYS:
                continue
            for ring in key_rings:
                # The same rectangle can arrive from several packs (and, for a
                # mixed zone, under several keys); one copy is enough.
                rect_key = tuple(round(coord, 9) for pt in ring for coord in pt)
                if rect_key in seen_rects:
                    continue
                seen_rects.add(rect_key)
                rings.append(ring)
                n_pack_forest += 1
        if zones:
            verbose_print(
                f"  [excl zones] {folder_name}: {n_pack_forest} forest zones "
                f"of {sum(len(v) for v in zones.values())} exclusion properties"
            )
    if skipped_packs:
        verbose_print(
            f"  [excl zones] {len(skipped_packs)} non-airport pack(s) not "
            f"consulted: {', '.join(sorted(skipped_packs))}"
        )
    return rings, type_counts


def _dominant_simheaven_tree_path(records):
    """Return the most common selectable X-World tree path in a tile."""
    counts = {}
    for record in records or ():
        path = record.get('path') if isinstance(record, dict) else None
        normalized = FOREST_ASSETS.normalize_simheaven_tree_path(path)
        if normalized is None:
            continue
        counts[normalized] = counts.get(normalized, 0) + 1
    if not counts:
        return None
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


class _SimHeavenTypeResolver:
    """Resolve the nearest selectable X-World forest family per polygon.

    ``resolve(lon, lat)`` returns the source path of the nearest acceptable
    X-World tree polygon within ``max_radius_m`` by bounding-box distance. It
    falls back to the tile-dominant path when none is close enough. Lookups are
    vectorised over all candidate bounds and memoised on a roughly 250 m grid.
    """

    def __init__(self, records, dominant_path, tile_lat,
                 max_radius_m=3000.0, cell_deg=0.0025):
        self.dominant_path = dominant_path
        self.max_radius_m = float(max_radius_m)
        self.cell_deg = float(cell_deg)
        self._memo = {}
        self._m_lat = 110540.0
        self._m_lon = 111320.0 * max(0.05, math.cos(math.radians(tile_lat + 0.5)))
        souths, norths, wests, easts, paths = [], [], [], [], []
        for record in records or ():
            if not isinstance(record, dict):
                continue
            path = record.get('path')
            bounds = record.get('_bounds')
            normalized = FOREST_ASSETS.normalize_simheaven_tree_path(path)
            if bounds is None or normalized is None:
                continue
            south, north, west, east = bounds
            souths.append(float(south)); norths.append(float(north))
            wests.append(float(west)); easts.append(float(east))
            paths.append(normalized)
        self.n = len(paths)
        if self.n:
            self._south = np.asarray(souths)
            self._north = np.asarray(norths)
            self._west = np.asarray(wests)
            self._east = np.asarray(easts)
            self._paths = paths

    def resolve(self, lon, lat):
        if not self.n:
            return self.dominant_path
        key = (int(lon / self.cell_deg), int(lat / self.cell_deg))
        cached = self._memo.get(key)
        if cached is not None:
            return cached[0]
        dx = np.maximum(0.0, np.maximum(self._west - lon, lon - self._east))
        dy = np.maximum(0.0, np.maximum(self._south - lat, lat - self._north))
        dist2 = (dx * self._m_lon) ** 2 + (dy * self._m_lat) ** 2
        idx = int(np.argmin(dist2))
        if dist2[idx] <= self.max_radius_m ** 2:
            result = self._paths[idx]
        else:
            result = self.dominant_path
        self._memo[key] = (result,)
        return result


# ── .for file selection ───────────────────────────────────────────────────────
def _density_level(frac):
    if frac >= 0.72: return 100
    if frac >= 0.50: return 75
    if frac >= 0.28: return 50
    return 25


def _for_density_level(override):
    v = override * 100
    if v <= 37.5: return 25
    if v <= 62.5: return 50
    if v <= 87.5: return 75
    return 100


def _short_tree_candidates(region, dlevel):
    """Return stable simHeaven forest library paths."""
    return FOREST_ASSETS.short_tree_candidates(region, dlevel)


def _for_entry(veg_cls, frac, shape, region, rng,
               density_override=None, veg_type=None,
               simheaven_type_path=None):
    """Return (for_path, dsf_density) for a polygon."""
    dlevel  = _for_density_level(density_override) if density_override is not None \
              else _density_level(frac)

    if veg_cls == SEGFORMER.CLASS_TREE:
        if veg_type in {'natural_woodland_open', 'uncertain_tree_cover'}:
            base_key = 'woodland'
        elif veg_type == 'riparian_trees':
            base_key = 'woodland'
            dlevel = min(dlevel, 50 if shape == 'treeline' else 75)
        elif veg_type in {'settlement_trees', 'park_or_managed_green'}:
            # Keep coverage, but bias managed/settlement canopy toward the safer
            # woodland assets instead of full mixed-forest sets.
            base_key = 'woodland'
            dlevel = min(dlevel, 50)
        elif veg_type in {'orchard_or_plantation', 'tree_row_linear'}:
            base_key = 'woodland'
            dlevel = 25 if shape == 'treeline' else min(dlevel, 50)
        else:
            # Future generated overlays stay under the Brazilian-nut height cap.
            # Dense forest gets denser placement, not taller asset families.
            base_key = 'tree' if shape == 'area' and dlevel >= 75 else 'woodland'
        base     = _BASE_DENSITY[base_key][dlevel]
    elif veg_cls == SEGFORMER.CLASS_RANGELAND:
        base_key = 'woodland' if dlevel >= 50 else 'shrub'
        base     = _BASE_DENSITY[base_key][dlevel]
    else:   # AGRICULTURE treelines only
        base   = _BASE_DENSITY['shrub'][25]
        dlevel = 25

    if density_override is not None:
        base = int(round(density_override * 255))

    tree_context = 'treeline' if shape == 'treeline' else 'bulk'
    if veg_type in {'settlement_trees', 'park_or_managed_green'}:
        tree_context = 'managed'
    if veg_cls == SEGFORMER.CLASS_TREE and simheaven_type_path:
        candidates = FOREST_ASSETS.simheaven_type_hint_candidates(
            simheaven_type_path,
            region,
            dlevel,
        )
        path = FOREST_ASSETS.choose_path(candidates, rng)
    else:
        path = FOREST_ASSETS.choose_tree_path(
            region,
            dlevel,
            rng,
            context=tree_context,
        )
    dsf_density = base + 256 if shape == 'treeline' else base
    return path, dsf_density


# ── Visual-review dump ────────────────────────────────────────────────────────
def _review_dump_enabled():
    """O4_BLD_REVIEW_DUMP=1 (set by the review harness) also dumps tree cuts."""
    value = os.environ.get("O4_BLD_REVIEW_DUMP", "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _write_veg_review(path, img_w, img_h, layers):
    """Write canopy the exclusion layers removed, as rings in 4096-px texture space."""
    sx, sy = 4096.0 / img_w, 4096.0 / img_h
    out = {}
    for name, mask in layers.items():
        rings = []
        if mask is not None and mask.any():
            cnts, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for cnt in cnts:
                if cv2.contourArea(cnt) < 2.0:
                    continue
                cnt = cv2.approxPolyDP(cnt, 1.0, closed=True)
                if len(cnt) < 3:
                    continue
                rings.append([[round(float(x) * sx, 1), round(float(y) * sy, 1)]
                              for x, y in cnt[:, 0, :]])
        out[name] = rings
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, separators=(",", ":"))
    except OSError as exc:
        print(f"    veg review dump failed: {exc}", flush=True)


# ── Polygon helpers ───────────────────────────────────────────────────────────
def _polygon_fill_frac(mask, cnt, prepared=None):
    prepared = prepared or _contour_fill_stats(cnt, m_per_px=1.0, include_ring=False)
    if prepared is None:
        return 0.0
    x = prepared['x']
    y = prepared['y']
    w = prepared['w']
    h = prepared['h']
    fill = prepared['fill']
    roi = mask[y:y+h, x:x+w]
    total = prepared['area_px']
    if total == 0:
        return 0.0
    return float((roi * fill).sum()) / float(total)


def _contour_fill_stats(cnt, m_per_px, include_ring=True):
    """Return reusable rasterized contour stats for fill/context queries."""
    x, y, w, h = cv2.boundingRect(cnt)
    if w == 0 or h == 0:
        return None

    fill = np.zeros((h, w), dtype=np.uint8)
    offset = np.array([[x, y]], dtype=np.int32)
    cv2.drawContours(fill, [cnt - offset], 0, 1, cv2.FILLED)
    area_px = int(fill.sum())
    if area_px <= 0:
        return None

    result = {
        'x': x,
        'y': y,
        'w': w,
        'h': h,
        'fill': fill,
        'area_px': area_px,
    }
    if include_ring:
        ring_px = max(2, int(round(CONTEXT_RING_M / max(m_per_px, 1e-6))))
        outer = _dilate_disk(fill, ring_px)
        ring = cv2.subtract(outer, fill)
        result['ring'] = ring
        result['ring_area_px'] = int(ring.sum())
    return result


def _contour_context_stats(cnt, masks, m_per_px, prepared=None):
    prepared = prepared or _contour_fill_stats(cnt, m_per_px)
    if prepared is None:
        return {}
    x = prepared['x']
    y = prepared['y']
    w = prepared['w']
    h = prepared['h']
    fill = prepared['fill']
    area_px = prepared['area_px']
    ring = prepared['ring']
    ring_area_px = prepared['ring_area_px']
    stats = {'area_px': float(area_px), 'ring_area_px': float(ring_area_px)}
    for name, mask in (masks or {}).items():
        if mask is None:
            stats[name] = 0.0
            stats[f'{name}_ring'] = 0.0
            continue
        roi = mask[y:y+h, x:x+w]
        if roi.shape != fill.shape:
            stats[name] = 0.0
            stats[f'{name}_ring'] = 0.0
            continue
        stats[name] = float((roi * fill).sum()) / float(area_px)
        stats[f'{name}_ring'] = (
            float((roi * ring).sum()) / float(ring_area_px)
            if ring_area_px > 0 else 0.0
        )
    return stats


def _core_width_m(fill, m_per_px):
    """Widest inscribed width of a filled mask, metres."""
    padded = cv2.copyMakeBorder(fill, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return 2.0 * float(cv2.distanceTransform(padded, cv2.DIST_L2, 5).max()) * m_per_px


def _contour_shape(cnt, min_area_px, m_per_px):
    area = cv2.contourArea(cnt)
    if area < min_area_px:
        return 'tiny', area
    perim = cv2.arcLength(cnt, closed=True)
    if perim == 0:
        return 'tiny', area
    ratio = (perim ** 2) / (4 * pi * area)
    if ratio < TREELINE_RATIO:
        return 'area', area
    # The raw pixel perimeter overstates elongation for jagged or dendritic
    # blobs (treelines render edge-only via the +256 DSF param, hollowing out
    # any misclassified patch), so candidates must also have a genuinely
    # narrow core: max inscribed width via distance transform, plus a minimum
    # length/width aspect.
    stats = _contour_fill_stats(cnt, m_per_px, include_ring=False)
    if stats is None:
        return 'tiny', area
    core_width_m = _core_width_m(stats['fill'], m_per_px)
    if core_width_m > TREELINE_MAX_WIDTH_M or core_width_m <= 0:
        return 'area', area
    area_m2 = stats['area_px'] * m_per_px * m_per_px
    length_m = area_m2 / core_width_m
    if length_m / core_width_m < TREELINE_MIN_ASPECT:
        return 'area', area
    return 'treeline', area


def _classify_tree_cover(cnt, frac, shape, m_per_px, context_masks, prepared_stats=None):
    stats = prepared_stats or _contour_context_stats(cnt, context_masks, m_per_px)
    if not stats:
        return 'natural_woodland_open'

    area_m2 = stats['area_px'] * m_per_px * m_per_px
    forest_in = stats.get('forest', 0.0)
    forest = max(forest_in, 0.7 * stats.get('forest_ring', 0.0))
    woodland_hint = max(
        stats.get('woodland_hint', 0.0),
        0.7 * stats.get('woodland_hint_ring', 0.0),
    )
    orchard_in = stats.get('orchard', 0.0)
    managed_in = stats.get('managed', 0.0)
    residential_in = stats.get('residential', 0.0)
    developed = max(stats.get('developed', 0.0), stats.get('developed_ring', 0.0))
    water = max(stats.get('water', 0.0), stats.get('water_ring', 0.0))
    tree_row = max(stats.get('tree_row', 0.0), stats.get('tree_row_ring', 0.0))

    # Only explicit semantic evidence should suppress canopy from forest output.
    if orchard_in >= 0.30:
        return 'orchard_or_plantation'
    if managed_in >= 0.30 and forest < 0.12:
        return 'park_or_managed_green'
    if shape == 'treeline' and tree_row >= 0.20 and forest < 0.10:
        return 'tree_row_linear'
    if residential_in >= 0.42:
        return 'settlement_trees'
    if (
        shape == 'treeline' and area_m2 <= 1600.0 and
        residential_in >= 0.20 and forest < 0.10
    ):
        return 'settlement_trees'
    if water >= 0.12 and developed < 0.12 and residential_in < 0.15 and managed_in < 0.15:
        return 'riparian_trees'
    if forest >= 0.12 or woodland_hint >= 0.20:
        if shape == 'area' and frac >= 0.58 and area_m2 >= 600.0:
            return 'natural_forest_closed'
        return 'natural_woodland_open'
    # Preserve broad coverage: when semantics are inconclusive, prefer a natural
    # fallback rather than dropping vegetation entirely.
    if shape == 'area' and frac >= 0.66 and area_m2 >= 900.0 and residential_in < 0.20:
        return 'natural_forest_closed'
    if area_m2 >= 200.0:
        return 'natural_woodland_open'
    return 'uncertain_tree_cover'



def _contour_to_latlon(cnt, img_w, img_h, lat_n, lat_s, lon_w, lon_e):
    pts = cnt[:, 0, :].astype(np.float64, copy=False)
    lons = lon_w + pts[:, 0] / img_w * (lon_e - lon_w)
    lats = lat_n - pts[:, 1] / img_h * (lat_n - lat_s)
    result = list(zip(lons.tolist(), lats.tolist()))
    if result and result[0] != result[-1]:
        result.append(result[0])
    return result


def _crown_points(mask, prepared, m_per_px, spacing_m=POINT_TREE_SPACING_M):
    """Crown centres in a small canopy blob, as image pixel (x, y) pairs.

    Greedy: the deepest canopy pixel (distance transform) takes a tree, a
    ``spacing_m`` disc around it is cleared, repeat. Later trees must
    sit at least POINT_TREE_MIN_DEPTH_M inside the canopy; the first always
    goes in, so every blob that survives the filters gets one tree.
    """
    x, y, fill = prepared['x'], prepared['y'], prepared['fill']
    h, w = fill.shape
    canopy = (mask[y:y + h, x:x + w] & fill).astype(np.uint8)
    if not canopy.any():
        canopy = fill
    padded = cv2.copyMakeBorder(canopy, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    spacing_px = max(1, int(round(spacing_m / max(m_per_px, 1e-6))))
    min_depth_px = POINT_TREE_MIN_DEPTH_M / max(m_per_px, 1e-6)
    pts = []
    while True:
        _, depth, _, (px, py) = cv2.minMaxLoc(dist)
        if depth <= 0 or (pts and depth < min_depth_px):
            break
        pts.append((x + px - 1, y + py - 1))
        cv2.circle(dist, (px, py), spacing_px, 0, -1)
    return pts


def _write_point_windings(f, pts):
    """Point-mode forest: one tree per point, so the ring is never closed."""
    for start in range(0, len(pts), MAX_RING_PTS):
        chunk = pts[start:start + MAX_RING_PTS]
        lines = ["BEGIN_WINDING\n"]
        lines.extend(f"POLYGON_POINT {lo:.7f} {la:.7f}\n" for lo, la in chunk)
        lines.append("END_WINDING\n")
        f.write("".join(lines))


def _capped_holes(holes, outline_pts):
    """The largest holes that fit beside the outline in one DSF polygon.

    A polygon holds MAX_POLYGON_WINDINGS windings and MAX_POLYGON_POINTS points.
    The smallest clearings past either cap stay forest; returns (holes, dropped).
    """
    holes = list(holes)
    keep = MAX_POLYGON_WINDINGS - 1
    room = MAX_POLYGON_POINTS - outline_pts
    sizes = [len(_thinned_ring(h)) for h in holes]
    if len(holes) <= keep and sum(sizes) <= room:
        return holes, 0
    kept = []
    for i in sorted(range(len(holes)), key=lambda i: abs(_signed_area(holes[i][:-1])), reverse=True):
        if len(kept) < keep and sizes[i] <= room:
            kept.append(holes[i])
            room -= sizes[i]
    return kept, len(holes) - len(kept)


def _thinned_ring(ring_pts):
    pts = list(ring_pts)
    if len(pts) > MAX_RING_PTS + 1:
        step = max(1, len(pts) // MAX_RING_PTS)
        pts  = pts[::step]
        if pts[0] != pts[-1]:
            pts.append(pts[0])
    return pts


def _write_winding(f, ring_pts):
    pts = _thinned_ring(ring_pts)
    lines = ["BEGIN_WINDING\n"]
    lines.extend(f"POLYGON_POINT {lo:.7f} {la:.7f}\n" for lo, la in pts)
    lines.append("END_WINDING\n")
    f.write("".join(lines))


# ── Per-DDS mask processing ───────────────────────────────────────────────────
def _process_dds_mask(mask, veg_cls, img_w, img_h,
                      lat_n, lat_s, lon_w, lon_e, tile_lat, tile_lon,
                      m_per_px, min_area_px, simplify_px,
                      region, rng, density_override,
                      context_masks=None, type_counts=None,
                      simheaven_type_path=None,
                      simheaven_type_resolver=None,
                      forest_path_mapper=None,
                      forest_spacing=None, gap_certain=None, canopy_height=None,
                      forest_heights=None, forest_height_map=None, height_cap=None,
                      texture_density=None, forest_edges=None, forest_extent=None,
                      edge_width=None, search_bbox=None,
                      forest_extent_dist_m=None, edge_width_max_m=None):
    """Extract polygons from one DDS class mask. Returns list of (path, density, ring).

    ``texture_density`` (O4_Veg_Density) replaces the fixed density of forest
    areas; tree rows and single trees keep theirs.

    ``forest_spacing`` (O4_Forest_Spacing.ForestSpacing) sizes single-tree
    patches and holes in grid cells of each polygon's forest; ``gap_certain``
    marks pixels known not to be tree (built-up, water, fields, other forest).

    ``canopy_height`` (metres, mask-sized) sizes point-mode trees with
    X-Plane's single-species trees instead of the polygon's forest and, with
    ``forest_heights`` (O4_Forest_Heights.ForestHeights) and the smoothed
    ``forest_height_map``, gives other forest polygons a shorter copy of
    their forest.

    ``height_cap`` (metres, one of O4_Forest_Heights.CAP_LEVELS_M) is the
    tallest tree allowed in the mask (runway approaches): forests take a copy
    whose trees fit, single trees a size that fits; a forest that cannot be
    made to fit is left out.

    ``forest_path_mapper.map_path(path, lon, lat, veg_type)`` may swap the
    chosen tree family for a climate-specific X-Plane forest at the polygon.

    ``forest_edges`` (O4_Forest_Heights.ForestHeights) adds an edge thicket
    band to each area forest along its open edges: ``forest_extent`` is all
    the texture's planted forest (bool), ``edge_width`` the band width per
    pixel in metres (_edge_width_map).
    """
    with_holes = _forest_holes_enabled() and veg_cls == SEGFORMER.CLASS_TREE
    hole_min_m2 = _forest_hole_min_m2()
    spacing_rules = _spacing_rules_enabled() and forest_spacing is not None
    point_cells, certain_cells, unsure_cells = _cell_rules()
    if search_bbox is not None:
        sx0, sy0, sx1, sy1 = search_bbox
        cnts, hier = cv2.findContours(
            mask[sy0:sy1, sx0:sx1],
            cv2.RETR_CCOMP if with_holes else cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
            offset=(sx0, sy0),
        )
    else:
        cnts, hier = cv2.findContours(
            mask, cv2.RETR_CCOMP if with_holes else cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
    if (forest_edges is not None and forest_extent is not None and edge_width is not None
            and veg_cls == SEGFORMER.CLASS_TREE):
        if forest_extent_dist_m is None:
            forest_extent_dist_m = (
                cv2.distanceTransform(forest_extent.astype(np.uint8), cv2.DIST_L2, 5)
                * float(m_per_px)
            )
        if edge_width_max_m is None:
            edge_width_max_m = float(edge_width.max())
    holes_of = {}
    if with_holes and hier is not None:
        for i, (_nxt, _prv, _child, parent) in enumerate(hier[0]):
            if parent >= 0:
                holes_of.setdefault(parent, []).append(i)
    polys   = []
    point_trees = _point_trees_enabled()
    for ci, cnt in enumerate(cnts):
        if with_holes and hier is not None and hier[0][ci][3] >= 0:
            continue   # a hole: written with its outline below
        shape, area_px = _contour_shape(cnt, min_area_px, m_per_px)
        if shape == 'tiny':
            continue
        if veg_cls == SEGFORMER.CLASS_AGRICULTURE and shape != 'treeline':
            continue

        cnt_s = cv2.approxPolyDP(cnt, simplify_px, closed=True)
        if len(cnt_s) < 3:
            continue

        ring = _contour_to_latlon(cnt_s, img_w, img_h,
                                  lat_n, lat_s, lon_w, lon_e)
        if len(ring) < 4:
            continue

        # Skip polygons outside the degree tile (DDS tiles overlap tile boundary)
        lons = [p[0] for p in ring]
        lats = [p[1] for p in ring]
        if min(lons) >= tile_lon + 1 or max(lons) <= tile_lon: continue
        if min(lats) >= tile_lat + 1 or max(lats) <= tile_lat: continue

        prepared_stats = None
        prepared_fill = None
        frac = 0.0
        veg_type = None
        hole_cands = []   # (ring, area_px, area_m2, certain)
        hole_px = 0.0
        for hj in holes_of.get(ci, ()):
            hole = cnts[hj]
            h_area = cv2.contourArea(hole)
            h_m2 = h_area * m_per_px * m_per_px
            if h_m2 < (25.0 if spacing_rules else hole_min_m2):   # speckle: never a hole
                continue
            hole_s = cv2.approxPolyDP(hole, simplify_px, closed=True)
            if len(hole_s) < 3:
                continue
            hr = _contour_to_latlon(hole_s, img_w, img_h, lat_n, lat_s, lon_w, lon_e)
            if len(hr) < 4:
                continue
            certain = False
            if spacing_rules and gap_certain is not None:
                hp = _contour_fill_stats(hole, m_per_px, include_ring=False)
                if hp is not None:
                    roi = gap_certain[hp['y']:hp['y'] + hp['h'], hp['x']:hp['x'] + hp['w']]
                    certain = (float((roi.astype(bool) & hp['fill'].astype(bool)).sum())
                               >= HOLE_CERTAIN_FRAC * hp['area_px'])
            hole_cands.append((hr, h_area, h_m2, certain, hole))
            if h_m2 >= hole_min_m2:
                hole_px += h_area   # provisional, for the density below
        if veg_cls == SEGFORMER.CLASS_TREE:
            prepared_fill = _contour_fill_stats(cnt, m_per_px, include_ring=True)
            frac = _polygon_fill_frac(mask, cnt, prepared=prepared_fill)
            if hole_px and prepared_fill is not None:
                # The holes are bare by definition: density is over what is left.
                left = prepared_fill['area_px'] - hole_px
                if left > 0:
                    frac = min(1.0, frac * prepared_fill['area_px'] / left)
            prepared_stats = _contour_context_stats(
                cnt, context_masks, m_per_px, prepared=prepared_fill
            )
            veg_type = _classify_tree_cover(
                cnt, frac, shape, m_per_px, context_masks, prepared_stats=prepared_stats
            )
            if type_counts is not None:
                type_counts[veg_type] = type_counts.get(veg_type, 0) + 1
        else:
            frac = _polygon_fill_frac(mask, cnt)

        poly_simheaven_type_path = simheaven_type_path
        if (
            veg_cls == SEGFORMER.CLASS_TREE
            and simheaven_type_resolver is not None
        ):
            c_lon = sum(p[0] for p in ring) / len(ring)
            c_lat = sum(p[1] for p in ring) / len(ring)
            poly_simheaven_type_path = (
                simheaven_type_resolver.resolve(c_lon, c_lat)
                or simheaven_type_path
            )
        fpath, dsf_den = _for_entry(
            veg_cls, frac, shape, region, rng, density_override,
            veg_type=veg_type,
            simheaven_type_path=poly_simheaven_type_path,
        )
        if not fpath:
            continue
        if texture_density is not None and shape == 'area':
            dsf_den = texture_density
        if forest_path_mapper is not None and veg_cls == SEGFORMER.CLASS_TREE:
            c_lon = sum(p[0] for p in ring) / len(ring)
            c_lat = sum(p[1] for p in ring) / len(ring)
            fpath = forest_path_mapper.map_path(fpath, c_lon, c_lat, veg_type)
        size_band_path = fpath   # single trees take sizes of this forest's species
        measured = None
        if (forest_heights is not None and forest_height_map is not None
                and prepared_fill is not None and veg_cls == SEGFORMER.CLASS_TREE):
            measured = _polygon_forest_height(forest_height_map, mask, prepared_fill)
        shrubs = False
        if measured is not None and measured < TREE_SIZES.MIN_TREE_ASSET_M:
            low = measured if height_cap is None else min(measured, height_cap)
            fpath = TREE_SIZES.shrub_for_height(fpath, low)
            shrubs = True
        elif height_cap is not None and height_cap < TREE_SIZES.SHRUB_CAP_M:
            fpath = TREE_SIZES.shrub_path(fpath, height_cap)
            shrubs = True
        if spacing_rules and forest_spacing is not None:
            cell_m2 = forest_spacing.cell_m2(fpath)
            # Never fewer single trees than before the spacing rules: a patch
            # of a few cells gets 1-3 trees from X-Plane's grid but holds a
            # crown every POINT_TREE_SPACING_M (review set, 2026-10-19: the
            # 2-cell cut-off alone halved the single trees).
            point_max_m2 = max(POINT_TREE_MAX_AREA_M2, point_cells * cell_m2)
            kept_holes = [
                (hr, hc) for hr, _a, h_m2, certain, hc in hole_cands
                if (h_m2 >= certain_cells * cell_m2 if certain
                    else unsure_cells > 0 and h_m2 >= unsure_cells * cell_m2)
            ]
        else:
            point_max_m2 = POINT_TREE_MAX_AREA_M2
            kept_holes = [(hr, hc) for hr, _a, h_m2, _c, hc in hole_cands if h_m2 >= hole_min_m2]
        hole_rings = [hr for hr, _hc in kept_holes]
        if shrubs and forest_heights is not None:
            # Shrubs on a close grid, cut to the cap; their polygon is as
            # dense as the density setting makes a full forest (below).
            fpath = forest_heights.shrub_path_for(fpath, height_cap) or fpath
            if height_cap is not None and not fpath.startswith(FOREST_HEIGHTS.VIRTUAL_PREFIX) \
                    and not TREE_SIZES.fits_under(fpath, height_cap):
                continue
        elif forest_heights is not None and veg_cls == SEGFORMER.CLASS_TREE and (
            measured is not None or height_cap is not None
        ):
            fpath = forest_heights.path_for(fpath, measured, height_cap)
            if not fpath:
                continue
        elif height_cap is not None and not TREE_SIZES.fits_under(fpath, height_cap):
            continue   # no copies to plant from: only what already fits under the cap
        if (
            point_trees and prepared_fill is not None and shape == 'area'
            and area_px * m_per_px * m_per_px < point_max_m2
        ):
            pts = []
            crowns = []
            tree_h = measured
            if height_cap is not None:
                tree_h = height_cap if tree_h is None else min(tree_h, height_cap)
            for px, py in _crown_points(mask, prepared_fill, m_per_px, _point_tree_spacing(tree_h)):
                lo = lon_w + px / img_w * (lon_e - lon_w)
                la = lat_n - py / img_h * (lat_n - lat_s)
                if tile_lon <= lo < tile_lon + 1 and tile_lat <= la < tile_lat + 1:
                    pts.append((lo, la))
                    crowns.append((px, py))
            if not pts:
                continue
            band = None
            if canopy_height is not None and _tree_sizes_enabled():
                band = TREE_SIZES.band_of_path(FOREST_HEIGHTS.source_path(size_band_path))
            if band is None:
                polys.append((fpath, (dsf_den % LINE_MODE) + POINT_MODE, pts))
                continue
            heights = TREE_SIZES.crown_heights(canopy_height, crowns, CROWN_RADIUS_M / m_per_px)
            by_path = {}
            for pt, h in zip(pts, heights):
                path = None
                if h >= TREE_SIZES.MIN_MEASURED_H_M:
                    path = TREE_SIZES.sized_tree_path(*band, float(h) + CROWN_HEIGHT_OFFSET_M, rng,
                                                      max_h=height_cap)
                path = path or fpath
                by_path.setdefault(path, []).append(pt)
            for path, group in by_path.items():
                polys.append((path, (dsf_den % LINE_MODE) + POINT_MODE, group))
            continue
        if hole_rings:
            # DSF: first winding is the outline, the rest are holes, wound the other way.
            outer_sign = _signed_area(ring[:-1]) >= 0
            fixed = []
            for hr in hole_rings:
                if (_signed_area(hr[:-1]) >= 0) == outer_sign:
                    hr = hr[::-1]
                fixed.append(hr)
            ring = HoledRing(ring, fixed)
        if shrubs:
            # Shrubs keep none of the woodland / settlement thinning: the
            # density setting, or on auto the full-forest density for the fill.
            full = (texture_density if texture_density is not None
                    else int(round(density_override * 255)) if density_override is not None
                    else _BASE_DENSITY['tree'][_density_level(frac)])
            line = dsf_den - dsf_den % LINE_MODE
            if line and prepared_fill is not None and (
                    _core_width_m(prepared_fill['fill'], m_per_px) > SHRUB_TREELINE_MAX_WIDTH_M):
                line = 0   # too wide for one row of shrubs a side: fill it
            dsf_den = line + full
        edge_path, bands, core = None, [], None
        if (forest_edges is not None and forest_extent is not None and edge_width is not None
                and veg_cls == SEGFORMER.CLASS_TREE and shape == 'area' and not shrubs
                and dsf_den < LINE_MODE):
            edge_path = forest_edges.mantle_path_for(fpath, height_cap)
            if edge_path:
                core_min_m2 = (forest_spacing.cell_m2(fpath) if spacing_rules
                               else FOREST_HOLE_MIN_AREA_M2)
                bands, core = _edge_band_rings(
                    cnt, [hc for _hr, hc in kept_holes], forest_extent, edge_width,
                    m_per_px, img_w, img_h, lat_n, lat_s, lon_w, lon_e,
                    inset_m=_forest_edge_inset_m(), core_simplify_px=simplify_px,
                    core_min_m2=core_min_m2,
                    extent_dist_m=forest_extent_dist_m,
                    width_max_m=edge_width_max_m)
        if core:
            # The forest's own trees stand back from the open edge (inset).
            polys.extend((fpath, dsf_den, part) for part in core)
        else:
            polys.append((fpath, dsf_den, ring))
        if bands:
            sp = forest_edges.spacing(fpath)
            if sp is None and forest_spacing is not None:
                sp = forest_spacing.spacing(fpath)[0]
            edge_den = _edge_density(sp, density_override)
            polys.extend((edge_path, edge_den, band) for band in bands)
    return polys


# ── Core pipeline ─────────────────────────────────────────────────────────────
@with_verbose_logging
def run(tex_dir, lat, lon, out_dsf, cache_dir,
        close_m, open_m, min_area_m2, simplify_m,
        make_viz, density_override=None, res_m=None, disable_cache=False,
        excl_buffer_m=EXCL_BUFFER_M,
        bld_excl_m=10.0,
        osm_roads_path=None, use_simheaven=True, dsftool_path=None,
        custom_scenery_dir=None,
        avoid_simheaven_buildings=True, simheaven_building_buffer_m=10.0,
        avoid_simheaven_forests=True, simheaven_forest_buffer_m=0.0,
        use_simheaven_asset_proximity=True,
        exclude_lower_forests=False,
        status_path=None,
        avoid_gfv2=False, gfv2_buffer_m=0.0,
        use_gfv2_asset_proximity=False,
        use_leaf_type_maps=True, leaf_type_cache_dir=None,
        use_xp_forests=True,
        verbose_log=False):

    started = time.perf_counter()

    def _print_tile_summary(tree_polygons=0):
        tile = f"{int(math.floor(lat)):+03d}{int(math.floor(lon)):+04d}"
        print(
            f"[Veg] Tile {tile}: tree polygons={tree_polygons:,}; "
            f"total generation time={time.perf_counter() - started:.1f}s",
            flush=True,
        )

    import re as _re
    STD_RE = _re.compile(r"^(\d+)_(\d+)_([A-Za-z][A-Za-z0-9_]*)(\d{2})\.dds$",
                         _re.IGNORECASE)

    # Tile replacement and forest-overlap avoidance are mutually exclusive.
    # Avoidance keeps generated trees out of existing simHeaven forests;
    # replacement then excludes those same forests, so honouring both would
    # leave a bare hole exactly where the old forest used to be. Replacement
    # wins for this run only — the user's saved setting is never rewritten.
    exclude_lower_forests = bool(exclude_lower_forests)
    requested_avoid_simheaven_forests = bool(avoid_simheaven_forests)
    avoid_simheaven_forests = effective_avoid_simheaven_forests(
        requested_avoid_simheaven_forests, exclude_lower_forests
    )
    if requested_avoid_simheaven_forests and not avoid_simheaven_forests:
        verbose_print(
            "[Veg] tile forest replacement on: forest-overlap avoidance "
            "forced off for this run (saved setting unchanged) so replaced "
            "forests do not leave holes"
        )
    exclusion_value = tile_exclusion_property_value(lat, lon)
    status = {
        'tile': f"{'+' if int(math.floor(lat)) >= 0 else '-'}"
                f"{abs(int(math.floor(lat))):02d}"
                f"{'+' if int(math.floor(lon)) >= 0 else '-'}"
                f"{abs(int(math.floor(lon))):03d}",
        'lat': int(math.floor(lat)),
        'lon': int(math.floor(lon)),
        'out_dsf': os.path.abspath(out_dsf) if out_dsf else None,
        'exclude_lower_forests': exclude_lower_forests,
        'exclusion_property': FOREST_EXCLUSION_PROPERTY_KEYS[0],
        'exclusion_value': exclusion_value if exclude_lower_forests else None,
        'requested_avoid_simheaven_forests': requested_avoid_simheaven_forests,
        'effective_avoid_simheaven_forests': bool(avoid_simheaven_forests),
        'outcome': 'failed',
        'polygons': 0,
        'compiled': False,
        'installed': False,
        'embedded_tree_cleanup_allowed': False,
    }
    _transient_cache_ctx = None
    sidecar_cache_dir = cache_dir
    if disable_cache:
        import tempfile as _tempfile
        _transient_cache_ctx = _tempfile.TemporaryDirectory(
            prefix="veg_nocache_", dir=overlay_temp_dir()
        )
        sidecar_cache_dir = _transient_cache_ctx.name

    def _collect_source_files():
        return SEGFORMER.collect_source_texture_files(tex_dir, lat, lon)

    def _orthophoto_path(fname, ortho_dir):
        m = STD_RE.match(fname)
        if not m or SEGFORMER.is_mask_texture_name(fname):
            return None
        provider = m.group(3)
        zl = int(m.group(4))
        stem = os.path.splitext(fname)[0]
        subdir = os.path.join(ortho_dir, f"{provider}_{zl}")
        for ext in ('.jpg', '.jpeg', '.png'):
            p = os.path.join(subdir, stem + ext)
            if os.path.exists(p) and not SEGFORMER.is_mask_texture_name(os.path.basename(p)):
                return p
        return None

    def _load_source_image(fname, source_mode, ortho_dir):
        if source_mode == 'dds':
            return SEGFORMER.load_dds_or_none(
                os.path.join(tex_dir, fname),
                log_prefix='[Veg]',
                display_name=fname,
            )
        p = _orthophoto_path(fname, ortho_dir)
        if not p:
            return None
        try:
            return np.asarray(Image.open(p).convert('RGB'))
        except Exception:
            return None

    def _dds_cache_paths(fname):
        if not cache_dir:
            return ()
        stem = fname.replace('.dds', '')
        return tuple(
            os.path.join(cache_dir, stem + suffix)
            for suffix in (
                '_veg.npy',
                '_vegtree.npy',
                f'_z{VEG_INFER_MAX_ZL}_veg.npy',
                f'_z{VEG_INFER_MAX_ZL}_vegtree.npy',
                '_vegprob.npy',
                f'_z{VEG_INFER_MAX_ZL}_vegprob.npy',
                '_vegcanopy.npy',
                '_veg2x.npy',
                '_road.pkl',
                '_bld.pkl',
                '_vegaux.pkl',
                '_vegpoly.pkl',
            )
        )

    def _remove_cache_files(paths):
        for path in paths:
            try:
                if path and os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass

    # Pick the textures that actually render, and the part of each one they own.
    # The tile cfg is the source of truth: it is what Ortho4XP turned into the
    # per-mesh-cell texture assignment at build time, so replaying it drops
    # leftovers from earlier builds with a different provider and resolves both
    # kinds of overlap — a zone boundary splitting one footprint between two
    # providers, and a higher-ZL texture covering part of a lower-ZL one. The
    # regions another texture owns generate their forest polygons from that
    # texture instead, so they are blanked out of this one's mask; otherwise
    # the forests there are emitted twice (double density).
    _source_files, _source_mode, _orthophoto_dir = _collect_source_files()
    if _source_mode == 'dds':
        _stale, _n_stale = SEGFORMER.stale_dds_caches(tex_dir, _source_files, _dds_cache_paths)
        if _n_stale:
            _remove_cache_files(_stale)
            print(f"Dropped the cached results of {_n_stale} texture(s) rebuilt since they were cached.")
    files, _covered_fracs_by_file, _selection_report = TEXSEL.select_textures(
        _source_files, tex_dir, lat, lon
    )
    if not files:
        print("No DDS files found.")
        _print_tile_summary()
        return 0
    for _line in TEXSEL.format_selection_report(
        _selection_report, region_label="vegetation masks", include_details=verbose_log
    ):
        print(_line)
    _used_zls = sorted(set(int(STD_RE.match(_f).group(4)) for _f in files))
    _zl_str = f"ZL{_used_zls[0]}" if len(_used_zls) == 1 else f"mixed ZL {_used_zls}"

    dens_str = f"{density_override:.2f}" if density_override is not None else "auto"
    print(f"Tile: lat={lat} lon={lon}  DDS: {len(files)} ({_zl_str})")
    verbose_print(f"close={close_m}m  open={open_m}m  min_area={min_area_m2}m²  "
          f"simplify={simplify_m}m  density={dens_str}  excl_buffer={excl_buffer_m}m")
    if avoid_gfv2 or use_gfv2_asset_proximity or gfv2_buffer_m:
        verbose_print("Legacy Global Forests settings ignored; the pipeline is simHeaven-only")
    verbose_print(
        "vegetation asset selection: "
        + ("leaf-type maps, simHeaven X-World fallback" if use_leaf_type_maps
           else "simHeaven X-World forests")
        + ("; planted as X-Plane 12 climate forests (lib/g8)" if use_xp_forests
           else "; planted as simHeaven forest aliases")
    )
    verbose_print(
        "simHeaven forest overlap avoid:"
        f" {'on' if avoid_simheaven_forests else 'off'}"
        f" (requested {'on' if requested_avoid_simheaven_forests else 'off'},"
        f" {simheaven_forest_buffer_m}m); closest asset:"
        f" {'on' if use_simheaven_asset_proximity else 'off'}"
    )
    verbose_print(
        "tile forest replacement:"
        f" {'on' if exclude_lower_forests else 'off'}"
        + (f" — {FOREST_EXCLUSION_PROPERTY_KEYS[0]} {exclusion_value}"
           " over the whole tile" if exclude_lower_forests else "")
    )
    verbose_print(
        f"building overlap avoid: overlay cache={'on' if bld_excl_m > 0 else 'off'} ({bld_excl_m}m)"
        f" simHeaven={'on' if avoid_simheaven_buildings else 'off'} ({simheaven_building_buffer_m}m)"
    )

    device = __import__('torch').device('cuda' if __import__('torch').cuda.is_available() else 'cpu')
    model = proc = None
    canopy_model = None
    canopy_tried = False
    forest_spacing = FOREST_SPACING.ForestSpacing(custom_scenery_dir) if custom_scenery_dir else None
    # Airports in reach: their boundaries keep the canopy network's trees,
    # their runways' approach surfaces cap tree heights.
    tile_airports = []
    crown_plants = _texture_woody_enabled() and _crown_plants_enabled() and _canopy_enabled()
    if custom_scenery_dir and (_approach_heights_enabled() or crown_plants
                               or (_canopy_enabled() and _canopy_airports_only())):
        try:
            tile_airports = APT.airports_for_tile(
                os.path.dirname(os.path.abspath(custom_scenery_dir)), int(math.floor(lat)),
                int(math.floor(lon)), cache_dir, log=verbose_print)
        except Exception as exc:
            print(f"[Veg] airports unreadable ({exc!r}): no airport boundaries or approach caps")
            tile_airports = []
            crown_plants = False
    approach_surfaces = (APPROACH.runway_surfaces(tile_airports, _mesh_file_for_tile(tex_dir, lat, lon))
                         if _approach_heights_enabled() else [])
    if approach_surfaces:
        verbose_print(
            f"approach tree heights: {len(approach_surfaces)} runway ends at "
            f"{len(tile_airports)} airports, limited up to "
            f"{max(APPROACH.reach_m(s) for s in approach_surfaces):.0f} m before the threshold, "
            f"{sum(s.ground is not None for s in approach_surfaces)} on mesh terrain")
    # Shorter forest copies: measured heights (forest_heights) and approach caps.
    forest_copies = None
    tropics_evergreen = _tropics_evergreen_enabled() and _tile_reaches_tropics(lat)
    if custom_scenery_dir and (_forest_heights_enabled() or approach_surfaces or tropics_evergreen
                               or _summer_leaves_enabled() or _forest_edges_enabled()):
        forest_copies = FOREST_HEIGHTS.ForestHeights(custom_scenery_dir, log=verbose_print)
        if not forest_copies.available:
            forest_copies = None
    forest_heights = forest_copies if _forest_heights_enabled() else None

    tile_center_lat = lat + 0.5
    tile_center_lon = lon + 0.5
    asset_region = asset_region_for_latlon(tile_center_lat, tile_center_lon)
    koppen_code = CLIMATE_REGIONS.koppen_code(tile_center_lat, tile_center_lon)
    region = FOREST_ASSETS.climate_region(tile_center_lat, tile_center_lon)
    verbose_print(
        f"vegetation context: climate={region}"
        f" koppen={koppen_code or 'ocean/unknown'} asset_region={asset_region}"
    )
    polygons = []   # (for_path, dsf_density, ring)
    timings = {
        'scenery_parse': 0.0,
        'cache_load': 0.0,
        'mask_cache': 0.0,
        'poly_cache': 0.0,
        'dds_load': 0.0,
        'inference': 0.0,
        'mesh_water': 0.0,
        'road_excl': 0.0,
        'bld_excl': 0.0,
        'forest_layer_excl': 0.0,
        'excl_zones': 0.0,
        'leaf_type': 0.0,
        'contours': 0.0,
        'dsf_text': 0.0,
        'dsf_compile': 0.0,
        'bld_wait': 0.0,
        'canopy': 0.0,
        'lowzoom': 0.0,
        'woody': 0.0,
        'density': 0.0,
    }

    # ── Pre-load road / network exclusion sources ────────────────────────────
    # Auto-discover Ortho4XP OSM_data path for this tile
    if osm_roads_path is None:
        o4xp_root = os.path.dirname(os.path.dirname(os.path.dirname(tex_dir)))
        lat_i = int(lat); lon_i = int(lon)
        lat_g = int(math.floor(lat / 10)) * 10
        lon_g = int(math.floor(lon / 10)) * 10
        lat_s_str  = f"{'+' if lat_i >= 0 else '-'}{abs(lat_i):02d}"
        lon_s_str  = f"{'+' if lon_i >= 0 else '-'}{abs(lon_i):03d}"
        lat_g_str  = f"{'+' if lat_g >= 0 else '-'}{abs(lat_g):02d}"
        lon_g_str  = f"{'+' if lon_g >= 0 else '-'}{abs(lon_g):03d}"
        osm_roads_path = os.path.join(
            o4xp_root, 'OSM_data',
            f'{lat_g_str}{lon_g_str}',
            f'{lat_s_str}{lon_s_str}',
            f'{lat_s_str}{lon_s_str}_big_roads.osm.bz2')

    osm_roads = _load_osm_roads(osm_roads_path, cache_dir=sidecar_cache_dir)
    verbose_print(f"OSM roads: {len(osm_roads)} ways  ({osm_roads_path})")
    osm_roads = _prepare_roads(osm_roads)

    osm_residential_roads = _prepare_roads(_residential_roads(osm_roads))
    osm_residential_index = BBOX.build_bounds_index(osm_residential_roads)

    # simHeaven full street network
    if dsftool_path is None:
        dsftool_path = SEGFORMER._dsftool
    sh_network = []
    if use_simheaven and dsftool_path and os.path.exists(dsftool_path):
        _t = time.perf_counter()
        if _road_widths_enabled():
            sh_network = _load_simheaven_network_typed(
                custom_scenery_dir, lat, lon, dsftool_path, sidecar_cache_dir
            )
            for way in sh_network:
                way['half_m'] = SIMHEAVEN_ROAD_HALF_WIDTH_M.get(
                    way['type'], SIMHEAVEN_ROAD_HALF_WIDTH_M['network']
                )
        else:
            sh_network = _load_simheaven_network(custom_scenery_dir, lat, lon, dsftool_path, sidecar_cache_dir)
        timings['scenery_parse'] += time.perf_counter() - _t
        verbose_print(f"simHeaven network: {len(sh_network)} road segments"
              + (" (exclusion width by road type)" if _road_widths_enabled() else ""))
    elif use_simheaven:
        print(f"  [simHeaven] DSFTool not found at {dsftool_path} — skipping")

    sh_network = _prepare_roads(sh_network)
    all_road_ways = osm_roads + sh_network
    all_road_index = BBOX.build_bounds_index(all_road_ways)
    all_road_sig = _roads_signature(all_road_ways)
    osm_residential_sig = _roads_signature(osm_residential_roads)

    forest_layers = []
    forest_records = []
    simheaven_type_source_path = None
    simheaven_type_resolver = None
    simheaven_type_sig = None
    # Always read: the 7-forests polygons also feed the forest-asset context.
    if dsftool_path and os.path.exists(dsftool_path):
        forest_matches = find_simheaven_forest_dsfs(
            custom_scenery_dir,
            lat,
            lon,
        )
        if forest_matches:
            _t = time.perf_counter()
            forest_records = _prepare_polygons(
                _load_forest_polygons(
                    "simHeaven X-World",
                    forest_matches,
                    dsftool_path,
                    sidecar_cache_dir,
                )
            )
            timings['scenery_parse'] += time.perf_counter() - _t
            if use_simheaven_asset_proximity:
                simheaven_type_source_path = (
                    _dominant_simheaven_tree_path(forest_records)
                )
                simheaven_type_sig = _polys_signature(forest_records)
                simheaven_type_resolver = _SimHeavenTypeResolver(
                    forest_records,
                    simheaven_type_source_path,
                    lat,
                )
                verbose_print(
                    "simHeaven closest-asset sources:"
                    f" {simheaven_type_resolver.n} tree polygons;"
                    f" tile fallback={simheaven_type_source_path or 'climate'}"
                )
            if avoid_simheaven_forests:
                forest_layers.append(
                    {
                        'name': 'simHeaven X-World',
                        'buffer_m': max(
                            0.0,
                            float(simheaven_forest_buffer_m),
                        ),
                        'polys': forest_records,
                        'index': BBOX.build_bounds_index(forest_records),
                    }
                )
                verbose_print(
                    f"simHeaven forest overlap: {len(forest_records)} polygons"
                )
        else:
            verbose_print("simHeaven forests: no enabled 7-forests DSF for this tile")
    else:
        print(
            "simHeaven forests: skipped "
            f"(DSFTool unavailable at {dsftool_path})"
        )
    forest_layer_sigs = tuple(
        (
            layer['name'],
            round(float(layer['buffer_m']), 4),
            _polys_signature(layer['polys']),
        )
        for layer in forest_layers
    )

    # ── Leaf-type maps: broadleaf / conifer / mixed zones ───────────────────
    # Downloaded once per tile (GLC once per 5x5 degree block) into a shared
    # cache; without any coverage the simHeaven closest-asset choice stays.
    leaf_types = None
    if use_leaf_type_maps:
        _t = time.perf_counter()
        verbose_print("Leaf-type maps:")
        try:
            leaf_types = LEAF_TYPE.TileLeafTypes(
                lat,
                lon,
                leaf_type_cache_dir or LEAF_TYPE.default_cache_dir(cache_dir),
                forest_records=forest_records,
                log=verbose_print,
                warning_log=print,
            )
        except Exception as exc:
            print(f"  [LeafType] failed: {exc}")
            leaf_types = None
        if leaf_types is not None and not leaf_types.available:
            verbose_print("  [LeafType] no map coverage — using simHeaven closest asset")
            leaf_types = None
        timings['leaf_type'] += time.perf_counter() - _t

    # ── X-Plane 12 climate forests ──────────────────────────────────────────
    # The family (broad / coni / mixed) chosen above becomes X-Plane's own
    # forest for the climate band its global scenery uses at the polygon.
    xp_forest_mapper = None
    if use_xp_forests:
        _t = time.perf_counter()
        try:
            xp_forest_mapper = LEAF_TYPE.XPForestMapper(
                lat,
                lon,
                leaf_type_cache_dir or LEAF_TYPE.default_cache_dir(cache_dir),
                custom_scenery_dir,
                dsftool_path,
                log=verbose_print,
                warning_log=print,
            )
        except Exception as exc:
            print(f"  [XPForests] failed, keeping simHeaven aliases: {exc}")
            xp_forest_mapper = None
        timings['leaf_type'] += time.perf_counter() - _t

    # ── Forest-asset context ────────────────────────────────────────────────
    veg_context = _veg_context_from_simheaven(forest_records)
    verbose_print(
        "Forest-asset context (simHeaven 7-forests): "
        f"forest={len(veg_context['forest_polys'])} "
        f"woodland={len(veg_context['woodland_hint_polys'])} "
        f"orchard={len(veg_context['orchard_polys'])} "
        f"wetland={len(veg_context['water_polys'])}"
    )
    veg_context_prepared = {
        key: _prepare_polygons(value)
        for key, value in veg_context.items()
        if key.endswith('_polys')
    }
    context_poly_sigs = {
        key: _polys_signature(value)
        for key, value in veg_context_prepared.items()
    }
    veg_context_indexes = {
        key: BBOX.build_bounds_index(value)
        for key, value in veg_context_prepared.items()
    }
    veg_context_tree_rows = _prepare_roads(veg_context.get('tree_rows', []))
    tree_row_index = BBOX.build_bounds_index(veg_context_tree_rows)
    tree_row_sig = _roads_signature(veg_context_tree_rows)

    # ── Custom-scenery forest exclusion zones ───────────────────────────────
    # An airport's `sim/exclude_for` zone is honoured with no buffer and no
    # opt-out: it is the scenery author stating that nothing may grow forests
    # there, so it outranks every heuristic layer above. Zones that exclude only
    # other types (objects, facades, roads, …) leave vegetation untouched, and
    # regional/global packs are not consulted at all.
    _t = time.perf_counter()
    excl_zone_rings, excl_zone_types = _load_custom_scenery_forest_exclusions(
        custom_scenery_dir, lat, lon, out_dsf, dsftool_path, sidecar_cache_dir
    )
    timings['scenery_parse'] += time.perf_counter() - _t
    excl_zone_polys = _prepare_polygons(excl_zone_rings)
    excl_zone_index = BBOX.build_bounds_index(excl_zone_polys)
    excl_zone_sig = _polys_signature(excl_zone_polys)
    if excl_zone_types:
        type_summary = ", ".join(
            f"{key.rsplit('_', 1)[-1]}={count}"
            for key, count in sorted(excl_zone_types.items())
        )
        verbose_print(
            f"Custom scenery exclusion zones: {len(excl_zone_polys)} forest "
            f"({type_summary})"
        )
    else:
        verbose_print("Custom scenery exclusion zones: none")

    t_inf = time.time()
    n_tree = n_range = n_agri = 0
    n_files = len(files)
    tree_type_counts = {}
    n_bld_excl_used = 0
    n_bld_excl_missing = 0
    n_sh_bld_polys = 0
    n_sh_bld_objs = 0

    sh_bld_polys = []
    sh_bld_poly_index = None
    sh_bld_index = None
    sh_bld_poly_sig = (0, 0, 0.0)
    sh_bld_obj_sig = (0, 0.0)
    if avoid_simheaven_buildings and dsftool_path and os.path.exists(dsftool_path):
        _t = time.perf_counter()
        sh_bld_polys, sh_bld_objects = _load_simheaven_building_exclusions(
            custom_scenery_dir,
            lat,
            lon,
            dsftool_path,
            sidecar_cache_dir,
        )
        timings['scenery_parse'] += time.perf_counter() - _t
        n_sh_bld_polys = len(sh_bld_polys)
        n_sh_bld_objs = len(sh_bld_objects)
        sh_bld_polys = _prepare_polygons(sh_bld_polys)
        sh_bld_poly_index = BBOX.build_bounds_index(sh_bld_polys)
        sh_bld_index = _prepare_simheaven_objects(sh_bld_objects)
        sh_bld_poly_sig = _polys_signature(sh_bld_polys)
        if sh_bld_objects:
            arr = np.asarray(
                [
                    (obj['lat'], obj['lon'], obj['heading'], obj['w_m'], obj['h_m'])
                    for obj in sh_bld_objects
                ],
                dtype=np.float32,
            )
            checksum = float(np.sum(arr[:, 0] * 3.0 + arr[:, 1] * 5.0 +
                                    arr[:, 2] * 0.01 + arr[:, 3] + arr[:, 4]))
            sh_bld_obj_sig = (int(arr.shape[0]), round(checksum, 3))
        verbose_print(f"simHeaven buildings: {n_sh_bld_objs} objects  {n_sh_bld_polys} facade polys")
    elif avoid_simheaven_buildings:
        print(f"simHeaven buildings: skipped (DSFTool unavailable at {dsftool_path})")

    _t = time.perf_counter()
    mesh_water_path = _mesh_file_for_tile(tex_dir, lat, lon)
    mesh_water_sig = _mesh_water_signature(mesh_water_path)
    mesh_water_index = _load_mesh_water_index(mesh_water_path, sidecar_cache_dir)
    timings['mesh_water'] += time.perf_counter() - _t
    if mesh_water_index:
        verbose_print(
            f"Mesh water: {len(mesh_water_index['tris'])} water triangles from "
            f"{mesh_water_path}"
        )
    else:
        print(f"Mesh water: unavailable from {mesh_water_path}")

    # With caches off, read the SegFormer class map the building pass of this
    # build left behind instead of inferring it again; it is deleted once this
    # DDS is done. O4_VEG_REUSE_BLD_SEG=0 always infers.
    reuse_bld_seg = os.environ.get("O4_VEG_REUSE_BLD_SEG", "").strip().lower() not in ("0", "false", "no", "off")
    # Set by the pipeline when the building overlay runs alongside: the path
    # of the flag it writes when it is done. Until then, wait for each
    # texture's class map (or its "no class map" marker) to appear.
    bld_done_flag = os.environ.get("O4_VEG_WAIT_FOR_BLD_SEG", "").strip() if reuse_bld_seg else ""

    def _wait_for_bld_seg(cache_path):
        if not bld_done_flag:
            return
        skip_path = cache_path[:-len('_veg.npy')] + '_bldseg.skip'
        _t = time.perf_counter()
        while not (
            os.path.exists(cache_path) or os.path.exists(skip_path) or os.path.exists(bld_done_flag)
        ):
            time.sleep(0.2)
        timings['bld_wait'] += time.perf_counter() - _t
    valid_items = []
    for idx, fname in enumerate(files, 1):
        m = STD_RE.match(fname)
        if m:
            valid_items.append((idx, fname, m))
    n_textures = len(valid_items)
    n_done = 0
    PROG.emit(ev="items", done=0, total=n_textures)

    def _veg_cpu_workers():
        raw = os.environ.get("O4_VEG_CPU_WORKERS", "").strip()
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                pass
        return min(4, max(1, (os.cpu_count() or 2) // 2))

    cpu_workers = _veg_cpu_workers() if n_textures > 1 else 1

    def _process_dds_cpu(
        fname, zl, use_lowzoom, seg_extras, lat_n, lat_s, lon_w, lon_e,
        img, veg_map, tree_support, tree_prob, canopy_maps, upscale_trees,
        mesh_water_mask, mesh_water_full, veg_cache_stat, _dds_cache_files,
    ):
        dt = {}
        bld_used_inc = 0
        bld_missing_inc = 0
        img_h, img_w = veg_map.shape
        mpp = dds_m_per_px(lat_n, lat_s, lon_w, lon_e, img_h, img_w)

        # The RGB merge runs on the native image, before optional polygon-resolution scaling.
        lowzoom_tree = None
        lowzoom_sig = None
        if use_lowzoom:
            if mesh_water_full:
                lowzoom_tree = np.zeros(veg_map.shape, np.uint8)
            else:
                if img is None:
                    _t = time.perf_counter()
                    img = _load_source_image(fname, _source_mode, _orthophoto_dir)
                    dt['dds_load'] = dt.get('dds_load', 0.0) + (time.perf_counter() - _t)
                if img is None:
                    print(f"    [Veg] {fname}: the texture tree check needs the source image, which could not be read; texture skipped", flush=True)
                    return [], {}, 0, 0, dt, _dds_cache_files
                _t = time.perf_counter()
                lowzoom_tree = LOWZOOM.tree_mask(
                    img, veg_map,
                    LOWZOOM.metres_per_pixel(lat_n, lat_s, lon_w, lon_e, img_h, img_w),
                    forest_class=SEGFORMER.CLASS_TREE,
                )
                dt['lowzoom'] = dt.get('lowzoom', 0.0) + (time.perf_counter() - _t)
            # RGB can change independently of the reusable SegFormer cache.
            lowzoom_sig = (LOWZOOM.SIGNATURE, hashlib.sha256(lowzoom_tree.tobytes()).hexdigest())

        # Cache per-texture airfield and canopy-inside masks at native size so
        # _woody_known_ignore, _woody_blocked, and ground_peaks don't recompute them.
        _af_cache = {}

        def _get_airfield_mask(h, w):
            key = (h, w)
            af = _af_cache.get(key)
            if af is None:
                af = _airfield_mask(tile_airports, lat_n, lat_s, lon_w, lon_e, h, w)
                _af_cache[key] = af
            return af

        _native_canopy_inside = None
        _native_canopy_computed = False
        if canopy_maps is not None:
            _native_canopy_computed = True
            if _canopy_airports_only():
                _native_canopy_inside = _canopy_decides_mask(
                    tile_airports, lat_n, lat_s, lon_w, lon_e, img_h, img_w)
            else:
                _native_canopy_inside = np.ones((img_h, img_w), bool)

        # Woods both tree models miss, read from the texture (veg_texture_woody).
        woody_tree = None
        woody_sig = None
        ground_peaks = []
        if _texture_woody_enabled() and WOODY.applies(zl) and not mesh_water_full:
            if img is None:
                _t = time.perf_counter()
                img = _load_source_image(fname, _source_mode, _orthophoto_dir)
                dt['dds_load'] = dt.get('dds_load', 0.0) + (time.perf_counter() - _t)
            if img is None:
                print(f"    [Veg] {fname}: woods from the texture need the source image, which could not be read; skipped", flush=True)
            elif img.shape[:2] != veg_map.shape:
                print(f"    [Veg] {fname}: texture and class map sizes differ; woods from the texture skipped", flush=True)
            else:
                _t = time.perf_counter()
                af_native = (
                    _get_airfield_mask(img_h, img_w)
                    if canopy_maps is not None and _native_canopy_inside is not None and _texture_woody_airports()
                    else None
                )
                known, ignore = _woody_known_ignore(
                    veg_map, tree_support, upscale_trees, lowzoom_tree, canopy_maps,
                    mesh_water_mask, tile_airports, lat_n, lat_s, lon_w, lon_e,
                    canopy_inside=_native_canopy_inside, airfield_mask=af_native)
                woody_tree = WOODY.woody_mask(
                    img, mpp, zl, known=known, ignore=ignore,
                    ground_peaks=ground_peaks if crown_plants and canopy_maps is not None else None)
                # Not over what SegFormer calls water (dark rivers and ponds).
                woody_tree[veg_map == SEGFORMER.CLASS_WATER] = 0
                dt['woody'] = dt.get('woody', 0.0) + (time.perf_counter() - _t)
                woody_sig = (WOODY.SIGNATURE, hashlib.sha256(woody_tree.tobytes()).hexdigest(),
                             _texture_woody_airports())

        # Optionally downsample to a coarser resolution to reduce polygon count
        downsampled = False
        if res_m is not None and res_m > mpp:
            downsampled = True
            scale   = mpp / res_m
            new_w   = max(64, int(img_w * scale))
            new_h   = max(64, int(img_h * scale))
            veg_map = cv2.resize(veg_map.astype(np.uint8), (new_w, new_h),
                                 interpolation=cv2.INTER_NEAREST).astype(veg_map.dtype)
            if mesh_water_mask is not None:
                mesh_water_mask = cv2.resize(
                    mesh_water_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST
                ).astype(np.uint8, copy=False)
            if tree_support is not None:
                tree_support = cv2.resize(
                    tree_support.astype(np.uint8), (new_w, new_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            if upscale_trees is not None:
                upscale_trees = cv2.resize(
                    upscale_trees.astype(np.uint8), (new_w, new_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            if lowzoom_tree is not None:
                lowzoom_tree = cv2.resize(
                    lowzoom_tree, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            if woody_tree is not None:
                woody_tree = cv2.resize(
                    woody_tree, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            img_h, img_w = veg_map.shape
            mpp = dds_m_per_px(lat_n, lat_s, lon_w, lon_e, img_h, img_w)

        # Convert metre params to pixels at this DDS resolution
        close_px    = max(1, int(close_m   / mpp))
        open_px     = max(1, int(open_m    / mpp))
        min_area_px = max(1, min_area_m2   / (mpp * mpp))
        simplify_px = max(1.0, simplify_m  / mpp)

        def _morph(raw):
            m_out = _close_disk(raw, close_px)
            m_out = _open_disk(m_out, open_px)
            return m_out

        tree_raw = (veg_map == SEGFORMER.CLASS_TREE)
        if tree_support is not None:
            tree_raw = tree_raw | tree_support
        if upscale_trees is not None:
            tree_raw = tree_raw | upscale_trees
        # Where the canopy network decides the trees (None: nowhere on this texture).
        canopy_inside = None
        airport_sig = None
        if canopy_maps is not None:
            if _canopy_airports_only():
                if _native_canopy_computed and not downsampled:
                    canopy_inside = _native_canopy_inside
                else:
                    canopy_inside = _canopy_decides_mask(
                        tile_airports, lat_n, lat_s, lon_w, lon_e, img_h, img_w)
                airport_sig = _airports_signature(tile_airports) if canopy_inside is not None else ()
            else:
                canopy_inside = (
                    _native_canopy_inside if (_native_canopy_computed and not downsampled)
                    else np.ones((img_h, img_w), bool)
                )
        if canopy_inside is not None:
            rows = _narrow_rows(_morph(tree_raw.astype(np.uint8)), mpp)
            canopy_tree = CANOPY.tree_mask(canopy_maps, (img_h, img_w), *_canopy_rule()) | rows
            seg_min_h = _canopy_seg_min_h()
            if seg_min_h is not None:
                canopy_tree |= tree_raw & CANOPY.tree_mask(canopy_maps, (img_h, img_w), seg_min_h)
            tree_raw = np.where(canopy_inside, canopy_tree, tree_raw)
        # Outside airports: canopy trees on top of SegFormer's.
        canopy_added = None
        add_min_h = _canopy_add_min_h()
        if canopy_maps is not None and add_min_h is not None:
            canopy_added = CANOPY.tree_mask(canopy_maps, (img_h, img_w), add_min_h) & ~tree_raw
            if canopy_inside is not None:
                canopy_added &= ~canopy_inside
            tree_raw = tree_raw | canopy_added
        tree_raw = tree_raw.astype(np.uint8)
        tree_mask = _morph(tree_raw)
        if lowzoom_tree is not None:
            # ZL18+: the merge also keeps the canopy trees; airports stay canopy-decided.
            merged = lowzoom_tree | tree_mask if canopy_added is not None else lowzoom_tree
            tree_mask = np.where(canopy_inside, tree_mask, merged) if canopy_inside is not None else merged.copy()
        blocked = None
        if woody_tree is not None:
            # Added to both models' trees; where the canopy network decides
            # (airports, the airfield), it still does, unless
            # veg_texture_woody_airports lets them in off the airfield.
            af_cur = _get_airfield_mask(img_h, img_w) if (canopy_inside is not None and _texture_woody_airports()) else None
            blocked = _woody_blocked(canopy_inside, tile_airports, lat_n, lat_s, lon_w, lon_e,
                                     airfield_mask=af_cur)
            added = woody_tree if blocked is None else woody_tree & ~blocked
            tree_mask = tree_mask | added

        # ── Exclusion layer 1: SegFormer CLASS_BUILDING / CLASS_ROAD / CLASS_DEVELOPED
        # Dilate by excl_buffer_m to catch morphological bleed from close operation
        excl_px = max(1, int(excl_buffer_m / mpp))
        excl_raw  = ((veg_map == SEGFORMER.CLASS_BUILDING) |
                     (veg_map == SEGFORMER.CLASS_ROAD)     |
                     (veg_map == SEGFORMER.CLASS_DEVELOPED))
        if upscale_trees is not None:
            excl_raw &= ~upscale_trees   # garden and street trees the 1x map gave to the houses
        excl_raw = excl_raw.astype(np.uint8)
        segformer_excl_mask = _dilate_disk(excl_raw, excl_px)
        excl_mask = segformer_excl_mask.copy()
        if mesh_water_mask is not None and mesh_water_mask.any():
            excl_mask = cv2.bitwise_or(excl_mask, mesh_water_mask)

        _bld_pkl = os.path.join(cache_dir, fname.replace('.dds', '_bld.pkl'))
        _bld_cache_stat = None
        if bld_excl_m > 0 and os.path.exists(_bld_pkl):
            try:
                _st = os.stat(_bld_pkl)
                _bld_cache_stat = (_st.st_mtime_ns, _st.st_size)
            except OSError:
                _bld_cache_stat = None
        _mask_cache_file = os.path.join(cache_dir, fname.replace('.dds', '_vegaux.pkl'))
        _mask_cache_key = _dds_mask_cache_key(
            fname, lat_n, lat_s, lon_w, lon_e, img_h, img_w, mpp,
            all_road_sig, osm_residential_sig, tree_row_sig, context_poly_sigs,
            forest_layer_sigs, sh_bld_poly_sig, sh_bld_obj_sig,
            bld_excl_m, _bld_cache_stat, simheaven_building_buffer_m,
            mesh_water_sig,
            excl_zone_sig=excl_zone_sig,
        )
        _mask_cached = None
        if not disable_cache:
            _t = time.perf_counter()
            _mask_cached = _load_dds_mask_cache(_mask_cache_file, _mask_cache_key)
            dt['mask_cache'] = dt.get('mask_cache', 0.0) + (time.perf_counter() - _t)
        if _mask_cached is not None:
            road_excl = _mask_cached.get('road_excl')
            bld_excl_mask = _mask_cached.get('bld_excl_mask')
            sh_bld_poly_mask = _mask_cached.get('sh_bld_poly_mask')
            sh_bld_obj_mask = _mask_cached.get('sh_bld_obj_mask')
            forest_excl_mask = _mask_cached.get('forest_excl_mask')
            excl_zone_mask = _mask_cached.get('excl_zone_mask')
            cached_context_masks = _mask_cached.get('context_masks', {})
            if _bld_cache_stat is not None:
                bld_used_inc += 1
            elif bld_excl_m > 0:
                bld_missing_inc += 1
        else:
            road_excl = None
            bld_excl_mask = None
            sh_bld_poly_mask = None
            sh_bld_obj_mask = None
            forest_excl_mask = None
            excl_zone_mask = None
            cached_context_masks = {}

        # ── Exclusion layer 2: OSM roads + SimHeaven network + railways
        if road_excl is None and all_road_ways:
            _t = time.perf_counter()
            local_road_ways = _roads_for_bounds(
                all_road_index, lat_n, lat_s, lon_w, lon_e, pad_deg=0.001)
            road_excl = _rasterize_roads_typed(
                local_road_ways, lat_n, lat_s, lon_w, lon_e, img_h, img_w, mpp)
            dt['road_excl'] = dt.get('road_excl', 0.0) + (time.perf_counter() - _t)
        if road_excl is not None:
            excl_mask = cv2.bitwise_or(excl_mask, road_excl)

        # ── Exclusion layer 3: placed building objects from bld overlay ──────
        if bld_excl_m > 0 and bld_excl_mask is None:
            _t = time.perf_counter()
            import pickle as _pickle
            if os.path.exists(_bld_pkl):
                try:
                    with open(_bld_pkl, 'rb') as _f:
                        _bld_data = _pickle.load(_f)
                    _bld_objs = _bld_cache_objects(_bld_data)
                    _bld_r = max(1, int(bld_excl_m / mpp))
                    bld_excl_mask = np.zeros((img_h, img_w), dtype=np.uint8)
                    for _o_lon, _o_lat, _heading, _obj_path in _bld_objs:
                        _bpx = int((_o_lon - lon_w) / (lon_e - lon_w) * img_w)
                        _bpy = int((lat_n - _o_lat) / (lat_n - lat_s) * img_h)
                        if 0 <= _bpx < img_w and 0 <= _bpy < img_h:
                            cv2.circle(bld_excl_mask, (_bpx, _bpy), _bld_r, 1, -1)
                    bld_used_inc += 1
                except Exception as _e:
                    print(f"    bld exclusion: failed to load pkl — {_e}", flush=True)
            else:
                bld_missing_inc += 1
            dt['bld_excl'] = dt.get('bld_excl', 0.0) + (time.perf_counter() - _t)
        if bld_excl_mask is not None:
            excl_mask = cv2.bitwise_or(excl_mask, bld_excl_mask)
        if disable_cache and bld_excl_m > 0:
            _remove_cache_files((_bld_pkl,))

        # ── Exclusion layer 3b: existing simHeaven buildings ─────────────────
        if avoid_simheaven_buildings and (sh_bld_polys or sh_bld_index) and (
            sh_bld_poly_mask is None or sh_bld_obj_mask is None
        ):
            _t = time.perf_counter()
            if sh_bld_poly_mask is None:
                local_sh_bld_polys = _polys_for_bounds(
                    sh_bld_poly_index, lat_n, lat_s, lon_w, lon_e, pad_deg=0.002
                )
                if local_sh_bld_polys:
                    sh_bld_poly_mask = _rasterize_polygons(
                        local_sh_bld_polys, lat_n, lat_s, lon_w, lon_e, img_h, img_w
                    )
                    if simheaven_building_buffer_m > 0 and sh_bld_poly_mask.any():
                        sh_bld_poly_px = max(1, int(simheaven_building_buffer_m / mpp))
                        sh_bld_poly_mask = _dilate_disk(sh_bld_poly_mask, sh_bld_poly_px)
            if sh_bld_obj_mask is None:
                local_sh_bld_objects = _simheaven_objects_for_bounds(
                    sh_bld_index, lat_n, lat_s, lon_w, lon_e, pad_deg=0.002
                )
                if local_sh_bld_objects:
                    sh_bld_obj_mask = _rasterize_simheaven_objects(
                        local_sh_bld_objects, lat_n, lat_s, lon_w, lon_e,
                        img_h, img_w, mpp, margin_m=max(0.0, float(simheaven_building_buffer_m))
                    )
            dt['bld_excl'] = dt.get('bld_excl', 0.0) + (time.perf_counter() - _t)
        if sh_bld_poly_mask is not None:
            excl_mask = cv2.bitwise_or(excl_mask, sh_bld_poly_mask)
        if sh_bld_obj_mask is not None:
            excl_mask = cv2.bitwise_or(excl_mask, sh_bld_obj_mask)

        # ── Exclusion layer 4: existing forest overlays in scenery packages ──
        if forest_excl_mask is None and forest_layers:
            _t = time.perf_counter()
            forest_excl_mask = np.zeros((img_h, img_w), dtype=np.uint8)
            for layer in forest_layers:
                local_polys = _polys_for_bounds(
                    layer['index'], lat_n, lat_s, lon_w, lon_e, pad_deg=0.001
                )
                if not local_polys:
                    continue
                layer_mask = _rasterize_polygons(
                    local_polys, lat_n, lat_s, lon_w, lon_e, img_h, img_w
                )
                buffer_m = layer['buffer_m']
                if buffer_m > 0 and layer_mask.any():
                    buffer_px = max(1, int(buffer_m / mpp))
                    layer_mask = _dilate_disk(layer_mask, buffer_px)
                forest_excl_mask = cv2.bitwise_or(forest_excl_mask, layer_mask)
            dt['forest_layer_excl'] = dt.get('forest_layer_excl', 0.0) + (time.perf_counter() - _t)
        if forest_excl_mask is not None:
            excl_mask = cv2.bitwise_or(excl_mask, forest_excl_mask)

        # ── Exclusion layer 5: custom-scenery forest exclusion zones ────────
        if excl_zone_mask is None and excl_zone_polys:
            _t = time.perf_counter()
            local_excl_zones = _polys_for_bounds(
                excl_zone_index, lat_n, lat_s, lon_w, lon_e, pad_deg=0.0
            )
            if local_excl_zones:
                excl_zone_mask = _rasterize_polygons(
                    local_excl_zones, lat_n, lat_s, lon_w, lon_e, img_h, img_w
                )
            dt['excl_zones'] = dt.get('excl_zones', 0.0) + (time.perf_counter() - _t)
        if excl_zone_mask is not None:
            excl_mask = cv2.bitwise_or(excl_mask, excl_zone_mask)

        local_context_masks = {
            'developed': segformer_excl_mask,
            'agriculture': (veg_map == SEGFORMER.CLASS_AGRICULTURE).astype(np.uint8),
        }

        if cached_context_masks:
            local_context_masks.update(cached_context_masks)
        else:
            for key in (
                'forest_polys',
                'woodland_hint_polys',
                'orchard_polys',
                'managed_polys',
                'farmland_polys',
                'water_polys',
                'residential_polys',
            ):
                local_polys = _polys_for_bounds(
                    veg_context_indexes.get(key), lat_n, lat_s, lon_w, lon_e, pad_deg=0.001
                )
                mask_name = key.replace('_polys', '')
                if local_polys:
                    local_context_masks[mask_name] = _rasterize_polygons(
                        local_polys, lat_n, lat_s, lon_w, lon_e, img_h, img_w
                    )
                else:
                    local_context_masks[mask_name] = None

            if local_context_masks['residential'] is None:
                local_residential_roads = _roads_for_bounds(
                    osm_residential_index, lat_n, lat_s, lon_w, lon_e, pad_deg=0.001
                )
                residential_mask, _res_source = _build_residential_context_mask(
                    None, local_residential_roads, lat_n, lat_s, lon_w, lon_e, img_h, img_w, mpp
                )
                local_context_masks['residential'] = residential_mask

            local_tree_rows = _roads_for_bounds(
                tree_row_index,
                lat_n, lat_s, lon_w, lon_e, pad_deg=0.001,
            )
            if local_tree_rows:
                tree_row_px = max(1, int(round(TREE_ROW_WIDTH_M / max(mpp, 1e-6))))
                local_context_masks['tree_row'] = _rasterize_ways_constant_width(
                    local_tree_rows, lat_n, lat_s, lon_w, lon_e, img_h, img_w, tree_row_px
                )
            else:
                local_context_masks['tree_row'] = None

            if not disable_cache:
                _save_dds_mask_cache(
                    _mask_cache_file,
                    _mask_cache_key,
                    {
                        'road_excl': road_excl,
                        'bld_excl_mask': bld_excl_mask,
                        'sh_bld_poly_mask': sh_bld_poly_mask,
                        'sh_bld_obj_mask': sh_bld_obj_mask,
                        'forest_excl_mask': forest_excl_mask,
                        'excl_zone_mask': excl_zone_mask,
                        'context_masks': {
                            key: local_context_masks.get(key)
                            for key in (
                                'forest',
                                'woodland_hint',
                                'orchard',
                                'managed',
                                'farmland',
                                'water',
                                'residential',
                                'tree_row',
                            )
                        },
                    },
                )

        if local_context_masks.get('farmland') is not None:
            if local_context_masks['agriculture'] is None:
                local_context_masks['agriculture'] = local_context_masks['farmland']
            else:
                local_context_masks['agriculture'] = cv2.bitwise_or(
                    local_context_masks['agriculture'], local_context_masks['farmland']
                )
        if mesh_water_mask is not None and mesh_water_mask.any():
            local_context_masks['water'] = _or_optional_masks(
                local_context_masks.get('water'), mesh_water_mask
            )

        # Canopy SegFormer misread inside an OSM forest; the exclusions below
        # (mesh water, roads, buildings, airport zones) still cut it back.
        _osm_forest = local_context_masks.get('forest')
        if seg_extras and _osm_forest is not None and _osm_forest_rescue_enabled():
            _rescue_lut = np.zeros(256, dtype=bool)
            for _rc in OSM_FOREST_RESCUE_CLASSES:
                _rescue_lut[_rc & 0xFF] = True
            rescue = _osm_forest.astype(bool) & _rescue_lut[veg_map.view(np.uint8)]
            if _osm_rescue_rangeland_enabled():
                range_in = _osm_forest.astype(bool) & (veg_map == SEGFORMER.CLASS_RANGELAND)
                if range_in.any():
                    if img is None:
                        img = _load_source_image(fname, _source_mode, _orthophoto_dir)
                    if img is not None:
                        rescue |= range_in & _canopy_look(img, mpp, veg_map.shape)
            if canopy_inside is not None:
                rescue &= ~canopy_inside
            rescue = rescue.astype(np.uint8)
            if rescue.any():
                tree_mask = cv2.bitwise_or(tree_mask, _morph(rescue))

        review_cuts = None
        if _review_dump_enabled():
            cut = cv2.bitwise_and(tree_mask, excl_mask)
            cut_road = (
                cv2.bitwise_and(cut, road_excl) if road_excl is not None
                else np.zeros_like(cut)
            )
            review_cuts = {
                'road': cut_road,
                'other': cv2.bitwise_and(cut, cv2.bitwise_not(cut_road)),
            }

        tree_mask = cv2.bitwise_and(tree_mask, cv2.bitwise_not(excl_mask))
        if review_cuts is not None and canopy_added is not None:
            review_cuts['canopy'] = tree_mask & canopy_added.astype(np.uint8)

        # Regions covered by kept higher-ZL textures emit their forests at the
        # higher ZL; blank them here so trees are not generated twice.
        _covered_fracs = _covered_fracs_by_file.get(fname)
        if _covered_fracs:
            mask_covered_regions(
                tree_mask, covered_rects_to_px(_covered_fracs, img_w, img_h)
            )
        if review_cuts is not None:
            for _cut in review_cuts.values():
                if _covered_fracs:
                    mask_covered_regions(
                        _cut, covered_rects_to_px(_covered_fracs, img_w, img_h)
                    )
            _write_veg_review(
                os.path.join(cache_dir, fname.replace('.dds', '_vegreview.json')),
                img_w, img_h, review_cuts,
            )

        # Runway approaches reaching this texture cap its tree heights.
        height_cap_map = None
        approach_sig = None
        if approach_surfaces:
            _near = APPROACH.surfaces_in(approach_surfaces, lat_n, lat_s, lon_w, lon_e)
            if _near:
                height_cap_map = APPROACH.cap_map(_near, lat_n, lat_s, lon_w, lon_e, img_h, img_w)
                approach_sig = APPROACH.signature(_near) + (forest_copies is not None,)

        ground_polys = []
        if ground_peaks:
            clear = _get_airfield_mask(img_h, img_w).copy()
            if blocked is not None:
                clear |= blocked
            for name in ("water", "managed", "orchard", "farmland"):
                context = local_context_masks.get(name)
                if context is not None:
                    clear |= context > 0
            if _covered_fracs:
                for x0, y0, x1, y1 in covered_rects_to_px(_covered_fracs, img_w, img_h):
                    clear[y0:y1, x0:x1] = True
            sites = WILD.crown_sites(ground_peaks, veg_map, tree_mask, excl_mask, clear,
                                     canopy_maps[0], height_cap_map, mpp)
            ground_polys = _crown_plant_polys(sites, lat_n, lat_s, lon_w, lon_e, lat, lon)
            if ground_polys:
                woody_sig += (hashlib.sha256(repr(ground_polys).encode()).hexdigest(),)
            del clear

        _poly_cache_file = os.path.join(cache_dir, fname.replace('.dds', '_vegpoly.pkl'))
        if leaf_types is not None:
            _asset_mode = 'leaf_type_maps_v1'
        elif simheaven_type_resolver is not None:
            _asset_mode = 'simheaven_closest_v1'
        else:
            _asset_mode = 'simheaven_climate_v1'
        if xp_forest_mapper is not None:
            _asset_mode += '+' + xp_forest_mapper.signature
        _poly_cache_key = _dds_polygon_cache_key(
            fname,
            lat_n,
            lat_s,
            lon_w,
            lon_e,
            img_h,
            img_w,
            veg_cache_stat,
            _mask_cache_key,
            close_px,
            open_px,
            min_area_px,
            simplify_px,
            density_override,
            excl_buffer_m,
            region,
            koppen_code,
            _asset_mode,
            None if leaf_types is not None else simheaven_type_source_path,
            forest_type_sig=(
                leaf_types.signature if leaf_types is not None
                else simheaven_type_sig
            ),
            covered_fracs=_covered_fracs,
            airport_sig=(airport_sig, approach_sig),
            lowzoom_sig=lowzoom_sig if woody_sig is None else (lowzoom_sig, woody_sig),
            density_sig=DENSITY.signature() if tree_prob is not None else None,
        )
        _poly_cached = None
        if not disable_cache:
            _t = time.perf_counter()
            _poly_cached = _load_dds_polygon_cache(_poly_cache_file, _poly_cache_key)
            dt['poly_cache'] = dt.get('poly_cache', 0.0) + (time.perf_counter() - _t)
        if _poly_cached is not None:
            p = list(_poly_cached.get('polygons', ()))
            type_counts_out = dict(_poly_cached.get('type_counts', {}) or {})
            return p, type_counts_out, bld_used_inc, bld_missing_inc, dt, _dds_cache_files

        if not tree_mask.any():
            if not disable_cache:
                _save_dds_polygon_cache(_poly_cache_file, _poly_cache_key, ground_polys, {})
            return ground_polys, {}, bld_used_inc, bld_missing_inc, dt, _dds_cache_files

        kwargs = dict(img_w=img_w, img_h=img_h,
                      lat_n=lat_n, lat_s=lat_s, lon_w=lon_w, lon_e=lon_e,
                      tile_lat=lat, tile_lon=lon,
                      m_per_px=mpp, min_area_px=min_area_px,
                      simplify_px=simplify_px,
                      region=region,
                      density_override=density_override,
                      context_masks=local_context_masks,
                      type_counts=None,
                      forest_path_mapper=xp_forest_mapper)
        if _spacing_rules_enabled() and forest_spacing is not None:
            # Gaps whose cause is known: excluded ground, land-cover classes
            # that are clearly not tree, and flat canopy on canopy textures.
            _gap_lut = np.zeros(256, dtype=bool)
            for _gc in GAP_CERTAIN_CLASSES:
                _gap_lut[_gc & 0xFF] = True
            gap_certain = excl_mask.astype(bool) | _gap_lut[veg_map.view(np.uint8)]
            if lowzoom_tree is not None and canopy_added is None:
                gap_certain |= ~lowzoom_tree.astype(bool)
            if canopy_inside is not None:
                seg_gate = _canopy_seg_min_h() or CANOPY_SEG_MIN_H_M
                gap_certain |= canopy_inside & ~CANOPY.tree_mask(canopy_maps, (img_h, img_w), seg_gate)
            kwargs['forest_spacing'] = forest_spacing
            kwargs['gap_certain'] = gap_certain
        if canopy_maps is not None and (
            (_tree_sizes_enabled() and _point_trees_enabled()) or forest_heights is not None
        ):
            kwargs['canopy_height'] = cv2.resize(
                canopy_maps[0].astype(np.float32), (img_w, img_h), interpolation=cv2.INTER_LINEAR)
            if forest_heights is not None:
                kwargs['forest_heights'] = forest_heights
                flat_unknown = (~canopy_inside if canopy_inside is not None
                                else np.ones(tree_mask.shape, bool))
                if _forest_stands_enabled():
                    kwargs['forest_height_map'] = _forest_stand_height_map(
                        kwargs['canopy_height'], tree_mask, mpp, flat_unknown=flat_unknown,
                        seed=STANDS.texture_seed(fname))
                    kwargs['forest_stands'] = True
                else:
                    kwargs['forest_height_map'] = _forest_height_map(
                        kwargs['canopy_height'], tree_mask, mpp, flat_unknown=flat_unknown)
        if height_cap_map is not None:
            kwargs['height_cap_map'] = height_cap_map
            kwargs['forest_heights'] = forest_copies
        if tree_prob is not None:
            if img is None:
                _t = time.perf_counter()
                img = _load_source_image(fname, _source_mode, _orthophoto_dir)
                dt['dds_load'] = dt.get('dds_load', 0.0) + (time.perf_counter() - _t)
            if img is not None:
                _t = time.perf_counter()
                kwargs['density_cover'] = DENSITY.cover_map(
                    img, tree_prob, tree_mask, mpp, not_ground=veg_map == SEGFORMER.CLASS_WATER)
                dt['density'] = dt.get('density', 0.0) + (time.perf_counter() - _t)
        if _summer_leaves_enabled() and forest_copies is not None:
            kwargs['summer_leaves'] = forest_copies
        if _forest_edges_enabled() and forest_copies is not None:
            kwargs['forest_edges'] = forest_copies
            kwargs['forest_extent'] = tree_mask > 0
            kwargs['edge_width'] = _edge_width_map(
                tree_mask.shape, mpp,
                int.from_bytes(hashlib.sha1(f"veg-edge:{fname}".encode("utf-8")).digest()[:8], "big"))
        if simheaven_type_source_path:
            kwargs['simheaven_type_path'] = simheaven_type_source_path
        if simheaven_type_resolver is not None:
            kwargs['simheaven_type_resolver'] = simheaven_type_resolver
        dds_seed = int.from_bytes(
            hashlib.sha1(f"veg-poly:{fname}".encode("utf-8")).digest()[:8],
            "big",
        )
        dds_rng = np.random.default_rng(dds_seed)
        kwargs['rng'] = dds_rng
        dds_type_counts = {}
        kwargs['type_counts'] = dds_type_counts

        if leaf_types is not None:
            _t = time.perf_counter()
            zone = leaf_types.zone_for_texture(lat_n, lat_s, lon_w, lon_e, img_h, img_w)
            dt['leaf_type'] = dt.get('leaf_type', 0.0) + (time.perf_counter() - _t)
            _t = time.perf_counter()
            p = []
            for code, for_path in LEAF_TYPE.CODE_PATHS:
                part = np.where(zone == code, tree_mask, 0).astype(np.uint8)
                if part.any():
                    part_kwargs = dict(kwargs, simheaven_type_path=for_path,
                                       simheaven_type_resolver=None)
                    if kwargs.get('gap_certain') is not None:
                        # Another leaf type's forest is planted by its own polygon.
                        part_kwargs['gap_certain'] = kwargs['gap_certain'] | (
                            (tree_mask > 0) & (zone != code))
                    p.extend(_process_tree_mask(part, **part_kwargs))
            dt['contours'] = dt.get('contours', 0.0) + (time.perf_counter() - _t)
        else:
            _t = time.perf_counter()
            p = _process_tree_mask(tree_mask, **kwargs)
            dt['contours'] = dt.get('contours', 0.0) + (time.perf_counter() - _t)
        p.extend(ground_polys)
        if not disable_cache:
            _save_dds_polygon_cache(_poly_cache_file, _poly_cache_key, p, dds_type_counts)
        return p, dds_type_counts, bld_used_inc, bld_missing_inc, dt, _dds_cache_files

    def _collect_cpu_result(res):
        nonlocal n_tree, n_bld_excl_used, n_bld_excl_missing, n_done
        p, dds_type_counts, bld_u, bld_m, dt, cache_files = res
        n_tree += len(p)
        polygons.extend(p)
        for veg_type, count in dds_type_counts.items():
            tree_type_counts[veg_type] = tree_type_counts.get(veg_type, 0) + int(count)
        n_bld_excl_used += bld_u
        n_bld_excl_missing += bld_m
        for k, v in dt.items():
            timings[k] = timings.get(k, 0.0) + v
        if disable_cache:
            _remove_cache_files(cache_files)
        n_done += 1
        PROG.emit(ev="items", done=n_done)

    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    cpu_pool = ThreadPoolExecutor(max_workers=cpu_workers, thread_name_prefix="veg-cpu") if cpu_workers > 1 else None
    in_flight = deque()
    try:
        for idx, fname, m in valid_items:
            _dds_cache_files = _dds_cache_paths(fname)
            if disable_cache:
                # Delete stale per-DDS cache before this DDS starts. Keep the
                # building placement cache only until we've consumed it below.
                _pre_dds_cleanup = tuple(
                    path for path in _dds_cache_files
                    if not (bld_excl_m > 0 and path.endswith('_bld.pkl'))
                    and not (reuse_bld_seg and path.endswith(('_veg.npy', '_vegtree.npy', '_vegprob.npy')))
                )
                _remove_cache_files(
                    _pre_dds_cleanup
                )
            til_y_top  = int(m.group(1))
            til_x_left = int(m.group(2))
            zl         = int(m.group(4))
            use_lowzoom = _use_texture_tree_check(zl)

            lat_n, lat_s, lon_w, lon_e = dds_bounds(til_y_top, til_x_left, zl)

            infer_factor = _veg_infer_factor(zl)
            if infer_factor > 1:
                # Not the building pass's map: never wait for or reuse it.
                cache_path = os.path.join(
                    cache_dir, fname.replace('.dds', f'_z{VEG_INFER_MAX_ZL}_veg.npy')
                )
                use_bld_seg = False
            else:
                cache_path = os.path.join(cache_dir, fname.replace('.dds', '_veg.npy'))
                use_bld_seg = reuse_bld_seg
            tree_support_path = SEGFORMER.tree_support_cache_path(cache_path)
            # ZL18+ keeps its SegFormer support and OSM rescue under the merge.
            seg_extras = not use_lowzoom or infer_factor > 1
            want_tree_support = seg_extras and SEGFORMER.tree_support_enabled()
            tree_support = None
            tree_prob_path = SEGFORMER.tree_prob_cache_path(cache_path)
            want_tree_prob = _texture_density_enabled()
            tree_prob = None
            img = None
            veg_map = None
            mesh_water_mask = None
            mesh_water_full = False
            if use_bld_seg:
                _wait_for_bld_seg(cache_path)
            if (not disable_cache or use_bld_seg) and os.path.exists(cache_path):
                _t = time.perf_counter()
                veg_map = _load_shared_npy(cache_path)
                timings['cache_load'] += time.perf_counter() - _t
                img_h, img_w = veg_map.shape[:2]
                _t = time.perf_counter()
                mesh_water_mask = _rasterize_mesh_water_mask(
                    mesh_water_index, lat_n, lat_s, lon_w, lon_e, img_h, img_w
                )
                timings['mesh_water'] += time.perf_counter() - _t
                mesh_water_px = int(np.count_nonzero(mesh_water_mask)) if mesh_water_mask is not None else 0
                mesh_water_full = mesh_water_px == int(img_h * img_w)
                if (
                    not mesh_water_full and
                    bool(np.all(veg_map == SEGFORMER.CLASS_WATER))
                ):
                    veg_map = None
                    try:
                        os.remove(cache_path)
                    except OSError:
                        pass
                    verbose_print(f"  [{idx}/{n_files}] {fname}  (stale all-water cache ignored)", flush=True)
                else:
                    if want_tree_support and not mesh_water_full:
                        tree_support = SEGFORMER.load_tree_support(tree_support_path, veg_map.shape)
                        if tree_support is None:
                            # Class map cached without its tree-support mask: infer again.
                            veg_map = None
                            verbose_print(f"  [{idx}/{n_files}] {fname}  (no tree-support cache; re-inferring)", flush=True)
                    if veg_map is not None and want_tree_prob and not mesh_water_full:
                        tree_prob = SEGFORMER.load_tree_prob(tree_prob_path)
                        if tree_prob is None:
                            veg_map = None
                            verbose_print(f"  [{idx}/{n_files}] {fname}  (no P(tree) cache; re-inferring)", flush=True)
                    if veg_map is not None:
                        print(f"  [{idx}/{n_files}] {fname}  (cached)", flush=True)
            if veg_map is None:
                print(f"  [{idx}/{n_files}] {fname}  (inferring…)", flush=True)
                _t = time.perf_counter()
                img = _load_source_image(fname, _source_mode, _orthophoto_dir)
                if img is None:
                    if disable_cache:
                        _remove_cache_files(_dds_cache_files)
                    n_done += 1
                    PROG.emit(ev="items", done=n_done)
                    continue
                timings['dds_load'] += time.perf_counter() - _t
                img_h, img_w = img.shape[:2]
                _t = time.perf_counter()
                mesh_water_mask = _rasterize_mesh_water_mask(
                    mesh_water_index, lat_n, lat_s, lon_w, lon_e, img_h, img_w
                )
                timings['mesh_water'] += time.perf_counter() - _t
                mesh_water_full = (
                    mesh_water_mask is not None and
                    int(np.count_nonzero(mesh_water_mask)) == int(img_h * img_w)
                )
                if mesh_water_full:
                    veg_map = np.full((img_h, img_w), SEGFORMER.CLASS_WATER, dtype=np.int8)
                    verbose_print(f"    {fname}: mesh water full; inference skipped", flush=True)
                else:
                    if model is None:
                        model, proc, device = SEGFORMER.load_vegetation_model(device)
                    _t = time.perf_counter()
                    if want_tree_prob:
                        veg_map, tree_support, tree_prob = SEGFORMER.run_inference_downscaled(
                            model, device, img, proc, tree_support=want_tree_support,
                            factor=infer_factor, tree_prob=True,
                        )
                    elif want_tree_support:
                        veg_map, tree_support = SEGFORMER.run_inference_downscaled(
                            model, device, img, proc, tree_support=True,
                            factor=infer_factor,
                        )
                    else:
                        veg_map = SEGFORMER.run_inference_downscaled(
                            model, device, img, proc, factor=infer_factor
                        )
                    timings['inference'] += time.perf_counter() - _t
                if not disable_cache and not mesh_water_full:
                    np.save(cache_path, veg_map)
                    if tree_support is not None:
                        SEGFORMER.save_tree_support(tree_support_path, tree_support)
                    if tree_prob is not None:
                        SEGFORMER.save_array_atomic(tree_prob_path, tree_prob)

            # ZL18+ textures: canopy height from the ortho, which decides the trees
            # inside airport boundaries and sizes them everywhere.
            canopy_maps = None
            canopy_path = os.path.join(cache_dir, fname.replace('.dds', '_vegcanopy.npy'))
            if infer_factor > 1 and _canopy_enabled() and not mesh_water_full:
                if not disable_cache and os.path.exists(canopy_path):
                    canopy_maps = np.load(canopy_path)
                    if canopy_maps.ndim != 3 or canopy_maps.shape[0] != 1 + len(CANOPY.LEVELS_M):
                        canopy_maps = None   # heights-only cache from before the confidence maps
                if canopy_maps is None:
                    if not canopy_tried:
                        canopy_tried = True
                        canopy_model = CANOPY.CanopyModel.load(CANOPY.default_model_dir(cache_dir))
                    if canopy_model is not None:
                        if img is None:
                            img = _load_source_image(fname, _source_mode, _orthophoto_dir)
                        if img is not None:
                            _t = time.perf_counter()
                            try:
                                canopy_maps = canopy_model.maps(img, zl)
                            except Exception as exc:
                                print(f"    [Canopy] {fname}: failed ({exc}); SegFormer trees "
                                      f"for the rest of this tile", flush=True)
                                canopy_model = None
                            timings['canopy'] += time.perf_counter() - _t
                            if canopy_maps is not None and not disable_cache:
                                np.save(canopy_path, canopy_maps)
                # Relief from real heights (O4_Height_Relief, after the overlays).
                HRELIEF.save_canopy_sidecar(cache_dir, fname, canopy_maps)

            # Enlarged-image support up to ZL16, unless the texture tree check covers the texture.
            upscale_trees = None
            upscale_path = os.path.join(cache_dir, fname.replace('.dds', '_veg2x.npy'))
            if (not use_lowzoom and zl <= UPSCALE_MAX_ZL and infer_factor == 1 and _upscale_gap_trees_enabled()
                    and not mesh_water_full):
                if not disable_cache and os.path.exists(upscale_path):
                    upscale_trees = SEGFORMER.load_tree_support(upscale_path, veg_map.shape)
                if upscale_trees is None:
                    if img is None:
                        img = _load_source_image(fname, _source_mode, _orthophoto_dir)
                    if img is not None:
                        if model is None:
                            model, proc, device = SEGFORMER.load_vegetation_model(device)
                        # Skip 2x patches wholly inside already-tree, mesh-water, or
                        # higher-ZL-covered areas: 2x only ORs into tree_raw and clears
                        # non-tree excl_raw, so those regions never change the output.
                        _up_skip = (veg_map == SEGFORMER.CLASS_TREE)
                        if tree_support is not None:
                            _up_skip = _up_skip | tree_support
                        if mesh_water_mask is not None and mesh_water_mask.any():
                            _up_skip = _up_skip | (mesh_water_mask > 0)
                        _up_cov = _covered_fracs_by_file.get(fname)
                        if _up_cov:
                            for _cx0, _cy0, _cx1, _cy1 in covered_rects_to_px(_up_cov, img_w, img_h):
                                _up_skip[_cy0:_cy1, _cx0:_cx1] = True
                        _t = time.perf_counter()
                        upscale_trees = _upscaled_trees(model, device, img, proc, skip_mask=_up_skip)
                        timings['inference'] += time.perf_counter() - _t
                        if upscale_trees.shape != veg_map.shape:
                            upscale_trees = None
                        elif not disable_cache:
                            SEGFORMER.save_tree_support(upscale_path, upscale_trees)

            if disable_cache:
                veg_cache_stat = None
            else:
                try:
                    _veg_st = os.stat(cache_path)
                    veg_cache_stat = (_veg_st.st_mtime_ns, _veg_st.st_size)
                    if tree_support is not None:
                        _ts_st = os.stat(tree_support_path)
                        veg_cache_stat += (_ts_st.st_mtime_ns, _ts_st.st_size)
                    if tree_prob is not None:
                        _tp_st = os.stat(tree_prob_path)
                        veg_cache_stat += (_tp_st.st_mtime_ns, _tp_st.st_size)
                    if canopy_maps is not None:
                        _cn_st = os.stat(canopy_path)
                        veg_cache_stat += (_cn_st.st_mtime_ns, _cn_st.st_size)
                    if upscale_trees is not None:
                        _up_st = os.stat(upscale_path)
                        veg_cache_stat += (_up_st.st_mtime_ns, _up_st.st_size)
                except OSError:
                    veg_cache_stat = None

            cpu_args = (
                fname, zl, use_lowzoom, seg_extras, lat_n, lat_s, lon_w, lon_e,
                img, veg_map, tree_support, tree_prob, canopy_maps, upscale_trees,
                mesh_water_mask, mesh_water_full, veg_cache_stat, _dds_cache_files,
            )
            if cpu_pool is None:
                _collect_cpu_result(_process_dds_cpu(*cpu_args))
            else:
                in_flight.append(cpu_pool.submit(_process_dds_cpu, *cpu_args))
                # Bound in-flight textures to keep peak RAM proportional to cpu_workers.
                while len(in_flight) >= cpu_workers:
                    _collect_cpu_result(in_flight.popleft().result())
        while in_flight:
            _collect_cpu_result(in_flight.popleft().result())
    finally:
        if cpu_pool is not None:
            cpu_pool.shutdown(wait=True)

    PROG.emit(ev="items", done=n_textures)
    verbose_print(f"Loaded {len(files)} DDS  ({time.time()-t_inf:.1f}s)  "
          f"climate={region}  "
          f"bld_excl: {n_bld_excl_used} used / {n_bld_excl_missing} missing  "
          f"simh_bld: {n_sh_bld_objs} obj / {n_sh_bld_polys} poly")
    verbose_print(f"Polygons: tree={n_tree}  total={len(polygons)}")
    if tree_type_counts:
        ordered = sorted(tree_type_counts.items(), key=lambda item: (-item[1], item[0]))
        summary = ", ".join(f"{name}={count}" for name, count in ordered)
        verbose_print(f"Tree types: {summary}")

    def _drop_legacy_grass():
        # Builds before the grass pack existed kept grass in the tree pack;
        # its files go once the tree DSF that referenced them is replaced.
        # (Grass is its own step now: O4_Grass_Overlay.run.)
        try:
            import O4_Grass_Overlay as GRASS
            GRASS.remove_tile_assets(_pack_dir_of(out_dsf), lat, lon)
        except Exception:
            pass

    if not polygons:
        # A processed tile with nothing to plant must not keep a tile-wide
        # exclusion alive: with no generated trees of our own, excluding the
        # lower layers would leave the tile bare. Drop any managed overlay we
        # wrote earlier and tell the caller to undo the rest of the workflow.
        print("No tree polygons — skipping tree DSF write.")
        status['outcome'] = 'empty'
        status['needs_reconcile'] = True
        if out_dsf and os.path.exists(out_dsf):
            try:
                os.remove(out_dsf)
                print(f"Removed stale generated overlay {out_dsf}")
                status['removed_stale_overlay'] = True
            except OSError as exc:
                print(f"Could not remove stale generated overlay {out_dsf}: {exc}")
                status['outcome'] = 'failed'
                status['error'] = f"stale overlay not removable: {exc}"
        if status['outcome'] == 'empty':
            _drop_legacy_grass()
        write_generation_status(status_path, status)
        _print_tile_summary(n_tree)
        return 0

    # ── Write DSF ────────────────────────────────────────────────────────────
    # Compile to a temporary file beside the target and swap it in only once it
    # has been validated, so a DSFTool failure leaves the tile's previous
    # overlay exactly as it was instead of destroying it.
    os.makedirs(os.path.dirname(os.path.abspath(out_dsf)), exist_ok=True)
    txt_path = out_dsf.replace('.dsf', '_veg.txt')
    tmp_dsf = out_dsf + '.tmp'

    if tropics_evergreen and forest_copies is not None:
        polygons, n_evergreen = _evergreen_in_tropics(polygons, forest_copies)
        if n_evergreen:
            print(f"  [ForestHeights] {n_evergreen} tropical tree polygon(s) planted evergreen "
                  f"(no autumn colours)", flush=True)
    if forest_copies is not None and _merge_rare_copies_enabled():
        n_copies = len({p for p, _d, _r in polygons})
        polygons, merged = _merge_rare_copies(polygons, lat + 0.5)
        if merged:
            print(f"  [ForestHeights] {len(merged)} rarely used forest copies merged into a "
                  f"close one ({n_copies} -> {n_copies - len(merged)} forests to load)", flush=True)
    for_paths = sorted(set(p for p, _, _ in polygons))
    banded = [p for p in for_paths if p.startswith(FOREST_HEIGHTS.VIRTUAL_PREFIX)]
    if banded and not (forest_copies is not None and forest_copies.ensure(banded)):
        # No pack to plant them from: measured bands fall back to their
        # full-height originals; approach caps and edge thickets leave those trees out.
        capped = {p for p in banded if FOREST_HEIGHTS.needs_pack(p)}
        n_before = len(polygons)
        polygons = [(FOREST_HEIGHTS.source_path(p), d, r) for p, d, r in polygons if p not in capped]
        if capped:
            print(f"  [ForestHeights] no {FOREST_HEIGHTS.PACK_NAME}: "
                  f"{n_before - len(polygons)} tree polygon(s) under runway approaches "
                  f"or along forest edges left out", flush=True)
        for_paths = sorted(set(p for p, _, _ in polygons))
    elif banded:
        n_cap = sum(1 for p in banded if (FOREST_HEIGHTS.parse_virtual(p) or ("", "h"))[1] == "c")
        n_edge = sum(1 for _p, _d, _r in polygons if FOREST_HEIGHTS.is_mantle(_p))
        if n_edge:
            print(f"  [ForestHeights] {n_edge} forest edge thicket polygon(s)", flush=True)
        print(f"  [ForestHeights] {len(banded)} forest copies from {FOREST_HEIGHTS.PACK_NAME}"
              f" ({n_cap} for runway approaches)", flush=True)
    for_idx   = {p: i for i, p in enumerate(for_paths)}
    lat_i = int(math.floor(lat)); lon_i = int(math.floor(lon))

    _t = time.perf_counter()
    with open(txt_path, 'w', buffering=1 << 20) as f:
        f.write("PROPERTY sim/planet earth\n")
        f.write("PROPERTY sim/overlay 1\n")
        f.write(f"PROPERTY sim/west  {lon_i}\n")
        f.write(f"PROPERTY sim/east  {lon_i + 1}\n")
        f.write(f"PROPERTY sim/south {lat_i}\n")
        f.write(f"PROPERTY sim/north {lat_i + 1}\n")
        if exclude_lower_forests:
            # One rectangle over the whole degree square. X-Plane applies an
            # exclusion to the DSFs below this overlay in scenery_packs.ini and
            # never to the DSF carrying it, so our own trees survive it.
            f.write(
                f"PROPERTY {FOREST_EXCLUSION_PROPERTY_KEYS[0]} {exclusion_value}\n"
            )
        f.write("\n")
        for p in for_paths:
            f.write(f"POLYGON_DEF {p}\n")
        f.write("\n")
        n_capped = n_dropped = 0
        for fpath, dsf_den, ring in polygons:
            f.write(f"BEGIN_POLYGON {for_idx[fpath]} {dsf_den} 2\n")
            if dsf_den >= POINT_MODE:
                _write_point_windings(f, ring)
            else:
                outline = _thinned_ring(ring)
                _write_winding(f, outline)
                holes, dropped = _capped_holes(getattr(ring, 'holes', ()), len(outline))
                if dropped:
                    n_capped += 1
                    n_dropped += dropped
                for hole in holes:
                    _write_winding(f, list(hole))
            f.write("END_POLYGON\n")
    timings['dsf_text'] += time.perf_counter() - _t
    if n_capped:
        print(f"  [Veg] {n_capped} forest(s) had more clearings than a DSF polygon holds; "
              f"{n_dropped} smallest left as forest", flush=True)

    verbose_print(f"DSF text → {txt_path}  ({len(for_paths)} unique .for defs)")

    _t = time.perf_counter()
    try:
        if os.path.exists(tmp_dsf):
            os.remove(tmp_dsf)
    except OSError:
        pass
    ok = SEGFORMER.compile_dsf(txt_path, tmp_dsf)
    if ok:
        problem = validate_compiled_overlay(
            tmp_dsf, exclusion_value if exclude_lower_forests else None
        )
        if problem:
            ok = False
            print(f"Compiled DSF rejected: {problem}")
    timings['dsf_compile'] += time.perf_counter() - _t
    if ok:
        os.replace(tmp_dsf, out_dsf)
        print(f"DSF compiled → {out_dsf}")
        _drop_legacy_grass()
        if exclude_lower_forests:
            verbose_print(f"Tile forest replacement installed: "
                  f"{FOREST_EXCLUSION_PROPERTY_KEYS[0]} {exclusion_value}")
        status['outcome'] = 'ok'
        status['compiled'] = True
        status['installed'] = True
        status['embedded_tree_cleanup_allowed'] = exclude_lower_forests
        status['needs_reconcile'] = not exclude_lower_forests
        try: os.remove(txt_path)
        except: pass
    else:
        print(f"DSFTool failed — text file kept at {txt_path}")
        print("Previous generated overlay left untouched.")
        try:
            if os.path.exists(tmp_dsf):
                os.remove(tmp_dsf)
        except OSError:
            pass
        status['outcome'] = 'compile_failed'
        status['error'] = 'DSFTool could not produce a valid overlay'
        status['text_path'] = txt_path
    status['polygons'] = len(polygons)
    write_generation_status(status_path, status)

    verbose_print(
        "[Veg timing] "
        f"scenery_parse={timings['scenery_parse']:.1f}s  "
        f"cache_load={timings['cache_load']:.1f}s  "
        f"mask_cache={timings['mask_cache']:.1f}s  "
        f"poly_cache={timings['poly_cache']:.1f}s  "
        f"dds_load={timings['dds_load']:.1f}s  "
        f"inference={timings['inference']:.1f}s  "
        f"mesh_water={timings['mesh_water']:.1f}s  "
        f"road_excl={timings['road_excl']:.1f}s  "
        f"bld_excl={timings['bld_excl']:.1f}s  "
        f"forest_excl={timings['forest_layer_excl']:.1f}s  "
        f"excl_zones={timings['excl_zones']:.1f}s  "
        f"leaf_type={timings['leaf_type']:.1f}s  "
        f"contours={timings['contours']:.1f}s  "
        f"dsf_text={timings['dsf_text']:.1f}s  "
        f"dsf_compile={timings['dsf_compile']:.1f}s  "
        f"bld_wait={timings['bld_wait']:.1f}s  "
        f"canopy={timings['canopy']:.1f}s  "
        f"lowzoom_rgb={timings['lowzoom']:.1f}s woody_rgb={timings['woody']:.1f}s "
        f"density={timings['density']:.1f}s"
    )

    _print_tile_summary(n_tree)
    return len(polygons)


# ── Entry point ───────────────────────────────────────────────────────────────
def parse_args():
    """Parse CLI arguments for vegetation overlay generation."""
    ap = argparse.ArgumentParser(description='Vegetation overlay generator')
    ap.add_argument('tex_dir')
    ap.add_argument('lat',  type=float)
    ap.add_argument('lon',  type=float)
    ap.add_argument('out_dsf', nargs='?', default=None)
    ap.add_argument('--cache-dir',  default=None)
    ap.add_argument('--close-m',    type=float, default=CLOSE_M,     dest='close_m')
    ap.add_argument('--open-m',     type=float, default=OPEN_M,      dest='open_m')
    ap.add_argument('--min-area',   type=float, default=MIN_AREA_M2, dest='min_area')
    ap.add_argument('--simplify',   type=float, default=SIMPLIFY_M,  dest='simplify')
    ap.add_argument('--density',    type=float, default=None,
                    help='Override DSF density 0.0–1.0 for all polygons')
    ap.add_argument('--res-m',      type=float, default=None, dest='res_m',
                    help='Downsample veg_map to this resolution in m/px before processing '
                         '(default: native DDS resolution ~2m). Use 5–10 to reduce polygon count.')
    ap.add_argument('--excl-buffer-m', type=float, default=EXCL_BUFFER_M, dest='excl_buffer_m',
                    help='Dilation buffer in metres around SegFormer buildings/roads before '
                         'excluding from tree mask (default: %(default)sm)')
    ap.add_argument('--osm-roads', default=None, dest='osm_roads',
                    help='Path to *_big_roads.osm.bz2 (auto-discovered from tex_dir if omitted)')
    ap.add_argument('--custom-scenery-dir', default=None,
                    help='Configured X-Plane Custom Scenery directory used to locate simHeaven.')
    ap.add_argument('--no-simheaven', action='store_true', dest='no_simheaven',
                    help='Skip simHeaven X-World network road exclusion')
    ap.add_argument('--no-avoid-simheaven-buildings', action='store_true',
                    dest='no_avoid_simheaven_buildings',
                    help='Do not exclude simHeaven building footprints/objects from generated vegetation.')
    ap.add_argument('--simheaven-building-buffer-m', type=float, default=10.0,
                    dest='simheaven_building_buffer_m',
                    help='Extra exclusion buffer in metres around simHeaven building footprints/objects.')
    ap.add_argument('--no-avoid-simheaven-forests', action='store_true',
                    dest='no_avoid_simheaven_forests',
                    help='Do not exclude enabled X-World 7-forests polygons.')
    ap.add_argument('--simheaven-forest-buffer-m', type=float, default=0.0,
                    dest='simheaven_forest_buffer_m',
                    help='Extra exclusion buffer in metres around X-World forests.')
    ap.add_argument('--no-simheaven-asset-proximity', action='store_true',
                    dest='no_simheaven_asset_proximity',
                    help='Use climate assets instead of the nearest X-World tree family.')
    ap.add_argument('--exclude-lower-forests', action='store_true',
                    dest='exclude_lower_forests',
                    help='Replace lower-priority forests across the WHOLE one-degree '
                         'tile by writing sim/exclude_for into the generated DSF, '
                         'including where no trees are generated. Forces forest-overlap '
                         'avoidance off for this run.')
    ap.add_argument('--status-path', default=None, dest='status_path',
                    help='Write a JSON summary of how this run ended to this path.')
    ap.add_argument('--no-avoid-gfv2', action='store_true', dest='no_avoid_gfv2',
                    help='Legacy no-op retained for command-line compatibility.')
    ap.add_argument('--gfv2-buffer-m', type=float, default=0.0, dest='gfv2_buffer_m',
                    help='Legacy no-op retained for command-line compatibility.')
    ap.add_argument('--gfv2-asset-proximity', action='store_true',
                    dest='gfv2_asset_proximity',
                    help='Legacy no-op retained for command-line compatibility.')
    ap.add_argument('--no-leaf-type-maps', action='store_true', dest='no_leaf_type_maps',
                    help='Choose broadleaf/conifer/mixed from the nearest simHeaven forest '
                         'instead of the HRL / GLC_FCS30D / CGLS leaf-type maps.')
    ap.add_argument('--leaf-type-cache-dir', default=None, dest='leaf_type_cache_dir',
                    help='Shared leaf-type map cache (default: Overlay_cache/_leaf_type).')
    ap.add_argument('--no-xp-forests', action='store_true', dest='no_xp_forests',
                    help='Emit the simHeaven forest aliases instead of X-Plane 12 '
                         'climate forests (lib/g8).')
    ap.add_argument('--verbose-log', action='store_true',
                    help='Show setup, scenery, cache and timing diagnostics')
    ap.add_argument('--no-viz',     action='store_true')
    return ap.parse_args()


def main():
    """Run the vegetation overlay CLI."""
    args = parse_args()
    o4xp_root = os.path.dirname(os.path.dirname(os.path.dirname(args.tex_dir)))
    lat_i = int(args.lat); lon_i = int(args.lon)
    lat_g = int(math.floor(args.lat / 10)) * 10
    lon_g = int(math.floor(args.lon / 10)) * 10
    lat_s = f"{'+' if lat_i >= 0 else '-'}{abs(lat_i):02d}"
    lon_s = f"{'+' if lon_i >= 0 else '-'}{abs(lon_i):03d}"
    lat_gs = f"{'+' if lat_g >= 0 else '-'}{abs(lat_g):02d}"
    lon_gs = f"{'+' if lon_g >= 0 else '-'}{abs(lon_g):03d}"

    cache_dir = args.cache_dir
    if cache_dir is None:
        cache_dir = os.path.join(
            PCACHE.cache_root(o4xp_root), f'{lat_gs}{lon_gs}', f'{lat_s}{lon_s}'
        )
    os.makedirs(cache_dir, exist_ok=True)

    out_dsf = args.out_dsf
    if out_dsf is None:
        out_dsf = os.path.join(o4xp_root, 'yOrtho4XP_Veg_Overlays',
                               'Earth nav data',
                               f'{lat_gs}{lon_gs}',
                               f'{lat_s}{lon_s}.dsf')
    print(f"Output DSF: {out_dsf}")

    n = run(
        tex_dir          = args.tex_dir,
        lat              = args.lat,
        lon              = args.lon,
        out_dsf          = out_dsf,
        cache_dir        = cache_dir,
        close_m          = args.close_m,
        open_m           = args.open_m,
        min_area_m2      = args.min_area,
        simplify_m       = args.simplify,
        make_viz         = not args.no_viz,
        verbose_log      = args.verbose_log,
        density_override = args.density,
        res_m            = args.res_m,
        excl_buffer_m    = args.excl_buffer_m,
        osm_roads_path   = args.osm_roads,
        use_simheaven    = not args.no_simheaven,
        custom_scenery_dir = args.custom_scenery_dir,
        avoid_simheaven_buildings = not args.no_avoid_simheaven_buildings,
        simheaven_building_buffer_m = args.simheaven_building_buffer_m,
        avoid_simheaven_forests = not args.no_avoid_simheaven_forests,
        simheaven_forest_buffer_m = args.simheaven_forest_buffer_m,
        use_simheaven_asset_proximity = not args.no_simheaven_asset_proximity,
        exclude_lower_forests = args.exclude_lower_forests,
        status_path      = args.status_path,
        avoid_gfv2       = False,
        gfv2_buffer_m    = 0.0,
        use_gfv2_asset_proximity = False,
        use_leaf_type_maps = not args.no_leaf_type_maps,
        leaf_type_cache_dir = args.leaf_type_cache_dir,
        use_xp_forests = not args.no_xp_forests,
    )
    return n


if __name__ == '__main__':
    main()
