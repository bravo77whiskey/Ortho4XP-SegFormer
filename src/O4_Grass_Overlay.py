"""3-d grass around airports, coloured from the ortho underneath.

A build step of its own (run(), started by O4_Overlay_Pipeline.process_grass_tile):
GrassTile finds the textures an airport zone reaches, takes their SegFormer
class maps -- the vegetation overlay's cached ones when they are there, else
it infers them itself -- builds the grass and writes it to a DSF of its own in
yOrtho4XP_Grass_Overlays, a pack apart from the trees: placed above exclusion
zones meant for trees (and above the tree pack, whose tile-wide forest
exclusion would otherwise remove it), the grass stays when the trees go.

Where grass grows, per pixel:
  * SegFormer vegetation (rangeland, tree, agriculture) unless the ortho looks
    built (grey, very bright or roof-coloured), plus clearly green pixels that
    SegFormer put in a non-vegetation class;
  * the Koppen regime decides how much the ortho must show -- desert: green
    only; steppe: non-green vegetation becomes sparse grass;
  * never on airport pavement -- apt.dat runways with their blast pads and
    shoulders, helipads, taxiways and aprons, plus the draped pavement
    polygons in the airport pack's own DSF -- or on the simHeaven road/rail
    network; outlines simplified across pavement are traced again finely;
  * only inside airport zones: each airport's apt.dat boundary, or without
    one a circle to its furthest pavement point, grown by a buffer -- or
    anywhere in the tile with full_tile set.

Colour: one k-means palette per tile over a grid of the ortho's Lab (4 m at
the default colour detail of 8 m), smoothed over grass only; each palette colour is its own .for with its own
small texture (a shared atlas bled neighbouring colours into the blades at
coarse mips).  Geometry (varied_tufts): five tuft types -- lawn, clover, meadow,
tussock, seed heads -- in noise-driven patches, built to the triangle count of
the classic tuft (24 blades to 110 m, 10 wider ones to 220 m) at each level,
then an empty mesh to 230 m, so the draw-distance edge is a mesh-to-mesh fade;
the mandatory billboard is fully transparent.

Per-texture work runs in a process pool (the step's subprocess is started
with ``python -c``, so spawned workers import only this module).
"""

import concurrent.futures as CF
import io
import math
import os
import shutil
import time
import zlib
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

import O4_Addon_Orthos as AO
import O4_Apt_Pavement as APT
import O4_Approach_Heights as APPROACH
import O4_Wild_Plants as WILD

VEG_CLASSES = (2, 5, 7)                 # rangeland, tree, agriculture
SOFT_CLASSES = (0, 1, 3, 255)           # background, bareland, developed, no class (-1 as uint8)
MAX_RING_PTS = 8000                     # same per-winding cap as the vegetation overlay
MAX_HOLES = 253                         # DSF: a polygon holds at most 254 windings
TEX_W, TEX_H = 16, 64
BILLBOARD_TEX = "bb_empty.png"
# Varied tufts: every blade in the palette colour, shaded root to tip and
# across its width.  Blades lighter or darker than the rest (straw, sunlit,
# deep green) read as bright or dark speckle from afar, even a few of them.
VTEX_W = 16

# Half-widths (m) per simHeaven network type: the carriageway X-Plane draws
# plus about a metre -- the vegetation overlay's table for trees.  Untyped
# 'network' segments are power lines and cableways: not excluded.
ROAD_HALF_WIDTH_M = {
    'motorway': 13, 'trunk': 10, 'motorway_link': 6,
    'primary': 8, 'secondary': 6, 'residential': 4, 'service': 3, 'rail': 4,
}


DEFAULT_COLOUR_DETAIL_M = 8.0

PACK_NAME = "yOrtho4XP_Grass_Overlays"

# The vegetation overlay reads ZL18+ textures shrunk to ZL17 scale (its
# VEG_INFER_MAX_ZL) and caches that class map as <stem>_z17_veg.npy; up to
# ZL17 the map is <stem>_veg.npy.  Grass reuses those caches and, without
# them, infers the same way.
INFER_MAX_ZL = 17


@dataclass
class GrassSettings:
    """colour_detail_m sets how small a patch of differently coloured grass
    keeps its own colour; the colour grid, colour smoothing, majority clean-up
    window, smallest colour piece and outline tolerance all scale with it.
    At the default 8 m they are 4 m / 8 m / 9 m / 50 m2 / 3 m.  Below 2.4 m
    the mask resolution follows too (down to the texture's own pixels)."""
    airport_buffer_m: float = 500.0     # zone = boundary (or reach circle) grown by this
    full_tile: bool = False             # grass anywhere in the tile, not only in airport zones
    colour_detail_m: float = DEFAULT_COLOUR_DETAIL_M
    min_m2: float = 50.0                # smallest grass patch
    k: int = 64                         # palette size
    green_chroma: float = 10.0
    sparse_density: float = 0.25        # DSF density of sparse (steppe) grass
    pave_buffer_m: float = 2.0
    addon_orthos: bool = True           # see the photos scenery packs drape over the ortho
    varied_tufts: bool = True           # several tuft types in patches (False: the classic tuft)
    two_sided_blades: bool = False      # blade triangles written with both windings
    workers: int = 0                    # 0 = max(2, min(8, cores - 4))
    wild_plants: bool = False           # XP12 ground vegetation on rough grass

    @property
    def _scale(self):
        return max(0.05, float(self.colour_detail_m)) / DEFAULT_COLOUR_DETAIL_M

    @property
    def coarse_m(self):                 # colour grid
        return 4.0 * self._scale

    @property
    def sigma_m(self):                  # colour smoothing over grass
        return 8.0 * self._scale

    @property
    def win_m(self):                    # colour clean-up (majority) window
        return 9.0 * self._scale

    @property
    def piece_m2(self):                 # smallest piece of one colour (and hole in it)
        return min(self.min_m2, 50.0 * self._scale ** 2)

    @property
    def simplify_m(self):               # outline tolerance
        return min(3.0, 3.0 * self._scale)

    @property
    def fine_m(self):                   # mask resolution (finer textures are downsampled)
        return min(1.2, self.coarse_m)


@dataclass
class Geometry:
    """Detail levels: (far_m, blades, segments, width_scale); a 0-blade level
    is an empty mesh.  The distances are the grass's LOD and stay fixed.

    varied: several tuft types (see TUFT_TYPES) in noise-driven patches, built
    to the triangle count the classic tuft has at each level; classic: one
    24-blade tuft in three sizes.

    two_sided: every blade triangle written with both windings, in case
    X-Plane's 3-d forest shader culls back faces.  It does not seem to (its
    own trees are one-sided, and RCKH looked the same either way); one-sided
    halves the grass triangles, 55 -> 59 fps there."""
    tiers: list = field(default_factory=lambda: [(110.0, 24, 3, 1.0), (220.0, 10, 2, 2.2), (230.0, 0, 1, 1.0)])
    # At distance even a shaded root can show as a dark dot against the ortho.
    contrast: list = field(default_factory=lambda: [1.0, 0.0, 0.0])
    wind: list = field(default_factory=lambda: [1.0, 1.0, 0.0])
    tip: list = field(default_factory=lambda: [0.25, 0.25, 0.25])
    height: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    spacing: float = 1.0
    shadows: bool = False
    varied: bool = True
    two_sided: bool = False


# ── projection ───────────────────────────────────────────────────────────────
def merc_y(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def inv_merc(y):
    return np.degrees(2 * np.arctan(np.exp(y)) - np.pi / 2)


def footprint_bbox(til_y, til_x, zl):
    """(lat_s, lon_w, lat_n, lon_e) of an Ortho4XP 16x16-tile texture."""
    def g2w(tx, ty):
        rx = tx / (2 ** (zl - 1)) - 1
        ry = 1 - ty / (2 ** (zl - 1))
        return 360 / math.pi * math.atan(math.exp(math.pi * ry)) - 90, rx * 180
    lat_n, lon_w = g2w(til_x, til_y)
    lat_s, lon_e = g2w(til_x + 16, til_y + 16)
    return [lat_s, lon_w, lat_n, lon_e]


def _to_px(lons, lats, bbox, h, w):
    lat_s, lon_w, lat_n, lon_e = bbox
    ym_n, ym_s = merc_y(lat_n), merc_y(lat_s)
    x = (np.asarray(lons) - lon_w) / (lon_e - lon_w) * w
    y = (ym_n - merc_y(np.asarray(lats))) / (ym_n - ym_s) * h
    return np.stack([x, y], -1).round().astype(np.int32)


def fine_factor(mpp, fine_m):
    """Power-of-two downsampling that brings mpp up to about fine_m."""
    return 2 ** max(0, int(round(math.log2(max(1.0, fine_m / mpp)))))


def lab2rgb(lab):
    lab = np.asarray(lab, np.float32).reshape(-1, 1, 3)
    return (np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1) * 255).round().astype(np.uint8).reshape(-1, 3)


# ── where grass grows ────────────────────────────────────────────────────────
def _lab_blur(L, mpp):
    """The ortho's Lab on a ~1 m blur, as (l, a, b) planes."""
    Ls = cv2.GaussianBlur(L, (0, 0), max(0.5, 1.0 / mpp))
    return Ls[..., 0], Ls[..., 1], Ls[..., 2]


def _hue_between(a, b, lo_deg, hi_deg):
    """Lab hue in [lo, hi] (span under 180 deg) without arctan: the colour
    vector lies counter-clockwise of the lo direction and clockwise of hi."""
    lo, hi = math.radians(lo_deg), math.radians(hi_deg)
    return ((math.cos(lo) * b - math.sin(lo) * a) >= 0) & ((a * math.sin(hi) - b * math.cos(hi)) >= 0)


def colour_ground_mask(L, mpp, lab=None):
    """'Not obviously built' from the ortho alone: grey low-chroma, very bright
    and roof-coloured (red/orange < 60 deg, blue > 200 deg) pixels are built."""
    l, a, b = lab if lab is not None else _lab_blur(L, mpp)
    c2 = a * a + b * b
    built = ((c2 < 64) & (l > 25)) | (l > 72) | ((c2 > 196) & ~_hue_between(a, b, 60, 200))
    r = max(1, int(round(1.5 / mpp)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    built = cv2.morphologyEx(built.astype(np.uint8), cv2.MORPH_CLOSE, ker)
    return cv2.morphologyEx(1 - built, cv2.MORPH_OPEN, ker).astype(bool)


def green_mask(L, mpp, chroma=10.0, lab=None):
    """Clearly green: Lab hue 95-170 deg, chroma >= chroma, not black."""
    l, a, b = lab if lab is not None else _lab_blur(L, mpp)
    return _hue_between(a, b, 95, 170) & ((a * a + b * b) >= chroma * chroma) & (l >= 20)


_VEG_LUT = np.zeros(256, bool)
_VEG_LUT[list(VEG_CLASSES)] = True
_SOFT_LUT = np.zeros(256, bool)
_SOFT_LUT[list(SOFT_CLASSES)] = True


def fused_grass(L, cls, mpp, climate, green_chroma=10.0):
    """Returns (grass, sparse) masks; cls is the uint8 SegFormer class map."""
    lab = _lab_blur(L, mpp)
    ground = colour_ground_mask(L, mpp, lab)
    green = green_mask(L, mpp, green_chroma, lab)
    del lab
    grass = ground & (_VEG_LUT[cls] | (_SOFT_LUT[cls] & green))
    sparse = np.zeros_like(grass)
    if climate.startswith("BW"):
        grass &= green
    elif climate.startswith("BS"):
        sparse = grass & ~green
    return grass, sparse


# ── colour field ─────────────────────────────────────────────────────────────
def block_mean(a, c, hc, wc):
    """Mean of c x c blocks (zero-padded to hc*c x wc*c), via OpenCV area
    resampling (exact for an integer factor).  float32; up to 4 channels."""
    a = np.asarray(a)
    if a.dtype != np.float32:
        a = a.astype(np.float32)
    h, w = a.shape[:2]
    if hc * c != h or wc * c != w:
        a = cv2.copyMakeBorder(a, 0, hc * c - h, 0, wc * c - w, cv2.BORDER_CONSTANT, value=0)
    if c == 1:
        return a
    return cv2.resize(a, (wc, hc), interpolation=cv2.INTER_AREA)


def coarse_colour(L, grass, c, hc, wc, sigma_px):
    """Grass-weighted block means of Lab, then a normalised Gaussian over grass."""
    gm = grass.astype(np.float32)
    lsum, wsum = block_mean(L * gm[..., None], c, hc, wc), block_mean(gm, c, hc, wc)
    wb = cv2.GaussianBlur(wsum, (0, 0), sigma_px)
    return cv2.GaussianBlur(lsum, (0, 0), sigma_px) / np.maximum(wb, 1e-6)[..., None]


def assign(px, centres, chunk=400000):
    """Nearest palette colour via |x|^2 - 2 x.c + |c|^2, in row chunks."""
    c = np.asarray(centres, np.float32)
    cc = (c * c).sum(1)
    out = np.empty(len(px), np.int32)
    for i in range(0, len(px), chunk):
        out[i:i + chunk] = np.argmin(cc[None, :] - 2.0 * (px[i:i + chunk] @ c.T), axis=1)
    return out


def drop_small(mask, min_px):
    """mask without its 8-connected pieces under min_px pixels."""
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_px
    keep[0] = False
    return keep[cc]


def absorb_small(labels, mask, min_cells):
    """Pieces of one colour under min_cells take the colour of the nearest
    larger piece, so they stay grass instead of becoming holes."""
    small = np.zeros(labels.shape, bool)
    for k in np.unique(labels[mask]).tolist():
        _, cc, stats, _ = cv2.connectedComponentsWithStats((labels == k).astype(np.uint8), connectivity=8)
        tiny = stats[:, cv2.CC_STAT_AREA] < min_cells
        tiny[0] = False
        if tiny.any():
            small |= tiny[cc]
    small &= mask
    if not small.any():
        return labels
    known = mask & ~small
    if not known.any():
        return labels
    # Nearest known cell: its index in raster order is the pixel label - 1.
    _, near = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5,
                                              labelType=cv2.DIST_LABEL_PIXEL)
    out = labels.copy()
    out[small] = labels[known][near[small] - 1]
    return out


def mode_filter(labels, mask, win):
    """Majority label in a win x win window, counting on 8/16-bit images."""
    best_n = np.zeros(labels.shape, np.uint16)
    out = labels.copy()
    depth = cv2.CV_16U if win * win > 255 else -1
    one = np.empty(labels.shape, bool)
    gt = np.empty(labels.shape, bool)
    n16 = np.empty(labels.shape, np.uint16)
    for i in np.unique(labels[labels >= 0]).tolist():
        np.equal(labels, i, out=one)
        one &= mask
        n = cv2.boxFilter(one.view(np.uint8), depth, (win, win), normalize=False, borderType=cv2.BORDER_CONSTANT)
        if n.dtype == np.uint16:
            n16 = n
        else:
            np.copyto(n16, n)
        np.greater(n16, best_n, out=gt)
        np.copyto(out, i, where=gt)
        np.maximum(best_n, n16, out=best_n)
    out[~mask] = -1
    return out


# ── exclusions ───────────────────────────────────────────────────────────────
def pavement_mask(pavement, bbox, h, w, mpp, buffer_m=2.0):
    """apt.dat pavement (outer rings filled, holes cleared), grown by buffer_m."""
    lat_s, lon_w, lat_n, lon_e = bbox
    mask = np.zeros((h, w), np.uint8)
    for outer, holes in pavement:
        o = np.asarray(outer)
        if o[:, 0].max() < lon_w or o[:, 0].min() > lon_e or o[:, 1].max() < lat_s or o[:, 1].min() > lat_n:
            continue
        po = _to_px(o[:, 0], o[:, 1], bbox, h, w)
        if not holes:
            cv2.fillPoly(mask, [po], 1)
            continue
        # Holes clear only this polygon: work in its own crop.
        x0, y0 = np.maximum(po.min(0), 0)
        x1, y1 = np.minimum(po.max(0) + 1, (w, h))
        if x1 <= x0 or y1 <= y0:
            continue
        one = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(one, [po - (x0, y0)], 1)
        cv2.fillPoly(one, [_to_px(np.asarray(r)[:, 0], np.asarray(r)[:, 1], bbox, h, w) - (x0, y0)
                           for r in holes], 0)
        mask[y0:y1, x0:x1] |= one
    if mask.any() and buffer_m > 0:
        r = max(1, int(round(buffer_m / mpp)))
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return mask.astype(bool)


class RoadIndex:
    """simHeaven road/rail polylines with bounding boxes, so a texture only
    touches the roads that overlap it."""

    def __init__(self, roads):
        self.pts = [np.asarray(r["pts"], np.float64) for r in roads if r.get("type") in ROAD_HALF_WIDTH_M]
        self.half = np.array([ROAD_HALF_WIDTH_M[r["type"]] for r in roads if r.get("type") in ROAD_HALF_WIDTH_M])
        if self.pts:
            allp = np.concatenate(self.pts)
            starts = np.cumsum([0] + [len(p) for p in self.pts[:-1]])
            self.bb = np.stack([np.minimum.reduceat(allp[:, 0], starts), np.minimum.reduceat(allp[:, 1], starts),
                                np.maximum.reduceat(allp[:, 0], starts), np.maximum.reduceat(allp[:, 1], starts)], 1)
        else:
            self.bb = np.zeros((0, 4))

    def mask(self, bbox, h, w):
        lat_s, lon_w, lat_n, lon_e = bbox
        out = np.zeros((h, w), np.uint8)
        if len(self.bb):
            hit = np.nonzero((self.bb[:, 2] >= lat_s) & (self.bb[:, 0] <= lat_n) &
                             (self.bb[:, 3] >= lon_w) & (self.bb[:, 1] <= lon_e))[0]
            mpp_x = (lon_e - lon_w) * 111320 * math.cos(math.radians(0.5 * (lat_n + lat_s))) / w
            for i in hit.tolist():
                p = self.pts[i]
                cv2.polylines(out, [_to_px(p[:, 1], p[:, 0], bbox, h, w)], False, 1,
                              thickness=max(1, int(round(2 * self.half[i] / mpp_x))))
        return out.astype(bool)


def airport_zone(airports, bbox, hc, wc, mpp_c, buffer_m):
    """Airport zones on a texture's coarse grid: each boundary (or reach circle)
    grown by buffer_m.  Rasterised on a grid padded by the buffer so an airport
    just outside the texture still reaches in."""
    m = int(math.ceil(buffer_m / mpp_c)) + 2
    lat_s, lon_w, lat_n, lon_e = bbox
    seed = np.zeros((hc + 2 * m, wc + 2 * m), np.uint8)
    near_deg = (buffer_m + 20000.0) / 111000.0
    hit = False
    for a in airports:
        if a.lat < lat_s - near_deg or a.lat > lat_n + near_deg or a.lon < lon_w - near_deg or a.lon > lon_e + near_deg:
            continue
        hit = True
        if a.boundaries:
            for outer, _ in a.boundaries:
                o = np.asarray(outer)
                cv2.fillPoly(seed, [_to_px(o[:, 0], o[:, 1], bbox, hc, wc) + m], 1)
        else:
            c = _to_px(np.array([a.lon]), np.array([a.lat]), bbox, hc, wc)[0] + m
            cv2.circle(seed, (int(c[0]), int(c[1])), int(round(a.reach_m / mpp_c)), 1, -1)
    if not hit or not seed.any():
        return np.zeros((hc, wc), bool)
    dist = cv2.distanceTransform((1 - seed).astype(np.uint8), cv2.DIST_L2, 5) * mpp_c
    return (dist <= buffer_m)[m:m + hc, m:m + wc]


def zone_box(a, buffer_m):
    """(lat_s, lon_w, lat_n, lon_e) around an airport zone."""
    pad = buffer_m
    if a.boundaries:
        pts = np.array([p for outer, _ in a.boundaries for p in outer])
        lo0, lo1, la0, la1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()
    else:
        lo0 = lo1 = a.lon
        la0 = la1 = a.lat
        pad += a.reach_m
    dla = pad / 110574.0
    dlo = pad / (111320.0 * math.cos(math.radians(a.lat)))
    return la0 - dla, lo0 - dlo, la1 + dla, lo1 + dlo


# ── X-Plane 12 forest files ──────────────────────────────────────────────────
def build_texture(lab_colour, path, varied=False):
    """Bake shade and veins into one opaque blade per palette colour (row 0 = tip)."""
    L, a, b = lab_colour
    width = VTEX_W if varied else TEX_W
    yy, xx = np.mgrid[0:TEX_H, 0:width].astype(np.float32)
    up = 1.0 - yy / (TEX_H - 1)
    across = 2 * xx / (width - 1) - 1

    # Neighbouring blades shade the base. Keep the exposed middle green
    # and let just the tip catch a little warmer light.
    tip = up ** 6
    light = 14 * up - 11 * (1 - up) ** 7 + 4 * tip
    if varied:
        # A folded midrib and fine parallel veins that drift slightly along
        # the blade. Fade the ribs where the UVs converge at the point.
        x = across + 0.035 * np.sin(7 * up)
        fold = 3 * np.tanh(3 * x) + 3.5 * np.exp(-(x / 0.14) ** 2)
        veins = 1.8 * np.cos(15 * x + 0.4 * np.sin(10 * up))
        light += fold + veins * (1 - tip)
    else:
        # Each classic blade samples just one column for its entire width.
        light += 4 * across

    # Centre each channel so coarse mip levels retain the ortho colour.
    tint = 1.5 * (1 - up) + 2.5 * tip
    warmth = 3 * up + 2 * tip
    lab = np.stack([L + (light - light.mean()), a + (tint - tint.mean()), b + (warmth - warmth.mean())], -1)
    # Zero contrast samples (0.5, 0.5). Give all four texels under that
    # sample the ground colour, clear of the lit midrib and shaded fold.
    y, x = TEX_H // 2, width // 2
    lab[y - 1:y + 1, x - 1:x + 1] = lab_colour
    Image.fromarray(lab2rgb(lab).reshape(TEX_H, width, 3), "RGB").save(path)


def write_empty_billboard(gdir, varied=False):
    """X-Plane ends every tree on a billboard; a camera-facing card with the
    blade texture lit brighter than the blades (a whitish band at the edge)."""
    w = VTEX_W if varied else TEX_W
    Image.fromarray(np.zeros((TEX_H, w, 4), np.uint8), "RGBA").save(os.path.join(gdir, BILLBOARD_TEX))


def _cell_uv(fx, fy, contrast, width):
    """Shrink both axes towards the ground colour, inside the two-texel margin."""
    u = 0.5 + (fx - 0.5) * contrast * (width - 4) / width
    v = 0.5 + (fy - 0.5) * contrast * (TEX_H - 4) / TEX_H
    return u, v


def _tuft(seed, height, n_blades, segs, width_scale, contrast, tip):
    rng = np.random.default_rng(seed)
    blades = [dict(ang=rng.uniform(0, 2 * math.pi), r0=rng.uniform(0, 0.18),
                   lean=rng.uniform(0.15, 0.45) * height, face=rng.uniform(0, 2 * math.pi),
                   h=height * rng.uniform(0.6, 1.0), w=rng.uniform(0.008, 0.014),
                   fx=rng.uniform(0, 1), phase=rng.uniform(0, 1)) for _ in range(max(24, n_blades))]
    verts, idx = [], []
    for bl in blades[:n_blades]:
        x0, z0 = bl["r0"] * math.cos(bl["ang"]), bl["r0"] * math.sin(bl["ang"])
        w = bl["w"] * width_scale
        dx, dz = math.cos(bl["face"]) * w, math.sin(bl["face"]) * w
        lx, lz = math.cos(bl["ang"]), math.sin(bl["ang"])
        base = len(verts)
        for s in range(segs + 1):
            f = s / segs
            cx, cz = x0 + lx * bl["lean"] * f * f, z0 + lz * bl["lean"] * f * f
            cy = bl["h"] * f * (1 - 0.2 * f)
            u, v = _cell_uv(bl["fx"], f, contrast, TEX_W)
            wgt = (f * f, 0.5 * f, bl["phase"])
            t = 1 - (1 - tip) * f
            if s < segs or tip > 0.3:
                verts.append((cx - dx * t, cy, cz - dz * t, u, v, wgt))
                verts.append((cx + dx * t, cy, cz + dz * t, u, v, wgt))
            else:
                verts.append((cx, cy, cz, u, v, wgt))
        tris = []
        quads = segs if tip > 0.3 else segs - 1
        for s in range(quads):
            a0 = base + 2 * s
            tris += [(a0, a0 + 2, a0 + 1), (a0 + 1, a0 + 2, a0 + 3)]
        if tip <= 0.3:
            a0 = base + 2 * (segs - 1)
            tris.append((a0, a0 + 2, a0 + 1))
        for t in tris:                      # each pair of windings; write_for keeps one unless two_sided
            idx.extend(t)
            idx.extend((t[0], t[2], t[1]))
    if n_blades == 0:                       # empty mesh: one zero-area triangle
        u, v = 0.5, 0.5
        verts = [(0.0, 0.0, 0.0, u, v, (0.0, 0.0, 0.0))] * 3
        idx = [0, 1, 2]
    return verts, idx


def write_for(path, tex_name, k, geo=None):
    """One palette colour's forest: up-facing normals (lit like the ground),
    matte, no shadows, empty last mesh, transparent billboard."""
    geo = geo or Geometry()
    if geo.varied:
        return _write_varied_for(path, tex_name, k, geo)
    variants = [("a", 0.35, 34), ("b", 0.50, 33), ("c", 0.70, 33)]
    out = ["A", "1200", "FOREST", "",
           "SHADER_2D", f"\tTEXTURE {BILLBOARD_TEX}", "\tSUPER_ROUGHNESS 1.0", "",
           "SHADER_3D", f"\tTEXTURE {tex_name}", "\tSUPER_ROUGHNESS 1.0", "",
           f"LOD\t{geo.tiers[-1][0]:g}", f"SCALE_X\t{TEX_W}", f"SCALE_Y\t{TEX_H}",
           f"SPACING\t{geo.spacing:g} {geo.spacing:g}",
           f"RANDOM\t{geo.spacing * 0.5:g} {geo.spacing * 0.5:g}", ""]
    flag = "" if geo.shadows else "\tNO_SHADOW"
    for vi, (name, height, _) in enumerate(variants):
        near = 0.0
        for ti, (far, blades, segs, wscale) in enumerate(geo.tiers):
            verts, idx = _tuft(1000 * k + vi, height * geo.height[ti], blades, segs, wscale,
                               geo.contrast[ti], geo.tip[ti])
            if not geo.two_sided and len(idx) > 3:
                idx = [x for i in range(0, len(idx), 6) for x in idx[i:i + 3]]
            wind = geo.wind[ti]
            out.append(f"MESH\tg0_{name}{ti}\t{near:g}\t{far:g}\t{len(verts)}\t{len(idx)}"
                       f"\t{1.0 * wind:g}\t{0.15 * wind:g}\t10.0{flag}")
            for x, y, z, u, v, (w1, w2, w3) in verts:
                out.append(f"VERTEX\t{x:.4f} {y:.4f} {z:.4f}\t0 1 0\t{u:.5f} {v:.5f}\t{w1:.3f} {w2:.3f} {w3:.3f}")
            for i in range(0, len(idx), 10):
                out.append("IDX\t" + " ".join(map(str, idx[i:i + 10])))
            near = far
    out.append("")
    for name, height, freq in variants:
        out.append(f"TREE\t0\t0\t{TEX_W}\t{TEX_H}\t{TEX_W // 2}\t{freq}\t{height}\t{height}\t1\t0\tgrass0_{name}")
        for ti in range(len(geo.tiers)):
            out.append(f"MESH_3D\tg0_{name}{ti}")
    out += ["", "SKIP_SURFACE water", ""]
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(out))


# ── varied tufts ─────────────────────────────────────────────────────────────
# Each tuft type is built at every detail level to the triangle count the
# classic tuft has there (curved blades first, then cheaper ones to fill), so
# a tuft costs what it did while holding about three times the blades.
@dataclass(frozen=True)
class TuftType:
    name: str
    height: float               # m: the TREE min height, which the mesh is modelled at
    crowns: int                 # sub-clumps the blades grow from
    reach: float                # crowns scattered within this radius (m)
    spread: float               # blades scattered round their crown (m, sigma)
    h: tuple                    # blade height range, fraction of the tuft height
    lean: tuple                 # how far the tip leans out, fraction of the blade height
    droop: tuple                # how far the tip bends back down
    w: tuple                    # blade half-width range (m)
    near: tuple                 # ((count, segments), ...); count None fills the triangle budget
    far: tuple
    radial: bool = False        # blades lean away from their crown (a fountain)
    stalks: tuple = (0, 0)      # seed stalks at the near / far level
    leaves: tuple = (0, 0)      # broad rosette leaves (clover, plantain) near / far


TUFT_TYPES = (
    # Mown sward: short, nearly upright blades spread as a carpet.
    TuftType("lawn", 0.36, 7, 0.38, 0.07, (0.45, 0.85), (0.03, 0.30), (0.0, 0.08), (0.0045, 0.008),
             ((6, 2), (None, 1)), ((None, 1),)),
    # Lawn with low broad-leaved weeds in it.
    TuftType("clover", 0.34, 5, 0.35, 0.06, (0.40, 0.80), (0.05, 0.30), (0.0, 0.10), (0.005, 0.009),
             ((4, 2), (None, 1)), ((None, 1),), leaves=(12, 6)),
    # Uncut grass: a few clumps of long arching blades and the odd seed head.
    TuftType("meadow", 0.52, 3, 0.30, 0.06, (0.55, 1.0), (0.15, 0.45), (0.05, 0.35), (0.006, 0.011),
             ((8, 3), (15, 2), (None, 1)), ((None, 1),), radial=True,
             stalks=(2, 1)),
    # Tussock: one dense crown, blades fountaining out.
    TuftType("tussock", 0.50, 1, 0.0, 0.04, (0.50, 1.0), (0.30, 0.70), (0.15, 0.45), (0.005, 0.009),
             ((10, 3), (15, 2), (None, 1)), ((None, 1),), radial=True),
    # Tall grass gone to seed.
    TuftType("seedy", 0.68, 2, 0.25, 0.06, (0.50, 0.95), (0.10, 0.35), (0.05, 0.30), (0.005, 0.009),
             ((10, 3), (8, 2), (None, 1)), ((None, 1),), radial=True,
             stalks=(5, 3)),
)

# Patches of grass (X-Plane picks a group by Perlin noise, CHOICE_PARAMS):
# (name, percent, ((type, percent), ...)).
TUFT_GROUPS = (
    ("mown", 45, (("lawn", 60), ("clover", 20), ("tussock", 20))),
    ("mixed", 35, (("lawn", 30), ("meadow", 40), ("tussock", 20), ("clover", 10))),
    ("long", 20, (("meadow", 40), ("seedy", 35), ("tussock", 25))),
)
# (amplitude, wavelength m) pairs, in the order X-Plane's own forests write them.
CHOICE_PARAMS = "0.6 28\t0.4 7\t0 0\t0 0"
HEIGHT_RANGE = 1.3              # each tuft is scaled by a random 1 .. 1.3 (TREE min .. max)


class _Mesh:
    def __init__(self, contrast):
        self.contrast = contrast
        self.verts, self.tris = [], []

    def vert(self, x, y, z, uv, wgt):
        u, v = _cell_uv(*uv, self.contrast, VTEX_W)
        self.verts.append((x, y, z, u, v, wgt))
        return len(self.verts) - 1

    def indices(self, two_sided=False):
        if len(self.verts) == 3 and self.verts[0] == self.verts[1] == self.verts[2]:
            return [0, 1, 2]                # the empty mesh
        idx = []
        for a, b, c in self.tris:
            idx += [a, b, c, a, c, b] if two_sided else [a, b, c]
        return idx


def _blade_cost(segs):
    return 2 * segs - 1                     # quads below a pointed tip


def _blade(m, x0, z0, ang, h, w, lean, droop, segs, twist, phase, wind=1.0):
    """A tapered blade leaning out along ang, flat face across its bend,
    shaded across its width.  Returns the tip."""
    lx, lz = math.cos(ang), math.sin(ang)
    fa = ang + math.pi / 2 + twist
    dx, dz = math.cos(fa) * w, math.sin(fa) * w
    rows, tip = [], None
    for s in range(segs + 1):
        f = s / segs
        cx, cz = x0 + lx * lean * f * f, z0 + lz * lean * f * f
        cy = h * f * (1 - droop * f)
        wgt = (f * f * wind, 0.5 * f * wind, phase)
        if s < segs:
            t = math.sqrt(1 - f ** 3)       # nearly parallel-sided, tapering near the tip
            rows.append((m.vert(cx - dx * t, cy, cz - dz * t, (0.0, f), wgt),
                         m.vert(cx + dx * t, cy, cz + dz * t, (1.0, f), wgt)))
        else:
            tip = (cx, cy, cz)
            t_i = m.vert(cx, cy, cz, (0.5, f), wgt)
    for s in range(segs - 1):
        (a, b), (c, d) = rows[s], rows[s + 1]
        m.tris += [(a, c, b), (b, c, d)]
    a, b = rows[-1]
    m.tris.append((a, t_i, b))
    return tip


def _seed_head(m, tip, ang, size, phase, wind=1.0):
    """A narrow spikelet standing on a stalk's tip, in the blades' colour: two triangles."""
    x, y, z = tip
    lx, lz = math.cos(ang), math.sin(ang)
    px, pz = -lz * size * 0.06, lx * size * 0.06
    wgt = (wind, 0.5 * wind, phase)
    bot = m.vert(x, y, z, (0.5, 0.55), wgt)
    mx, my, mz = x + lx * size * 0.08, y + size * 0.45, z + lz * size * 0.08
    left = m.vert(mx - px, my, mz - pz, (0.0, 0.75), wgt)
    right = m.vert(mx + px, my, mz + pz, (1.0, 0.75), wgt)
    top = m.vert(x + lx * size * 0.2, y + size, z + lz * size * 0.2, (0.5, 0.95), wgt)
    m.tris += [(bot, left, top), (bot, top, right)]


def _leaf(m, x0, z0, ang, length, width, lift, phase):
    """A broad leaf lying almost flat, folded down from its midrib: two triangles."""
    lx, lz = math.cos(ang), math.sin(ang)
    px, pz = -lz * width / 2, lx * width / 2
    ym = 0.012 + length * lift
    mx, mz = x0 + lx * length * 0.5, z0 + lz * length * 0.5
    base = m.vert(x0, 0.012, z0, (0.5, 0.2), (0.0, 0.0, phase))
    left = m.vert(mx - px, ym - 0.2 * width, mz - pz, (0.0, 0.5), (0.05, 0.2, phase))
    right = m.vert(mx + px, ym - 0.2 * width, mz + pz, (1.0, 0.5), (0.05, 0.2, phase))
    tip = m.vert(x0 + lx * length, ym * 0.7, z0 + lz * length, (0.5, 0.8),
                 (0.1, 0.3, phase))
    m.tris += [(base, left, tip), (base, tip, right)]


def _varied_tuft(tt, seed, level, budget, width_scale, contrast):
    """One tuft type's mesh at one detail level (0 = near), at most budget
    triangles a side.  The crowns depend only on the seed, so every level of
    a tuft stands in the same place."""
    m = _Mesh(contrast)
    if budget <= 0:                         # empty mesh: one zero-area triangle
        m.verts = [(0.0, 0.0, 0.0, 0.5, 0.5, (0.0, 0.0, 0.0))] * 3
        m.tris = [(0, 1, 2)]
        return m
    crng = np.random.default_rng(seed)
    crowns = []
    for _ in range(tt.crowns):
        r, a = tt.reach * math.sqrt(crng.uniform()), crng.uniform(0, 2 * math.pi)
        crowns.append((r * math.cos(a), r * math.sin(a)))
    rng = np.random.default_rng(seed * 7 + level + 1)
    H = tt.height
    near = level == 0
    used = 0

    def spot():
        cx, cz = crowns[rng.integers(len(crowns))]
        ox, oz = rng.normal(0, tt.spread, 2)
        x, z = cx + ox, cz + oz
        if tt.radial and math.hypot(ox, oz) > 1e-3:
            ang = math.atan2(oz, ox) + rng.normal(0, 0.35)
        else:
            ang = rng.uniform(0, 2 * math.pi)
        return x, z, ang

    # Broad leaves: rosettes of six round the first crowns.
    n_leaves = tt.leaves[0 if near else 1]
    for i in range(n_leaves):
        if used + 2 > budget:
            break
        cx, cz = crowns[(i // 6) % len(crowns)]
        a = (i % 6) / 6 * 2 * math.pi + rng.uniform(-0.3, 0.3)
        _leaf(m, cx, cz, a, rng.uniform(0.045, 0.08), rng.uniform(0.035, 0.05) * (1 if near else 1.4),
              rng.uniform(0.1, 0.35), rng.uniform())
        used += 2
    # Seed stalks: a thin stem and its head.
    n_stalks = tt.stalks[0 if near else 1]
    stalk_segs = 2 if near else 1
    for _ in range(n_stalks):
        if used + _blade_cost(stalk_segs) + 2 > budget:
            break
        x, z, ang = spot()
        h = H * rng.uniform(0.75, 0.95)
        phase = rng.uniform()
        tip = _blade(m, x, z, ang, h, 0.0022 * (1 if near else 1.6), h * rng.uniform(0.05, 0.2), 0.03,
                     stalk_segs, 0.0, phase)
        _seed_head(m, tip, ang, H * rng.uniform(0.12, 0.18), phase)
        used += _blade_cost(stalk_segs) + 2
    # Blades, curved ones first; the last group fills what is left.
    for count, segs in (tt.near if near else tt.far):
        cost = _blade_cost(segs)
        n = (budget - used) // cost if count is None else count
        for _ in range(n):
            if used + cost > budget:
                break
            x, z, ang = spot()
            h = H * rng.uniform(*tt.h)
            if near and segs == 1:          # the short growth under the long blades
                h *= 0.7
            lean = h * rng.uniform(*tt.lean)
            rng.random()                    # was the shade pick: keeps every tuft as it was
            _blade(m, x, z, ang, h, rng.uniform(*tt.w) * width_scale, lean, rng.uniform(*tt.droop),
                   segs, rng.normal(0, 0.4), rng.uniform())
            used += cost
    return m


def _write_varied_for(path, tex_name, k, geo):
    types = {tt.name: tt for tt in TUFT_TYPES}
    out = ["A", "1200", "FOREST", "",
           "SHADER_2D", f"\tTEXTURE {BILLBOARD_TEX}", "\tSUPER_ROUGHNESS 1.0", "",
           "SHADER_3D", f"\tTEXTURE {tex_name}", "\tSUPER_ROUGHNESS 1.0", "",
           f"LOD\t{geo.tiers[-1][0]:g}", f"SCALE_X\t{VTEX_W}", f"SCALE_Y\t{TEX_H}",
           f"SPACING\t{geo.spacing:g} {geo.spacing:g}",
           f"RANDOM\t{geo.spacing * 0.5:g} {geo.spacing * 0.5:g}",
           f"CHOICE_PARAMS {CHOICE_PARAMS}", ""]
    flag = "" if geo.shadows else "\tNO_SHADOW"
    for vi, tt in enumerate(TUFT_TYPES):
        near = 0.0
        for ti, (far, blades, segs, wscale) in enumerate(geo.tiers):
            m = _varied_tuft(tt, 1000 * k + vi, ti, blades * _blade_cost(segs) if blades else 0,
                             wscale, geo.contrast[ti])
            idx = m.indices(geo.two_sided)
            wind = geo.wind[ti]
            out.append(f"MESH\t{tt.name}{ti}\t{near:g}\t{far:g}\t{len(m.verts)}\t{len(idx)}"
                       f"\t{1.0 * wind:g}\t{0.15 * wind:g}\t10.0{flag}")
            for x, y, z, u, v, (w1, w2, w3) in m.verts:
                out.append(f"VERTEX\t{x:.4f} {y:.4f} {z:.4f}\t0 1 0\t{u:.5f} {v:.5f}\t{w1:.3f} {w2:.3f} {w3:.3f}")
            for i in range(0, len(idx), 10):
                out.append("IDX\t" + " ".join(map(str, idx[i:i + 10])))
            near = far
    out.append("")
    for gname, gpct, members in TUFT_GROUPS:
        out.append(f"GROUP\t0\t{gpct}")
        for tname, pct in members:
            tt = types[tname]
            hi = tt.height * HEIGHT_RANGE
            out.append(f"\tTREE\t0\t0\t{VTEX_W}\t{TEX_H}\t{VTEX_W // 2}\t{pct}\t{tt.height:g}\t{hi:.3f}"
                       f"\t1\t0\t{gname}_{tname}")
            for ti in range(len(geo.tiers)):
                out.append(f"\tMESH_3D\t{tt.name}{ti}")
    out += ["", "SKIP_SURFACE water", ""]
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(out))


# ── worker processes ─────────────────────────────────────────────────────────
_W = {}


def _worker_init(cfg):
    _W.clear()
    _W.update(cfg)
    _W["roads"] = RoadIndex(cfg.pop("roads_raw"))
    _W.pop("roads_raw", None)
    _W["photo_reader"] = AO.PhotoReader()
    if cfg["settings"].wild_plants:
        _W["approaches"] = APPROACH.runway_surfaces(cfg["airports"])
        _W["strips"] = []
        for airport in cfg["airports"]:
            for r in airport.runways:
                half = APT.STRIP_HALF_WIDTH_M[0 if r.width >= 30 else 1]
                ring = APT._runway_rect(2 * half, r.lat1, r.lon1, APT.STRIP_END_M,
                                        r.lat2, r.lon2, APT.STRIP_END_M)
                if ring:
                    _W["strips"].append((ring, []))
    cv2.setNumThreads(2)


def _climate(lat, lon):
    import O4_Climate_Regions as CLIM
    return CLIM.koppen_code(lat, lon) or ""


def _pass1(src):
    """Masks and the colour field of one texture (kept in memory, packed)."""
    key, path, bbox, excl, cls_path = src
    s = _W["settings"]
    tlat, tlon = _W["lat"], _W["lon"]
    lat_s, lon_w, lat_n, lon_e = bbox
    try:
        # Read dimensions from the image header first so textures outside the
        # airport zone skip decoding the full 4K DDS and loading cls_path.
        with Image.open(path) as im_hdr:
            w0, h0 = im_hdr.size
            mpp0 = (lon_e - lon_w) * 111320 * math.cos(math.radians(0.5 * (lat_s + lat_n))) / w0
            f = fine_factor(mpp0, s.fine_m)
            h, w = (h0 // f, w0 // f) if f > 1 else (h0, w0)
            mpp = mpp0 * f
            c = max(1, int(round(s.coarse_m / mpp)))
            hc, wc = -(-h // c), -(-w // c)
            if s.full_tile:
                zone_c = np.ones((hc, wc), bool)
            else:
                zone_c = airport_zone(_W["airports"], bbox, hc, wc, mpp * c, s.airport_buffer_m)
            if not zone_c.any():
                return {"skip": None}
            if im_hdr.mode != "RGB":
                img = np.asarray(im_hdr.convert("RGB"))
            else:
                img = np.asarray(im_hdr)
        cls_raw = np.load(cls_path, mmap_mode="r")
        if f > 1 and cls_raw.shape[:2] == (h0, w0):
            cls = np.array(cls_raw[f // 2::f, f // 2::f][:h, :w])
        else:
            cls = np.array(cls_raw)
    except Exception as exc:              # unreadable disk sectors etc.: skip, don't abort
        return {"skip": f"{key}: {exc}"}
    if f > 1:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    if cls.shape[:2] != (h, w):           # stored already downsampled, or at another scale
        cls = cv2.resize(cls, (w, h), interpolation=cv2.INTER_NEAREST)
    ym_n, ym_s = merc_y(lat_n), merc_y(lat_s)
    lons = lon_w + (np.arange(w) + 0.5) / w * (lon_e - lon_w)
    lats = inv_merc(ym_n + (np.arange(h) + 0.5) / h * (ym_s - ym_n))
    inside = ((lats >= tlat) & (lats < tlat + 1))[:, None] & ((lons >= tlon) & (lons < tlon + 1))[None, :]
    owned = np.ones((h, w), bool)
    for fx0, fy0, fx1, fy1 in excl:       # parts of the footprint another texture owns
        owned[int(round(fy0 * h)):int(round(fy1 * h)), int(round(fx0 * w)):int(round(fx1 * w))] = False
    # Where a scenery pack drapes its own photo, the sim shows that photo, not
    # the ortho: colour and the built/green tests read it instead.  The
    # SegFormer classes stay the ortho's.
    photo_share = 0.0
    photos = AO.patches_in(_W.get("photos") or (), bbox)
    if photos:
        img, photo_share = AO.paint(img, bbox, photos, _W["photo_reader"])
    climate = _climate(0.5 * (lat_n + lat_s), 0.5 * (lon_w + lon_e))
    L = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    grass, sparse = fused_grass(L, cls, mpp, climate, s.green_chroma)
    # Hard ground: pavement and roads as drawn, never under grass even after
    # the outlines are simplified; the grass keeps pave_buffer_m off it.
    hard = _W["roads"].mask(bbox, h, w)
    pave = None
    if _W["pavement"]:
        pave = pavement_mask(_W["pavement"], bbox, h, w, mpp, 0)
    pave_alpha_patches = AO.patches_in(_W.get("pavement_alpha") or (), bbox)
    if pave_alpha_patches:
        ap = AO.alpha_mask(bbox, h, w, pave_alpha_patches, _W["photo_reader"])
        if ap.any():
            pave = ap if pave is None else (pave | ap)
    if pave is not None and pave.any():
        hard |= pave
        r = max(1, int(round(s.pave_buffer_m / mpp)))
        grass &= ~cv2.dilate(pave.astype(np.uint8),
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
    grass &= ~hard
    sel = grass & inside & owned & np.repeat(np.repeat(zone_c, c, 0), c, 1)[:h, :w]
    if s.piece_m2 < s.min_m2:
        # Colour pieces may now be smaller than a grass patch: drop the small
        # patches here (the per-colour test in pass 2 did it before).
        sel = drop_small(sel, s.min_m2 / (mpp * mpp))
    sparse &= sel
    if not sel.any():
        return {"skip": None}
    plants = np.empty((0, 3), np.int32)
    if s.wild_plants:
        strips = pavement_mask(_W["strips"], bbox, h, w, mpp, 0)
        allowed = WILD.clear_ground(sel & ~sparse, hard, strips, pave, mpp)
        plants = WILD.sites(L, cls, allowed, mpp, zlib.crc32(key.encode()))
        if len(plants) and _W["approaches"]:
            y, x = plants[:, :2].T
            cap = APPROACH.cap_at(_W["approaches"], lons[x], lats[y])
            plants = plants[cap >= WILD.MAX_HEIGHT_M]
        del allowed, strips
    del cls
    S_c = coarse_colour(L, grass, c, hc, wc, s.sigma_m / (mpp * c))
    del L
    sel_c = block_mean(sel, c, hc, wc) > 0
    vals = S_c[sel_c].astype(np.float16)
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    sample = vals[rng.choice(len(vals), min(4000, len(vals)), replace=False)].astype(np.float32)
    meta = dict(key=key, bbox=bbox, mpp=mpp, h=h, w=w, c=c, hc=hc, wc=wc, climate=climate,
                photo_km2=photo_share * h * w * mpp * mpp / 1e6,
                grass_km2=float(sel.sum()) * mpp * mpp / 1e6, sparse_km2=float(sparse.sum()) * mpp * mpp / 1e6)
    # Masks wait on disk for pass 2: a whole tile of them is gigabytes.
    spill = os.path.join(_W["spill_dir"], key + "_grass1.npz")
    np.savez(spill, sel=np.packbits(sel), sparse=np.packbits(sparse), hard=np.packbits(hard), S=vals,
             sel_c=np.packbits(sel_c), plants=plants)
    return {"meta": meta, "spill": spill, "sample": sample}


def _simplify(ring, eps):
    simple = cv2.approxPolyDP(ring, eps, True)
    while len(simple) > MAX_RING_PTS:
        eps *= 2
        simple = cv2.approxPolyDP(ring, eps, True)
    return simple


def _covers(rings, hard, x0, y0):
    """True when the polygon (outer ring, then holes) reaches a hard pixel of
    the crop starting at (x0, y0)."""
    m = np.zeros(hard.shape, np.uint8)
    outer = [r.reshape(-1, 2) - (x0, y0) for r in rings if len(r) >= 3]
    if not outer:
        return False
    cv2.fillPoly(m, outer[:1], 1)
    if len(outer) > 1:
        cv2.fillPoly(m, outer[1:], 0)
    return bool((m.view(bool) & hard).any())


def _pass2(job):
    """Palette labels -> DSF polygon text for one texture."""
    t, spill, centres, def_offset = job
    s = _W["settings"]
    with np.load(spill) as npz:
        z = {name: npz[name] for name in npz.files}
    tlat, tlon = _W["lat"], _W["lon"]
    h, w, c, hc, wc = t["h"], t["w"], t["c"], t["hc"], t["wc"]

    def unpack(a, n, shape):
        return np.unpackbits(a)[:n].reshape(shape).astype(bool)

    sel = unpack(z["sel"], h * w, (h, w))
    sparse = unpack(z["sparse"], h * w, (h, w))
    hard = unpack(z["hard"], h * w, (h, w))
    sel_c = unpack(z["sel_c"], hc * wc, (hc, wc))
    lbl_c = np.full((hc, wc), -1, np.int32)
    lbl_c[sel_c] = assign(z["S"].astype(np.float32), centres)
    win = int(round(s.win_m / (t["mpp"] * c)))
    if win >= 2:
        lbl_c = mode_filter(lbl_c, sel_c, win | 1)
    # A piece needs about 2 x 2 pixels to outline at all.
    min_px = max(1.0, s.piece_m2 / t["mpp"] ** 2)
    min_cells = max(4.0 / (c * c), s.piece_m2 / (t["mpp"] * c) ** 2)
    lbl_c = absorb_small(lbl_c, sel_c, min_cells)
    lat_s, lon_w, lat_n, lon_e = t["bbox"]
    ym_n, ym_s = merc_y(lat_n), merc_y(lat_s)
    eps = max(0.5, s.simplify_m / t["mpp"])
    eps_fine = 0.5                          # through the boundary pixels' centres: stays on grass
    sparse_den = max(1, min(255, int(round(s.sparse_density * 255))))
    lon_scale, y_scale = (lon_e - lon_w) / w, (ym_s - ym_n) / h
    out = io.StringIO()
    n_poly = n_pts = 0

    def winding(r):
        p = r.reshape(-1, 2).astype(np.float64)
        lo = np.clip(lon_w + p[:, 0] * lon_scale, tlon, tlon + 1)
        la = np.clip(inv_merc(ym_n + p[:, 1] * y_scale), tlat, tlat + 1)
        pts = [f"POLYGON_POINT {a:.7f} {b:.7f}" for a, b in zip(lo.tolist(), la.tolist())]
        pts.append(pts[0])
        return "BEGIN_WINDING\n" + "\n".join(pts) + "\nEND_WINDING\n", len(pts)

    for k in np.unique(lbl_c[lbl_c >= 0]).tolist():
        # Each colour is scattered over the texture: split it into connected
        # pieces on the coarse grid and work at full resolution only inside
        # each piece's crop.
        n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((lbl_c == k).astype(np.uint8), connectivity=8)
        for i in range(1, n_cc):
            cx0, cy0, cw, chh, cells = stats[i]
            if cells < min_cells:
                continue
            y0, y1 = cy0 * c, min(h, (cy0 + chh) * c)
            x0, x1 = cx0 * c, min(w, (cx0 + cw) * c)
            piece = cc[cy0:cy0 + chh, cx0:cx0 + cw] == i
            lk = np.repeat(np.repeat(piece, c, 0), c, 1)[:y1 - y0, :x1 - x0] & sel[y0:y1, x0:x1]
            sp = sparse[y0:y1, x0:x1]
            hd = hard[y0:y1, x0:x1]
            for den, part in ((255, lk & ~sp), (sparse_den, lk & sp)):
                if not part.any():
                    continue
                cnts, hier = cv2.findContours(part.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE,
                                              offset=(int(x0), int(y0)))
                for j, cn in enumerate(cnts):
                    if hier[0][j][3] >= 0 or cv2.contourArea(cn) < min_px:
                        continue
                    holes = []
                    chn = hier[0][j][2]
                    while chn >= 0:
                        a = cv2.contourArea(cnts[chn])
                        if a >= min_px:
                            holes.append((a, cnts[chn]))
                        chn = hier[0][chn][0]
                    holes.sort(key=lambda x: -x[0])
                    rings = [cn] + [hh for _, hh in holes[:MAX_HOLES]]
                    simple = [_simplify(r, eps) for r in rings]
                    if hd.any() and _covers(simple, hd, x0, y0):
                        # A simplified edge cut across pavement or a road.
                        simple = [_simplify(r, eps_fine) for r in rings]
                    body = []
                    for sr in simple:
                        if len(sr) >= 3:
                            txt, n = winding(sr)
                            body.append(txt)
                            n_pts += n
                    if body:
                        out.write(f"BEGIN_POLYGON {def_offset + k} {den} 2\n" + "".join(body) + "END_POLYGON\n")
                        n_poly += 1
    # Point-mode forests use open windings, one clump per point. Keep the
    # grass polygons, palette indices and colour sampling entirely independent.
    plants = z["plants"]
    for kind in np.unique(plants[:, 2]):
        y, x = plants[plants[:, 2] == kind, :2].T
        lons = lon_w + (x + 0.5) * lon_scale
        lats = inv_merc(ym_n + (y + 0.5) * y_scale)
        for start in range(0, len(x), MAX_RING_PTS):
            end = start + MAX_RING_PTS
            out.write(f"BEGIN_POLYGON {def_offset + len(centres) + kind} {512 + 255} 2\nBEGIN_WINDING\n")
            for lon, lat in zip(lons[start:end], lats[start:end]):
                out.write(f"POLYGON_POINT {lon:.7f} {lat:.7f}\n")
            out.write("END_WINDING\nEND_POLYGON\n")
            n_poly += 1
    return {"text": out.getvalue(), "n_poly": n_poly, "n_pts": n_pts + len(plants),
            "wild_plants": len(plants)}


# ── the grass step ───────────────────────────────────────────────────────────
def tile_name(lat, lon):
    lat, lon = int(math.floor(lat)), int(math.floor(lon))
    return f"{lat:+03d}{lon:+04d}"


def remove_tile_assets(pack_dir, lat, lon):
    """Delete a tile's grass forest files (rebuild, or grass turned off)."""
    shutil.rmtree(os.path.join(pack_dir, "grass", tile_name(lat, lon)), ignore_errors=True)


def infer_factor(zl):
    """How many times smaller than its own size a texture is read (O4_VEG_ZL17_INFERENCE=0: never)."""
    if os.environ.get("O4_VEG_ZL17_INFERENCE", "").strip().lower() in ("0", "false", "no", "off"):
        return 1
    return 2 ** max(0, int(zl) - INFER_MAX_ZL)


def cached_class_map_path(cache_dir, fname, zl):
    """Where the vegetation overlay caches this texture's class map."""
    if infer_factor(zl) > 1:
        return os.path.join(cache_dir, fname.replace('.dds', f'_z{INFER_MAX_ZL}_veg.npy'))
    return os.path.join(cache_dir, fname.replace('.dds', '_veg.npy'))


class GrassTile:
    """One tile's grass: the airport-zone textures, their class maps, the build.

    collect_class_maps(): a class map for every zone texture.  build(def_offset):
    grass polygons as DSF text with POLYGON_DEF indices starting at
    def_offset; returns (polygon_def_paths, text, stats) or None.
    cleanup(): drop the class maps.
    """

    def __init__(self, tex_dir, lat, lon, cache_dir, custom_scenery_dir, pack_dir, dsftool_path,
                 settings=None, log=print):
        import O4_Texture_Selection as TEXSEL
        self.lat, self.lon = int(math.floor(lat)), int(math.floor(lon))
        self.tex_dir, self.cache_dir, self.pack_dir = tex_dir, cache_dir, pack_dir
        self.custom_scenery_dir, self.dsftool_path = custom_scenery_dir, dsftool_path
        self.settings = settings or GrassSettings()
        self.log = log
        self.sources = {}
        self.class_maps = {}
        self.airports = []
        t0 = time.time()
        if not custom_scenery_dir:
            log("[Grass] no Custom Scenery folder: no airports to read, grass skipped")
            return
        xplane_dir = os.path.dirname(os.path.abspath(custom_scenery_dir))
        self.airports = APT.airports_for_tile(xplane_dir, self.lat, self.lon, cache_dir, log=log)
        full = self.settings.full_tile
        if not self.airports and not full:
            log(f"[Grass] no airports in the tile ({time.time() - t0:.1f}s)")
            return
        boxes = [zone_box(a, self.settings.airport_buffer_m) for a in self.airports]
        files, excluded, _ = TEXSEL.select_textures(os.listdir(tex_dir), tex_dir, self.lat, self.lon)
        for f in files:
            m = TEXSEL.TEXTURE_NAME_RE.match(f)
            if not m:
                continue
            bbox = footprint_bbox(int(m.group(1)), int(m.group(2)), int(m.group(4)))
            if full or any(b[0] <= bbox[2] and b[2] >= bbox[0] and b[1] <= bbox[3] and b[3] >= bbox[1]
                           for b in boxes):
                self.sources[f] = (bbox, excluded.get(f, ()))
        if full:
            log(f"[Grass] whole tile: {len(self.sources)} textures, pavement cut from "
                f"{len(self.airports)} airports ({time.time() - t0:.1f}s)")
            return
        log(f"[Grass] {len(self.airports)} airports ("
            + ", ".join(f"{a.icao}: {'boundary' if a.boundaries else f'{a.reach_m:.0f} m reach'}"
                        for a in self.airports)
            + f"), {len(self.sources)} textures in their zones ({time.time() - t0:.1f}s)")

    def wants(self, fname):
        return fname in self.sources and fname not in self.class_maps

    def take_class_map(self, fname, cls):
        if not self.wants(fname) or cls is None:
            return
        path = os.path.join(self.cache_dir, fname[:-4] + "_grasscls.npy")
        cls = np.asarray(cls).astype(np.uint8)                # -1 (no class) becomes 255
        # Kept only at the grass resolution: a whole tile of ZL19 class maps at
        # full size would be over 100 GB.
        lat_s, lon_w, lat_n, lon_e = self.sources[fname][0]
        mpp = (lon_e - lon_w) * 111320 * math.cos(math.radians(0.5 * (lat_s + lat_n))) / cls.shape[1]
        f = fine_factor(mpp, self.settings.fine_m)
        np.save(path, cls[f // 2::f, f // 2::f] if f > 1 else cls)
        self.class_maps[fname] = path

    def collect_class_maps(self, reuse_cache=True):
        """The vegetation overlay's cached class map of each zone texture when
        there is one (and reuse_cache), else SegFormer on the texture."""
        import O4_Landcover_Inference as SEGFORMER
        import O4_Progress as PROG
        import O4_Texture_Selection as TEXSEL
        t0 = time.time()
        model = proc = device = None
        n_cached = n_inferred = 0
        names = sorted(self.sources)
        PROG.emit(ev="items", done=0, total=len(names))
        for i, fname in enumerate(names):
            PROG.emit(ev="items", done=i)
            zl = int(TEXSEL.TEXTURE_NAME_RE.match(fname).group(4))
            cls = None
            cached = cached_class_map_path(self.cache_dir, fname, zl)
            if reuse_cache and os.path.exists(cached):
                try:
                    cls = np.load(cached)
                    n_cached += 1
                except Exception:
                    cls = None
            if cls is None:
                try:
                    img = np.asarray(Image.open(os.path.join(self.tex_dir, fname)).convert("RGB"))
                except Exception as exc:          # unreadable disk sectors etc.: skip, don't abort
                    self.log(f"[Grass] skipped {fname}: {exc}")
                    continue
                if model is None:
                    model, proc, device = SEGFORMER.load_vegetation_model(device)
                cls = SEGFORMER.run_inference_downscaled(model, device, img, proc, factor=infer_factor(zl))
                del img
                n_inferred += 1
            self.take_class_map(fname, cls)
        PROG.emit(ev="items", done=len(names))
        self.log(f"[Grass] class maps: {n_cached} from the vegetation overlay's cache, "
                 f"{n_inferred} inferred ({time.time() - t0:.1f}s)")

    def cleanup(self):
        for path in self.class_maps.values():
            try:
                os.remove(path)
            except OSError:
                pass
        self.class_maps = {}

    def build(self, def_offset):
        if not self.class_maps:
            remove_tile_assets(self.pack_dir, self.lat, self.lon)
            return None
        t0 = time.time()
        s = self.settings
        missing = len(self.sources) - len(self.class_maps)
        if missing:
            self.log(f"[Grass] {missing} zone textures had no class map; skipped")
        import O4_Building_Overlay as BLD
        roads = BLD._load_simheaven_network(self.custom_scenery_dir, self.lat, self.lon,
                                            self.dsftool_path, self.cache_dir) if self.dsftool_path else []
        pavement = [p for a in self.airports for p in a.pavement]
        pavement_alpha = []
        boxes = [self.sources[f][0] for f in self.class_maps]
        if self.dsftool_path:
            xplane_dir = os.path.dirname(os.path.abspath(self.custom_scenery_dir)) if self.custom_scenery_dir else None
            solid_pols, pavement_alpha = APT.pack_pavement_layers(
                self.airports, self.lat, self.lon, self.dsftool_path,
                self.cache_dir, xplane_dir=xplane_dir, log=self.log)
            pavement += solid_pols
            if pavement_alpha:
                pavement_alpha = [p for p in pavement_alpha if any(AO.patches_in([p], b) for b in boxes)]
        photos = []
        if s.addon_orthos and self.dsftool_path:
            try:
                photos = AO.find_photo_patches(self.custom_scenery_dir, self.lat, self.lon,
                                               self.dsftool_path, self.cache_dir, log=self.log)
            except Exception as exc:          # the ortho alone, as before
                self.log(f"[Grass] addon photos not read: {exc}")
            photos = [p for p in photos if any(AO.patches_in([p], b) for b in boxes)]
        cfg = dict(lat=self.lat, lon=self.lon, settings=s, airports=self.airports, pavement=pavement,
                   pavement_alpha=pavement_alpha,
                   roads_raw=[r for r in roads if r.get("type") in ROAD_HALF_WIDTH_M], spill_dir=self.cache_dir,
                   photos=photos)
        workers = s.workers or max(2, min(8, (os.cpu_count() or 4) - 4))
        # One BLAS/OpenMP thread per worker: many processes each starting a
        # thread per core oversubscribe the CPU.  Spawned workers inherit it.
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(var, "1")
        tasks = [(f[:-4], os.path.join(self.tex_dir, f), self.sources[f][0], self.sources[f][1], path)
                 for f, path in sorted(self.class_maps.items())]
        results = []
        try:
            with CF.ProcessPoolExecutor(workers, initializer=_worker_init, initargs=(cfg,)) as pool:
                for r in pool.map(_pass1, tasks):
                    if r.get("skip"):
                        self.log(f"[Grass] skipped {r['skip']}")
                    elif "meta" in r:
                        results.append(r)
                if not results:
                    remove_tile_assets(self.pack_dir, self.lat, self.lon)
                    where = "the tile" if s.full_tile else "the airport zones"
                    self.log(f"[Grass] no grass in {where} ({time.time() - t0:.1f}s)")
                    return None
                results.sort(key=lambda r: r["meta"]["key"])     # reproducible palette sample
                samples = np.concatenate([r["sample"] for r in results])
                samp = samples[np.random.default_rng(0).choice(len(samples), min(300000, len(samples)),
                                                               replace=False)]
                k = min(s.k, len(samp))
                cv2.setRNGSeed(0)
                _, _, centres = cv2.kmeans(samp, k, None,
                                           (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.05),
                                           3, cv2.KMEANS_PP_CENTERS)
                jobs = [(r["meta"], r["spill"], centres, def_offset) for r in results]
                parts = list(pool.map(_pass2, jobs))
        finally:
            for r in results:
                try:
                    os.remove(r["spill"])
                except OSError:
                    pass
        name = tile_name(self.lat, self.lon)
        remove_tile_assets(self.pack_dir, self.lat, self.lon)
        gdir = os.path.join(self.pack_dir, "grass", name)
        os.makedirs(gdir, exist_ok=True)
        geo = Geometry(varied=s.varied_tufts, two_sided=s.two_sided_blades)
        write_empty_billboard(gdir, geo.varied)
        defs = []
        for i in range(k):
            build_texture(centres[i], os.path.join(gdir, f"c{i:02d}.png"), geo.varied)
            write_for(os.path.join(gdir, f"c{i:02d}.for"), f"c{i:02d}.png", i, geo)
            defs.append(f"grass/{name}/c{i:02d}.for")
        plant_count = sum(p["wild_plants"] for p in parts)
        if plant_count:
            defs.extend(WILD.FORESTS)
            self.log(f"[Grass] {plant_count:,} wild plant sites using X-Plane ground vegetation")
        stats = dict(textures=len(results), polygons=sum(p["n_poly"] for p in parts),
                     wild_plants=plant_count,
                     points=sum(p["n_pts"] for p in parts),
                     grass_km2=round(sum(r["meta"]["grass_km2"] for r in results), 2),
                     sparse_km2=round(sum(r["meta"]["sparse_km2"] for r in results), 2),
                     photo_km2=round(sum(r["meta"]["photo_km2"] for r in results), 2),
                     airports=[a.icao for a in self.airports], seconds=round(time.time() - t0, 1))
        where = "over the tile" if s.full_tile else f"around {len(self.airports)} airports"
        self.log(f"[Grass] {stats['polygons']} polygons, {stats['grass_km2']} km2 {where} "
                 f"from {stats['textures']} textures"
                 + (f", {stats['photo_km2']} km2 read from addon photos" if stats["photo_km2"] else "")
                 + f" ({stats['seconds']}s)")
        return defs, "".join(p["text"] for p in parts), stats


# ── the grass DSF ────────────────────────────────────────────────────────────
def pack_dir_of(dsf_path):
    """<pack>/Earth nav data/<grid>/<tile>.dsf -> <pack>."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(dsf_path))))


def remove_overlay(out_dsf, lat, lon, log=print):
    """Delete a tile's grass DSF, then its forest files."""
    try:
        if os.path.exists(out_dsf):
            os.remove(out_dsf)
            log(f"Removed stale grass overlay {out_dsf}")
    except OSError as exc:
        log(f"Could not remove stale grass overlay {out_dsf}: {exc}")
        return  # its forest files stay, so the old DSF still loads
    remove_tile_assets(pack_dir_of(out_dsf), lat, lon)


def write_overlay(out_dsf, lat, lon, result, log=print):
    """Compile the tile's grass DSF, or remove it when there is no grass.

    result is GrassTile.build(0)'s (polygon_def_paths, text, stats).  A failed
    compile drops the tile's grass rather than keeping an old DSF next to
    forest files the build has already rewritten.  True when written.
    """
    import O4_Landcover_Inference as SEGFORMER
    import O4_Vegetation_Overlay as VEG
    if not result:
        remove_overlay(out_dsf, lat, lon, log)
        return False
    defs, body, _stats = result
    os.makedirs(os.path.dirname(os.path.abspath(out_dsf)), exist_ok=True)
    txt_path = out_dsf.replace('.dsf', '_grass.txt')
    tmp_dsf = out_dsf + '.tmp'
    lat_i, lon_i = int(math.floor(lat)), int(math.floor(lon))
    with open(txt_path, 'w') as f:
        f.write("PROPERTY sim/planet earth\n")
        f.write("PROPERTY sim/overlay 1\n")
        f.write(f"PROPERTY sim/west  {lon_i}\n")
        f.write(f"PROPERTY sim/east  {lon_i + 1}\n")
        f.write(f"PROPERTY sim/south {lat_i}\n")
        f.write(f"PROPERTY sim/north {lat_i + 1}\n")
        f.write("\n")
        for p in defs:
            f.write(f"POLYGON_DEF {p}\n")
        f.write("\n")
        f.write(body)
    try:
        if os.path.exists(tmp_dsf):
            os.remove(tmp_dsf)
    except OSError:
        pass
    ok = SEGFORMER.compile_dsf(txt_path, tmp_dsf)
    if ok:
        problem = VEG.validate_compiled_overlay(tmp_dsf)
        if problem:
            ok = False
            log(f"Compiled grass DSF rejected: {problem}")
    if ok:
        os.replace(tmp_dsf, out_dsf)
        log(f"Grass DSF compiled → {out_dsf}")
        try:
            os.remove(txt_path)
        except OSError:
            pass
        return True
    log(f"[Grass] DSFTool failed — text file kept at {txt_path}; no grass for this tile")
    try:
        if os.path.exists(tmp_dsf):
            os.remove(tmp_dsf)
    except OSError:
        pass
    remove_overlay(out_dsf, lat, lon, log)
    return False


def run(tex_dir, lat, lon, out_dsf, cache_dir, custom_scenery_dir, dsftool_path,
        settings=None, reuse_cache=True, log=print):
    """The grass step for one tile: build its grass and write (or remove) its DSF.

    Returns the number of grass polygons.  A failure before the DSF is written
    raises and leaves the tile's previous grass as it was; a DSF that does not
    compile raises too, after removing the grass whose forest files were
    already replaced.
    """
    t0 = time.time()
    tile = GrassTile(tex_dir, lat, lon, cache_dir, custom_scenery_dir, pack_dir_of(out_dsf),
                     dsftool_path, settings=settings, log=log)
    result = None
    try:
        if tile.sources:
            tile.collect_class_maps(reuse_cache)
            result = tile.build(0)
    finally:
        tile.cleanup()
    if not write_overlay(out_dsf, lat, lon, result, log) and result:
        raise RuntimeError("the grass DSF did not compile")
    n_poly = int(result[2]["polygons"]) if result else 0
    log(f"[Grass] Tile {tile_name(lat, lon)}: grass polygons={n_poly:,}; "
        f"total time={time.time() - t0:.1f}s")
    return n_poly
