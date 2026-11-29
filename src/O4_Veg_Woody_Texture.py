"""Woody cover (bush, woodland, forest) read from the texture, for areas both
tree models miss.

SegFormer calls dense West African bush rangeland (P(tree) ~0) and the canopy
network reads it 0-0.3 m (DNAA, DNMM, 2026-11-28), so whole woods stay bare.
This module finds them in the ortho itself:

* ZL16-18 (colour): dark-green pixels (GREEN_REL of the local reference,
  under LUM_REL of the texture's median brightness), averaged over a crown,
  closed / opened, crop rows vetoed, and only areas of
  at least MIN_AREA_M2. Crop fields are olive and stay out; at ZL18 this was
  cleaner than counting crowns, which over-filled farmland.
* ZL19: crown pieces within LINK_M of each other count as one wood for the
  minimum area, so a river's gallery forest (a chain of small pieces) is
  kept while lone clumps in grass are not. Not at ZL16-18: linking colour
  pieces let dry grass and crops in (ZL17 dry grass 0 -> 14 %).
* ZL19+ (crowns): round crown blobs (scale-normalised Laplacian of Gaussian,
  one scale per crown), green and not brighter than the texture, painted as
  discs; woody where the discs cover CLOSED_COVER of a COVER_WIN_M window.
  On colour-corrected textures this keeps hazy forest that colour alone loses.

* Lone crowns (all zooms): single trees on open ground, round blobs much
  darker than the ground around them (LONE_MAX_CONTRAST) and green rather
  than grey or blue (building shadows), painted at their own radius with no
  minimum area; the overlay plants them as single trees. Dry grass mottles
  are not dark enough. Smallest crown the zoom resolves: ~1.1 m radius at
  ZL19, 2.3 m at ZL17, 4.8 m at ZL16. In towns most fall on SegFormer
  buildings / roads / developed land and the overlay's exclusion drops them.

Greenness is measured against the greenest vegetation within LOCAL_REF_M, not
a fixed number: the colour correction lays an uneven Sentinel-2 haze over the
texture (DNMM forest strip: 0 % woody with fixed limits, 86 % with this).

Prototype and pictures: G:/Ortho4XP_Review/_tmp/dn_probe (crown_v2.py,
lowzoom_colour.py), 2026-11-29.
"""
import math

import cv2
import numpy as np

# Bump when the algorithm changes so polygon caches cannot replay older masks.
SIGNATURE = "woody-texture-3"

CROWN_MIN_ZL = 19          # crowns from here up, colour below
MIN_ZL = 16

# Shared colour reference
LOCAL_REF_M = 120.0        # greenest vegetation within this distance
REF_FLOOR = 0.6            # local reference never under this share of the texture's
VEG_EXG = 0.05             # pixels counted as vegetation for the texture reference
REF_PERCENTILE = 95
ROW_COHERENCE = 0.55       # gradient coherence over ROW_SCALES_M: crop rows
ROW_SCALES_M = (50.0, 80.0)
MIN_AREA_M2 = 10000.0      # 1 ha
LINK_M = 25.0              # ZL19: crown pieces this close count as one wood
LINK_GRID_M = 2.0          # the linking works on a grid this coarse (speed)

# Colour rule (ZL16-18)
GREEN_REL = 0.48
LUM_REL = 0.85             # brightness / texture median
SMOOTH_M = 6.0
SHARE = 0.6
SHARE_WIN_M = 12.0
CLOSE_M = 8.0
OPEN_M = 6.0

# Crown rule (ZL19+)
CROWN_RADII_M = (0.75, 1.1, 1.6, 2.3, 3.3, 4.8, 7.0)
MIN_SIGMA_PX = 1.4
MIN_STRENGTH = 0.30        # |LoG| / brightness above the black point
EDGE_RATIO = 4.0           # Hessian eigenvalue ratio above which a blob is an edge
CROWN_GREEN_REL = 0.50
CROWN_LUM_REL = 0.95
COVER_WIN_M = 15.0
CLOSED_COVER = 0.35

# Lone crowns
LONE_MIN_SIGMA_PX = 1.0
LONE_MIN_R_M = 1.1
LONE_MAX_CONTRAST = 0.65   # crown brightness / brightness of the ground around it
LONE_RING = 2.5            # that ground: the square this many crown radii around it
LONE_G_OVER_R = 1.0
LONE_G_OVER_B = 1.08


def applies(zl):
    return int(zl) >= MIN_ZL


def _mean(a, metres, mpp):
    size = max(3, int(round(metres / mpp)) | 1)
    return cv2.blur(a.astype(np.float32), (size, size), borderType=cv2.BORDER_REFLECT)


def _disk(metres, mpp):
    size = max(3, int(round(metres / mpp)) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _colour(rgb):
    f = rgb.astype(np.float32) / 255
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    exg = (2 * g - r - b) / np.maximum(r + g + b, 0.06)
    return lum, exg


def _texture_refs(lum, exg):
    """(greenness reference, median brightness, black point) of the texture."""
    ex, lu = exg[::4, ::4], lum[::4, ::4]
    veg = ex > VEG_EXG
    ref = float(np.percentile(ex[veg], REF_PERCENTILE)) if veg.sum() > 1000 else 0.3
    return max(ref, 0.05), float(np.median(lu)), float(np.percentile(lu, 0.5))


def _local_ref(exg_smooth, exg_ref, mpp):
    """Greenest vegetation nearby, between REF_FLOOR x and 1 x the texture's."""
    h, w = exg_smooth.shape
    k = 4
    small = cv2.resize(exg_smooth, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)
    size = max(3, int(round(LOCAL_REF_M / (mpp * k))) | 1)
    loc = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    loc = cv2.blur(loc, (size, size), borderType=cv2.BORDER_REFLECT)
    loc = cv2.resize(loc, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(loc, REF_FLOOR * exg_ref, exg_ref)


def _crop_rows(lum, mpp):
    """Long parallel lines (crop rows). Votes are damped so a single straight
    wood edge (a road, a field border) does not outweigh the texture around it."""
    sm = cv2.GaussianBlur(lum, (0, 0), max(0.45, 0.7 / mpp))
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    # each pixel's vote weighs sqrt(gradient): faint rows still count, one
    # strong edge does not swamp the window
    w = (gx * gx + gy * gy + 1e-12) ** -0.375
    gx, gy = gx * w, gy * w
    rows = np.zeros(lum.shape, bool)
    for metres in ROW_SCALES_M:
        xx, yy, xy = (_mean(v, metres, mpp) for v in (gx * gx, gy * gy, gx * gy))
        rows |= np.sqrt((xx - yy) ** 2 + 4 * xy * xy) / (xx + yy + 1e-7) > ROW_COHERENCE
    return rows


def _remove_small(mask, mpp, min_area_m2, link_m=LINK_M):
    """Drop woods under min_area_m2. Pieces within link_m of each other count
    as one wood (a gallery forest along a river is a chain of small pieces),
    but the gaps between them stay open."""
    mask = mask.astype(np.uint8)
    linked = mask
    if link_m > 0:
        h, w = mask.shape
        k = max(1, int(LINK_GRID_M / mpp))
        small = cv2.resize(mask, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)
        small = (small > 0).astype(np.uint8)
        small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, _disk(link_m, mpp * k))
        linked = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST) | mask
    _, labels, stats, _ = cv2.connectedComponentsWithStats(linked, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] * mpp * mpp >= min_area_m2
    keep[0] = False
    return keep[labels] & (mask > 0)


def colour_mask(rgb, mpp):
    """ZL16-18: dark-green areas, before the minimum area."""
    lum, exg = _colour(rgb)
    exg_ref, lum_med, _black = _texture_refs(lum, exg)
    sigma = max(0.7, SMOOTH_M / mpp / 2.5)
    ex_s = cv2.GaussianBlur(exg, (0, 0), sigma)
    lu_s = cv2.GaussianBlur(lum, (0, 0), sigma)
    dark_green = (ex_s >= GREEN_REL * _local_ref(ex_s, exg_ref, mpp)) & (lu_s <= LUM_REL * lum_med)
    m = (_mean(dark_green, SHARE_WIN_M, mpp) >= SHARE).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disk(CLOSE_M, mpp))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disk(OPEN_M, mpp)) > 0
    return m & ~_crop_rows(lum, mpp)


def _blob_scales(lum, mpp):
    """Scale-normalised LoG per crown radius: (radius m, sigma px, LoG, roundish)."""
    scales = []
    for rad_m in CROWN_RADII_M:
        s = rad_m / mpp / math.sqrt(2)
        if s < min(MIN_SIGMA_PX, LONE_MIN_SIGMA_PX):
            continue
        gl = cv2.GaussianBlur(lum, (0, 0), s)
        lxx = cv2.Sobel(gl, cv2.CV_32F, 2, 0, ksize=3)
        lyy = cv2.Sobel(gl, cv2.CV_32F, 0, 2, ksize=3)
        lxy = cv2.Sobel(gl, cv2.CV_32F, 1, 1, ksize=3)
        det = lxx * lyy - lxy * lxy
        roundish = (det > 0) & ((lxx + lyy) ** 2 < det * (EDGE_RATIO + 1) ** 2 / EDGE_RATIO)
        scales.append((rad_m, s, s * s * (lxx + lyy), roundish))
    return scales


def _peaks(resps, i, s, extra):
    """Local maxima of resps[i] that beat the neighbouring scales (one size per crown)."""
    size = int(max(3, round(2 * s))) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    peak = (resps[i] > 0) & (resps[i] >= cv2.dilate(resps[i], ker)) & extra
    for j in (i - 1, i + 1):
        if 0 <= j < len(resps):
            peak &= resps[i] >= cv2.dilate(resps[j], ker)
    return np.nonzero(peak)


class _BoxMeans:
    """Means over squares around given pixels, from integral images."""

    def __init__(self, *planes):
        self.h, self.w = planes[0].shape
        self.sums = [cv2.integral(np.ascontiguousarray(p, dtype=np.float32)) for p in planes]

    def __call__(self, ys, xs, half):
        y0, y1 = np.clip(ys - half, 0, self.h), np.clip(ys + half + 1, 0, self.h)
        x0, x1 = np.clip(xs - half, 0, self.w), np.clip(xs + half + 1, 0, self.w)
        n = ((y1 - y0) * (x1 - x0)).astype(np.float64)
        return [(sm[y1, x1] - sm[y0, x1] - sm[y1, x0] + sm[y0, x0]) / n for sm in self.sums]


def _paint(marks_ys, marks_xs, rpx, shape, out):
    if len(marks_ys):
        marks = np.zeros(shape, np.uint8)
        marks[marks_ys, marks_xs] = 1
        r = max(1, int(round(rpx)))
        out |= cv2.dilate(marks, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))


def crown_cover(rgb, mpp, scales=None):
    """ZL19+: share of each COVER_WIN_M window covered by detected crowns."""
    lum, exg = _colour(rgb)
    if scales is None:
        scales = _blob_scales(lum, mpp)
    exg_ref, lum_med, black = _texture_refs(lum, exg)
    local = np.maximum(_mean(lum, 10.0, mpp) - 0.8 * black, 0.04)
    ref = _local_ref(cv2.GaussianBlur(exg, (0, 0), max(1.0, 3.0 / mpp)), exg_ref, mpp)
    lum_max = CROWN_LUM_REL * lum_med + 0.2 * black
    means = _BoxMeans(exg, lum)
    use = [k for k, sc in enumerate(scales) if sc[1] >= MIN_SIGMA_PX]
    resps = [np.abs(scales[k][2]) for k in use]
    cover = np.zeros(lum.shape, np.uint8)
    for i, k in enumerate(use):
        rad_m, s, _log, roundish = scales[k]
        ys, xs = _peaks(resps, i, s, roundish & (resps[i] >= MIN_STRENGTH * local))
        if ys.size == 0:
            continue
        ex_p, lu_p = means(ys, xs, max(1, int(round(s))))
        ok = (ex_p >= CROWN_GREEN_REL * ref[ys, xs]) & (lu_p <= lum_max)
        _paint(ys[ok], xs[ok], rad_m / mpp, lum.shape, cover)
    return _mean(cover, COVER_WIN_M, mpp), lum


def lone_crowns(rgb, mpp, scales=None):
    """Discs (uint8 0/1) of single crowns: dark, round, green blobs on lighter ground."""
    f = rgb.astype(np.float32) / 255
    lum = f @ np.array([0.299, 0.587, 0.114], np.float32)
    if scales is None:
        scales = _blob_scales(lum, mpp)
    use = [k for k, sc in enumerate(scales)
           if sc[0] >= LONE_MIN_R_M and sc[1] >= LONE_MIN_SIGMA_PX]
    resps = [np.maximum(scales[k][2], 0) for k in use]      # dark blobs: LoG > 0
    means = _BoxMeans(f[..., 0], f[..., 1], f[..., 2], lum)
    out = np.zeros(lum.shape, np.uint8)
    for i, k in enumerate(use):
        rad_m, s, _log, roundish = scales[k]
        ys, xs = _peaks(resps, i, s, roundish)
        if ys.size == 0:
            continue
        rpx = rad_m / mpp
        r_in, g_in, b_in, l_in = means(ys, xs, max(1, int(round(0.6 * rpx))))
        ground = means(ys, xs, max(2, int(round(LONE_RING * rpx))))[3]
        ok = ((l_in <= LONE_MAX_CONTRAST * ground)
              & (g_in >= LONE_G_OVER_R * r_in) & (g_in >= LONE_G_OVER_B * b_in))
        _paint(ys[ok], xs[ok], rpx, lum.shape, out)
    return out


def woody_mask(rgb, mpp, zl, *, min_area_m2=MIN_AREA_M2, link_m=None, lone=True):
    """Native uint8 0/1 mask of woody areas (and, with ``lone``, single crowns) for a ZL16+ texture."""
    if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected HxWx3 uint8 RGB")
    if not math.isfinite(mpp) or mpp <= 0:
        raise ValueError("metres/pixel must be positive and finite")
    rgb = np.ascontiguousarray(rgb[..., :3])
    crowns = int(zl) >= CROWN_MIN_ZL
    scales = _blob_scales(_colour(rgb)[0], mpp) if (crowns or lone) else None
    if crowns:
        cover, lum = crown_cover(rgb, mpp, scales)
        woody = (cover >= CLOSED_COVER) & ~_crop_rows(lum, mpp)
    else:
        woody = colour_mask(rgb, mpp)
    if link_m is None:
        link_m = LINK_M if crowns else 0.0
    woody = _remove_small(woody, mpp, min_area_m2, link_m).astype(np.uint8)
    if lone:
        woody |= lone_crowns(rgb, mpp, scales)
    return woody
