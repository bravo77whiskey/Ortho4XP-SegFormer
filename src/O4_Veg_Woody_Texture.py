"""Woody cover (bush, woodland, forest) read from the texture, for areas both
tree models miss.

SegFormer calls dense West African bush rangeland (P(tree) ~0) and the canopy
network reads it 0-0.3 m (DNAA, DNMM, 2026-11-28), so whole woods stay bare.
This module finds them in the ortho itself:

* ZL16-18 (colour): dark-green pixels (GREEN_REL of the local reference,
  under LUM_REL of the texture's median brightness), averaged over a crown,
  closed / opened, smooth surfaces and crop rows vetoed, and only areas of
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

Speed (4096 px texture, 2026-11-29: ZL19 15 -> ~3.5 s, ZL18 10 -> ~4 s): big
crown sizes are searched on half / quarter resolution copies, the per-crown
tests run only at the candidate peaks, discs are painted directly, and the
crop-row veto runs at half resolution at ZL19. With ``known`` / ``ignore``
(the overlay passes the trees the models plant, and water / buildings / roads
/ where the canopy network decides) the crown search skips windows holding
no green, dark pixels outside them; mapped woods count towards the minimum
area, so a missed edge of a SegFormer forest is kept.

Prototype and pictures: G:/Ortho4XP_Review/_tmp/dn_probe (crown_v2.py,
lowzoom_colour.py), 2026-11-29.
"""
import math

import cv2
import numpy as np

# Bump when the algorithm changes so polygon caches cannot replay older masks.
SIGNATURE = "woody-texture-5"

CROWN_MIN_ZL = 19          # crowns from here up, colour below
MIN_ZL = 16

# Shared colour reference
LOCAL_REF_M = 120.0        # greenest vegetation within this distance
REF_FLOOR = 0.6            # local reference never under this share of the texture's
REF_GRID = 4               # the local reference works on a grid this much coarser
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
DETAIL_WIN_M = 24.0
MIN_DETAIL = 1.15 / 255.0  # mean absolute brightness residual at crown scale

# Crown rule (ZL19+)
CROWN_RADII_M = (0.75, 1.1, 1.6, 2.3, 3.3, 4.8, 7.0)
MIN_SIGMA_PX = 1.4
PYR_SIGMA = 2.5            # crown sizes this many grid px wide move to a 2x coarser grid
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
    return cv2.blur(a.astype(np.float32, copy=False), (size, size), borderType=cv2.BORDER_REFLECT)


def _disk(metres, mpp):
    size = max(3, int(round(metres / mpp)) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _shrink(a, k):
    h, w = a.shape[:2]
    return cv2.resize(a, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)


def _planes(rgb):
    """(float RGB 0-1, brightness, excess green) of a uint8 RGB image."""
    f = rgb.astype(np.float32)
    f *= np.float32(1 / 255)
    lum = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)          # 0.299 r + 0.587 g + 0.114 b
    total = cv2.transform(f, np.array([[1, 1, 1]], np.float32))
    exg = cv2.transform(f, np.array([[-1, 2, -1]], np.float32))
    exg /= np.maximum(total, 0.06)
    return f, lum, exg


def _colour(rgb):
    _f, lum, exg = _planes(np.ascontiguousarray(rgb[..., :3]))
    return lum, exg


def _texture_refs(lum, exg):
    """(greenness reference, median brightness, black point) of the texture."""
    ex, lu = exg[::4, ::4], lum[::4, ::4]
    veg = ex > VEG_EXG
    ref = float(np.percentile(ex[veg], REF_PERCENTILE)) if veg.sum() > 1000 else 0.3
    return max(ref, 0.05), float(np.median(lu)), float(np.percentile(lu, 0.5))


def _local_ref_small(small, exg_ref, mpp_small):
    """Greenest vegetation nearby, between REF_FLOOR x and 1 x the texture's,
    on the coarse grid ``small`` is on."""
    size = max(3, int(round(LOCAL_REF_M / mpp_small)) | 1)
    loc = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    loc = cv2.blur(loc, (size, size), borderType=cv2.BORDER_REFLECT)
    return np.clip(loc, REF_FLOOR * exg_ref, exg_ref)


def _local_ref(exg_smooth, exg_ref, mpp):
    """_local_ref_small at full resolution."""
    h, w = exg_smooth.shape
    loc = _local_ref_small(_shrink(exg_smooth, REF_GRID), exg_ref, mpp * REF_GRID)
    return cv2.resize(loc, (w, h), interpolation=cv2.INTER_LINEAR)


def _crop_rows(lum, mpp):
    """Long parallel lines (crop rows). Votes are damped so a single straight
    wood edge (a road, a field border) does not outweigh the texture around it.
    Runs on a grid where the 0.7 m gradient smoothing stays over ~1.15 px
    (half resolution at ZL19): same rows, a quarter of the work."""
    h, w = lum.shape
    sigma = max(0.45, 0.7 / mpp)
    k = 1
    while sigma / (2 * k) >= 1.15:
        k *= 2
    small = lum if k == 1 else _shrink(lum, k)
    sm = cv2.GaussianBlur(small, (0, 0), math.sqrt(max((sigma / k) ** 2 - (1 - 1 / (k * k)) / 12, 0.2)))
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    # each pixel's vote weighs sqrt(gradient): faint rows still count, one
    # strong edge does not swamp the window
    wgt = cv2.pow(gx * gx + gy * gy + np.float32(1e-12), -0.375)
    gx *= wgt
    gy *= wgt
    # Pack (gx*gx, gy*gy, gx*gy) once so both scales blur all 3 channels in one SIMD pass.
    st_3ch = np.empty(small.shape + (3,), dtype=np.float32)
    np.multiply(gx, gx, out=st_3ch[..., 0])
    np.multiply(gy, gy, out=st_3ch[..., 1])
    np.multiply(gx, gy, out=st_3ch[..., 2])
    rows = np.zeros(small.shape, bool)
    for metres in ROW_SCALES_M:
        size = max(3, int(round(metres / (mpp * k))) | 1)
        blurred = cv2.blur(st_3ch, (size, size), borderType=cv2.BORDER_REFLECT)
        xx = blurred[..., 0]
        yy = blurred[..., 1]
        xy = blurred[..., 2]
        rows |= cv2.sqrt((xx - yy) ** 2 + 4 * xy * xy) > ROW_COHERENCE * (xx + yy + np.float32(1e-7))
    if k > 1:
        rows = cv2.resize(rows.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return rows


def _remove_small(mask, mpp, min_area_m2, link_m=LINK_M, counted=None):
    """Drop woods under min_area_m2. Pieces within link_m of each other count
    as one wood (a gallery forest along a river is a chain of small pieces),
    but the gaps between them stay open. ``counted`` (trees planted anyway)
    adds to a wood's area without being returned."""
    mask = mask.astype(np.uint8)
    linked = mask if counted is None else mask | counted.astype(np.uint8)
    if link_m > 0:
        h, w = mask.shape
        k = max(1, int(LINK_GRID_M / mpp))
        small = (_shrink(linked, k) > 0).astype(np.uint8)
        small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, _disk(link_m, mpp * k))
        linked = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST) | linked
    _, labels, stats, _ = cv2.connectedComponentsWithStats(linked, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] * mpp * mpp >= min_area_m2
    keep[0] = False
    return keep[labels] & (mask > 0)


def colour_mask(rgb, mpp, tex=None):
    """ZL16-18: dark-green areas, before the minimum area."""
    lum, exg = (tex["lum"], tex["exg"]) if tex else _colour(rgb)
    exg_ref, lum_med, _black = _texture_refs(lum, exg)
    sigma = max(0.7, SMOOTH_M / mpp / 2.5)
    ex_s = cv2.GaussianBlur(exg, (0, 0), sigma)
    lu_s = cv2.GaussianBlur(lum, (0, 0), sigma)
    dark_green = (ex_s >= GREEN_REL * _local_ref(ex_s, exg_ref, mpp)) & (lu_s <= LUM_REL * lum_med)
    m = (_mean(dark_green, SHARE_WIN_M, mpp) >= SHARE).astype(np.uint8)
    close_r = max(1, int(round(CLOSE_M / mpp / 2.0)))
    open_r = max(1, int(round(OPEN_M / mpp / 2.0)))
    if m.any():
        if close_r >= 8:
            d1 = cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 5)
            m = (cv2.distanceTransform((d1 <= float(close_r)).astype(np.uint8), cv2.DIST_L2, 5)
                 > float(close_r)).astype(np.uint8)
        else:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disk(CLOSE_M, mpp))
        if m.any():
            if open_r >= 8:
                e1 = (cv2.distanceTransform(m, cv2.DIST_L2, 5) > float(open_r)).astype(np.uint8)
                m = (
                    (cv2.distanceTransform((e1 == 0).astype(np.uint8), cv2.DIST_L2, 5) <= float(open_r))
                    if e1.any() else np.zeros_like(m, dtype=bool)
                )
            else:
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disk(OPEN_M, mpp)) > 0
        else:
            m = m > 0
    else:
        m = m > 0
    # Dark green ponds and smooth fields can pass the colour test for
    # hectares. Look for variation over several crowns before measuring
    # area, so a smooth interior cannot qualify a narrow rim as a wood.
    # Reuse the crown blur and its buffer on full-size textures.
    cv2.absdiff(lum, lu_s, dst=lu_s)
    textured = _mean(lu_s, DETAIL_WIN_M, mpp) >= MIN_DETAIL
    return m & textured & ~_crop_rows(lum, mpp)


def _blob_scales(lum, mpp):
    """Scale-normalised LoG per crown radius, as (radius m, sigma px, grid
    factor k, LoG, blurred brightness); the last two on a grid k times
    coarser than the texture. Big crowns are searched on half / quarter
    resolution copies, where their sigma is still >= PYR_SIGMA grid px."""
    h, w = lum.shape
    pyramid = {1: lum}
    scales = []
    for rad_m in CROWN_RADII_M:
        s = rad_m / mpp / math.sqrt(2)
        if s < min(MIN_SIGMA_PX, LONE_MIN_SIGMA_PX):
            continue
        k = 1
        while s / (2 * k) >= PYR_SIGMA and min(h, w) // (2 * k) >= 16:
            k *= 2
        if k not in pyramid:
            q = max(q for q in pyramid if q < k)
            pyramid[k] = _shrink(pyramid[q], k // q)
        gl, log = _log(pyramid[k], s, k)
        if k > 1:
            log *= np.float32(_coarse_gain(s, k))
        scales.append((rad_m, s, k, log, gl))
    return scales


def _log(base, s, k):
    """(blurred, scale-normalised LoG) of ``base``, a k x coarser copy, for sigma s full px."""
    # the k x k averaging has already blurred by ~1/12 grid px^2
    sk = math.sqrt(max((s / k) ** 2 - (1 - 1 / (k * k)) / 12, 0.25))
    gl = cv2.GaussianBlur(base, (0, 0), sk)
    log = cv2.Laplacian(gl, cv2.CV_32F, ksize=3)           # = Sobel xx + Sobel yy
    log *= np.float32((s / k) ** 2)
    return gl, log


_GAINS = {}


def _coarse_gain(s, k):
    """Full / coarse response to a crown-sized disc. The coarse grid reads crowns
    1-3 % weaker, enough to hand them to the finer neighbouring size and paint
    them too small; this puts both grids on the same footing."""
    key = (round(s, 3), k)
    if key not in _GAINS:
        n = int(math.ceil(12 * s / k)) * k
        disc = np.zeros((n, n), np.float32)
        cv2.circle(disc, (n // 2, n // 2), max(1, int(round(s * math.sqrt(2)))), 1.0, -1)
        c = n // 2
        full = -_log(disc, s, 1)[1][c - k:c + k, c - k:c + k].min()      # bright disc: LoG < 0
        coarse = -_log(_shrink(disc, k), s, k)[1][c // k - 1:c // k + 1, c // k - 1:c // k + 1].min()
        _GAINS[key] = float(full / coarse) if coarse > 0 else 1.0
    return _GAINS[key]


def _roundish(gl, ys, xs):
    """Hessian test at the given grid pixels: a blob, not an edge or a saddle."""
    h, w = gl.shape
    rows = (np.clip(ys - 1, 0, h - 1), ys, np.clip(ys + 1, 0, h - 1))
    cols = (np.clip(xs - 1, 0, w - 1), xs, np.clip(xs + 1, 0, w - 1))
    g = [[gl[r, c].astype(np.float64) for c in cols] for r in rows]
    # 3x3 Sobel second derivatives, as cv2.Sobel computes them
    lxx = sum(wt * (g[i][0] - 2 * g[i][1] + g[i][2]) for i, wt in enumerate((1, 2, 1)))
    lyy = sum(wt * (g[0][j] - 2 * g[1][j] + g[2][j]) for j, wt in enumerate((1, 2, 1)))
    lxy = g[0][0] - g[0][2] - g[2][0] + g[2][2]
    det = lxx * lyy - lxy * lxy
    return (det > 0) & ((lxx + lyy) ** 2 < det * (EDGE_RATIO + 1) ** 2 / EDGE_RATIO)


def _on_grid(a, k_from, k_to, shape):
    """Another scale's response on this scale's grid (max over finer cells)."""
    if k_from == k_to:
        return a
    if k_from < k_to:
        r = k_to // k_from
        hh, ww = shape
        m = cv2.dilate(a, np.ones((r, r), np.uint8), anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
        return np.ascontiguousarray(m[:hh * r:r, :ww * r:r])
    return cv2.resize(a, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def _peaks(resps, grids, i, s):
    """Grid pixels where resps[i] is a local maximum that also beats the
    neighbouring scales (one size per crown)."""
    k, resp = grids[i], resps[i]
    best = resp
    for j in (i - 1, i + 1):
        if 0 <= j < len(resps):
            best = np.maximum(best, _on_grid(resps[j], grids[j], k, resp.shape))
    # the full-resolution window (int(round(2 s)) | 1 px), never wider on a coarse grid
    size = int(round(2 * s)) | 1
    size = max(3, size if k == 1 else (size // k - 1) | 1)
    best = cv2.dilate(best, cv2.getStructuringElement(cv2.MORPH_RECT, (size, size)))
    return np.nonzero((resp > 0) & (resp >= best))


def _full_res(ys, xs, k, shape):
    if k == 1:
        return ys, xs
    return np.minimum(ys * k + k // 2, shape[0] - 1), np.minimum(xs * k + k // 2, shape[1] - 1)


class _BoxMeans:
    """Means over squares around given pixels, from integral images
    (a multi-channel plane gives one column per channel)."""

    def __init__(self, *planes):
        self.h, self.w = planes[0].shape[:2]
        self.sums = [cv2.integral(np.ascontiguousarray(p, dtype=np.float32)) for p in planes]

    def __call__(self, ys, xs, half):
        y0, y1 = np.clip(ys - half, 0, self.h), np.clip(ys + half + 1, 0, self.h)
        x0, x1 = np.clip(xs - half, 0, self.w), np.clip(xs + half + 1, 0, self.w)
        n = ((y1 - y0) * (x1 - x0)).astype(np.float64)
        out = []
        for sm in self.sums:
            m = sm[y1, x1] - sm[y0, x1] - sm[y1, x0] + sm[y0, x0]
            out.append(m / (n[:, None] if m.ndim == 2 else n))
        return out


def _paint(marks_ys, marks_xs, rpx, shape, out):
    """Discs of radius rpx (the same pixels an elliptic dilate would set) at the marks."""
    if len(marks_ys):
        r = max(1, int(round(rpx)))
        dy, dx = np.nonzero(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
        dy, dx = (dy - r).astype(np.int32), (dx - r).astype(np.int32)
        h, w = shape
        for start in range(0, len(marks_ys), 4096):           # bounded memory
            yy = marks_ys[start:start + 4096, None].astype(np.int32) + dy
            xx = marks_xs[start:start + 4096, None].astype(np.int32) + dx
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            out[yy[ok], xx[ok]] = 1


class _Texture:
    """Colour planes and integral images shared by the crown searches."""

    def __init__(self, rgb):
        self.f, self.lum, self.exg = _planes(np.ascontiguousarray(rgb[..., :3]))
        self._el = None
        self._refs = None

    def exg_lum_means(self):
        if self._el is None:
            self._el = _BoxMeans(self.exg, self.lum)
        return self._el

    def refs(self):
        if self._refs is None:
            self._refs = _texture_refs(self.lum, self.exg)
        return self._refs


# Search only where it can add trees: windows of SEARCH_TILE_PX holding green
# pixels that no model plants yet, each with enough margin for the biggest crown.
SEARCH_TILE_PX = 512
SEARCH_WHOLE = 0.7          # more windows than this share of the texture: search it all


def _scale_list(mpp):
    """(radius m, sigma px, for crown cover, for lone crowns) per crown size this zoom resolves."""
    out = []
    for rad_m in CROWN_RADII_M:
        s = rad_m / mpp / math.sqrt(2)
        cover, lone = s >= MIN_SIGMA_PX, rad_m >= LONE_MIN_R_M and s >= LONE_MIN_SIGMA_PX
        if cover or lone:
            out.append((rad_m, s, cover, lone))
    return out


def _search_windows(tex, mpp, known, ignore, lone_only):
    """Core (y0, y1, x0, x1) windows to search, or None for the whole texture.
    A window is searched when it holds at least half a smallest crown of
    pixels a crown could be made of - green, and dark for the texture or for
    the ground around - outside ``known`` (trees already planted) and
    ``ignore``. Searched windows next to each other in a row are merged, so
    the margin each needs is not paid twice."""
    if known is None and ignore is None:
        return None
    sizes = [(r, s) for r, s, cover, lone in _scale_list(mpp) if (lone if lone_only else (cover or lone))]
    if not sizes:
        return []
    exg_ref, lum_med, black = tex.refs()
    lum = tex.lum
    # the weakest green and darkest-needed brightness either test still accepts
    # (a box mean always has a pixel at least that green / that dark)
    need = tex.exg >= 0.8 * min(0.025, CROWN_GREEN_REL * REF_FLOOR * exg_ref)
    ground = np.maximum(*(_mean(lum, 2 * LONE_RING * r, mpp) for r in (sizes[0][0], sizes[-1][0])))
    lum_max = CROWN_LUM_REL * lum_med + 0.2 * black if not lone_only else 0.0
    need &= (lum <= LONE_MAX_CONTRAST / 0.9 * ground) | (lum <= lum_max)
    if known is not None:
        need &= ~known.astype(bool)
    if ignore is not None:
        need &= ~ignore.astype(bool)
    need_px = max(1, int(0.5 * math.pi * (sizes[0][0] / mpp) ** 2))
    h, w = need.shape
    t = SEARCH_TILE_PX
    wins = []
    for y0 in range(0, h, t):
        run = None
        for x0 in range(0, w, t):
            if np.count_nonzero(need[y0:y0 + t, x0:x0 + t]) >= need_px:
                run = [y0, min(h, y0 + t), run[2] if run else x0, min(w, x0 + t)]
            elif run:
                wins.append(tuple(run))
                run = None
        if run:
            wins.append(tuple(run))
    area = sum((y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in wins)
    return None if area > SEARCH_WHOLE * h * w else wins


def _find_peaks(lum, mpp, windows=None, cover=True, lone=True):
    """Crown candidates over the texture or the given windows:
    {'cover': [(rad m, sigma, ys, xs, |LoG|)], 'lone': [(rad m, sigma, ys, xs)]},
    full-resolution pixels, roundish blobs only."""
    h, w = lum.shape
    sizes = _scale_list(mpp)
    found = {"cover": {}, "lone": {}}
    if windows is None:
        windows, pad = [(0, h, 0, w)], 0
    else:
        s_max = max((s for _r, s, *_ in sizes), default=0.0)
        pad = int(math.ceil(4 * s_max / 16)) * 16            # blur reach + peak window
    for y0, y1, x0, x1 in windows:
        py0, px0 = max(0, y0 - pad) // 16 * 16, max(0, x0 - pad) // 16 * 16
        py1, px1 = min(h, y1 + pad), min(w, x1 + pad)
        scales = _blob_scales(lum[py0:py1, px0:px1], mpp)
        shape = (py1 - py0, px1 - px0)
        for kind, want, resp_of in (("cover", cover, np.abs), ("lone", lone, lambda a: np.maximum(a, 0))):
            if not want:
                continue
            use = [n for n, sc in enumerate(scales)
                   if (sc[1] >= MIN_SIGMA_PX if kind == "cover"
                       else sc[0] >= LONE_MIN_R_M and sc[1] >= LONE_MIN_SIGMA_PX)]
            resps = [resp_of(scales[n][3]) for n in use]
            grids = [scales[n][2] for n in use]
            for i, n in enumerate(use):
                rad_m, s, k, _log, gl = scales[n]
                gy, gx = _peaks(resps, grids, i, s)
                keep = _roundish(gl, gy, gx)
                gy, gx = gy[keep], gx[keep]
                ys, xs = _full_res(gy, gx, k, shape)
                ys, xs = ys + py0, xs + px0
                inside = (ys >= y0) & (ys < y1) & (xs >= x0) & (xs < x1)
                part = [ys[inside], xs[inside]]
                if kind == "cover":
                    part.append(resps[i][gy[inside], gx[inside]])
                found[kind].setdefault((rad_m, s), []).append(part)
    out = {}
    for kind, per in found.items():
        out[kind] = [(rad_m, s, *[np.concatenate(col) for col in zip(*parts)])
                     for (rad_m, s), parts in sorted(per.items())]
    return out


def crown_cover(rgb, mpp, tex=None, peaks=None):
    """ZL19+: share of each COVER_WIN_M window covered by detected crowns."""
    tex = tex or _Texture(rgb)
    lum, exg = tex.lum, tex.exg
    if peaks is None:
        peaks = _find_peaks(lum, mpp, lone=False)
    exg_ref, lum_med, black = tex.refs()
    sigma = max(1.0, 3.0 / mpp)
    small = cv2.GaussianBlur(_shrink(exg, REF_GRID), (0, 0),
                             math.sqrt(max((sigma / REF_GRID) ** 2 - 1 / 12, 0.25)))
    ref = _local_ref_small(small, exg_ref, mpp * REF_GRID)
    lum_max = CROWN_LUM_REL * lum_med + 0.2 * black
    means = tex.exg_lum_means()
    local_half = max(3, int(round(10.0 / mpp)) | 1) // 2
    cover = np.zeros(lum.shape, np.uint8)
    for rad_m, s, ys, xs, strength in peaks["cover"]:
        if ys.size == 0:
            continue
        local = np.maximum(means(ys, xs, local_half)[1] - 0.8 * black, 0.04)
        ex_p, lu_p = means(ys, xs, max(1, int(round(s))))
        ref_p = ref[np.minimum(ys // REF_GRID, ref.shape[0] - 1), np.minimum(xs // REF_GRID, ref.shape[1] - 1)]
        ok = (strength >= MIN_STRENGTH * local) & (ex_p >= CROWN_GREEN_REL * ref_p) & (lu_p <= lum_max)
        _paint(ys[ok], xs[ok], rad_m / mpp, lum.shape, cover)
    return _mean(cover, COVER_WIN_M, mpp), lum


def _ground_peaks(means, ys, xs, rad_m, mpp, inner, light, ground, output):
    """Collect small, moderately dark crowns below the single-tree contrast.

    Check the inner disc and its rim in eight directions. An edge, roof
    corner or narrow shadow seldom has green foliage and relief all around.
    Coordinates are fractional pixel centres for the coarser placement grid.
    """
    red, green, blue = inner.T
    candidate = ((light > LONE_MAX_CONTRAST * ground) & (light <= 0.80 * ground)
                 & (green > 1.06 * red) & (green > 1.14 * blue))
    y, x = ys[candidate], xs[candidate]
    if not len(y):
        return
    r = rad_m / mpp
    angles = np.arange(8) * (math.pi / 4)

    def ring(scale):
        yy = y[:, None] + np.rint(scale * r * np.sin(angles)).astype(int)
        xx = x[:, None] + np.rint(scale * r * np.cos(angles)).astype(int)
        yy = yy.clip(0, means.h - 1)
        xx = xx.clip(0, means.w - 1)
        return [a.reshape(-1, 8) for a in means(yy.ravel(), xx.ravel(), max(1, round(0.2 * r)))]

    exg, core = ring(0.72)
    outer, rim = ring(1.65)
    keep = (((exg > 0.07) & (core < 0.92 * ground[candidate, None])).sum(axis=1) >= 6)
    keep &= (rim > 1.14 * core).sum(axis=1) >= 5
    # The tip of a narrow strip has a round response, but one direction
    # continues into the strip at the same depth as the centre.
    keep &= (rim > 1.05 * light[candidate, None]).all(axis=1)
    keep &= exg.mean(axis=1) > outer.mean(axis=1) + 0.035
    if keep.any():
        score = 1 - light[candidate][keep] / ground[candidate][keep]
        output.append(np.column_stack(((y[keep] + 0.5) / means.h, (x[keep] + 0.5) / means.w,
                                       np.full(len(score), rad_m), score)))


def _box_means_direct(plane, ys, xs, half):
    """Exact square-window means without allocating a full-frame float64 integral."""
    h, w = plane.shape[:2]
    out = np.empty((len(ys), plane.shape[2]) if plane.ndim == 3 else (len(ys),), dtype=np.float64)
    for i in range(len(ys)):
        y = int(ys[i])
        x = int(xs[i])
        y0 = 0 if y < half else y - half
        y1 = h if y + half + 1 > h else y + half + 1
        x0 = 0 if x < half else x - half
        x1 = w if x + half + 1 > w else x + half + 1
        out[i] = plane[y0:y1, x0:x1].mean(axis=(0, 1), dtype=np.float64)
    return out


def lone_crowns(rgb, mpp, tex=None, peaks=None, ground_peaks=None):
    """Discs (uint8 0/1) of single crowns: dark, round, green blobs on lighter ground."""
    tex = tex or _Texture(rgb)
    lum = tex.lum
    if peaks is None:
        peaks = _find_peaks(lum, mpp, cover=False)
    out = np.zeros(lum.shape, np.uint8)
    lone_entries = [entry for entry in peaks["lone"] if entry[2].size > 0]
    if not lone_entries:
        return out
    total_peaks = sum(int(entry[2].size) for entry in lone_entries)
    # Building a 3-channel 4096x4096 float64 integral image costs ~403 MB and
    # ~200 ms; when there are few peaks or they lie in a sub-box, avoid it.
    if total_peaks < 512:
        rgb_means = None
    else:
        max_half = max(max(1, int(round(0.6 * (rad_m / mpp)))) for rad_m, _, _, _ in lone_entries)
        y_min = max(0, min(int(ys.min()) for _, _, ys, _ in lone_entries) - max_half)
        y_max = min(lum.shape[0], max(int(ys.max()) for _, _, ys, _ in lone_entries) + max_half + 1)
        x_min = max(0, min(int(xs.min()) for _, _, _, xs in lone_entries) - max_half)
        x_max = min(lum.shape[1], max(int(xs.max()) for _, _, _, xs in lone_entries) + max_half + 1)
        rgb_means = (_BoxMeans(tex.f[y_min:y_max, x_min:x_max]), y_min, x_min)
    lum_means = tex.exg_lum_means()
    for rad_m, _s, ys, xs in lone_entries:
        rpx = rad_m / mpp
        half = max(1, int(round(0.6 * rpx)))
        if rgb_means is None:
            inner = _box_means_direct(tex.f, ys, xs, half)
        else:
            bm, oy, ox = rgb_means
            inner = bm(ys - oy, xs - ox, half)[0]
        r_in, g_in, b_in = inner[:, 0], inner[:, 1], inner[:, 2]
        l_in = 0.299 * r_in + 0.587 * g_in + 0.114 * b_in
        ground = lum_means(ys, xs, max(2, int(round(LONE_RING * rpx))))[1]
        ok = ((l_in <= LONE_MAX_CONTRAST * ground)
              & (g_in >= LONE_G_OVER_R * r_in) & (g_in >= LONE_G_OVER_B * b_in))
        if ground_peaks is not None and rad_m <= 2.3:
            _ground_peaks(lum_means, ys, xs, rad_m, mpp, inner, l_in, ground, ground_peaks)
        _paint(ys[ok], xs[ok], rpx, lum.shape, out)
    return out


def woody_mask(rgb, mpp, zl, *, min_area_m2=MIN_AREA_M2, link_m=None, lone=True,
               known=None, ignore=None, ground_peaks=None):
    """Native uint8 0/1 mask of woody areas (and, with ``lone``, single crowns) for a ZL16+ texture.

    ``known``: trees the overlay already plants there (bool, texture size). The
    crown search skips them, and at ZL19 they count towards a wood's minimum
    area, so a missed edge of a mapped forest is kept. ``ignore``: pixels whose
    result does not matter (water, where the canopy network decides); not
    searched, not counted. Either one only changes the result inside them,
    and near the edge of a skipped window. An optional list ``ground_peaks``
    collects separate low-plant candidates at ZL18+ without changing trees."""
    if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected HxWx3 uint8 RGB")
    if not math.isfinite(mpp) or mpp <= 0:
        raise ValueError("metres/pixel must be positive and finite")
    rgb = np.ascontiguousarray(rgb[..., :3])
    for m in (known, ignore):
        if m is not None and m.shape != rgb.shape[:2]:
            raise ValueError("known / ignore masks must match the texture size")
    crowns = int(zl) >= CROWN_MIN_ZL
    tex = _Texture(rgb)
    peaks = None
    if crowns or lone:
        windows = _search_windows(tex, mpp, known, ignore, lone_only=not crowns)
        peaks = _find_peaks(tex.lum, mpp, windows, cover=crowns, lone=lone)
    if crowns:
        cover, lum = crown_cover(rgb, mpp, tex, peaks)
        woody = (cover >= CLOSED_COVER) & ~_crop_rows(lum, mpp)
    else:
        woody = colour_mask(rgb, mpp, {"lum": tex.lum, "exg": tex.exg})
    if link_m is None:
        link_m = LINK_M if crowns else 0.0
    counted = known if (crowns and known is not None) else None
    woody = _remove_small(woody, mpp, min_area_m2, link_m, counted).astype(np.uint8)
    if lone:
        woody |= lone_crowns(rgb, mpp, tex, peaks, ground_peaks if zl >= 18 else None)
    return woody
