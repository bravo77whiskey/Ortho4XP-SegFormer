"""Locate groups of tall grass and low shrubs on uneven, open ground.

We infer a suitable patch of habitat, not individual plants from metre pixels.
An anchor is a local dip in lightness among other such dips. Both the dip and
its surroundings are measured on open grass alone so a tree shadow or a sharp
boundary with a different land cover cannot by itself make a row of plants.
"""
import math

import cv2
import numpy as np

# Ground-level mixes from XP12's library. Green mixes are seasonal. The dry
# grass mix includes small stones, so reserve it for yellowing rough ground.
GRASS, LOW, MIXED, DENSE, TALL, DRY = range(6)
FORESTS = tuple("lib/vegetation/planters/ground/" + name + ".for"
                for name in ("grass_green_1", "shrubs_green_4", "shrubs_green_1",
                             "shrubs_green_2", "shrubs_green_3", "grass_dry_1"))
MAX_HEIGHT_M = 1.2


def crown_sites(peaks, classes, trees, excluded, airfield, heights, caps, mpp):
    """Select sparse ground mixes around small crown peaks, in image fractions.

    Keep these separate from the grass pass. Each resolved crown earns one
    point, with no satellites. The canopy model can veto a high crown but
    a low reading alone never qualifies a patch.
    """
    if not peaks:
        return []
    a = np.vstack(peaks)
    h, w = classes.shape
    y, x = (a[:, :2] * (h, w)).astype(int).T
    candidates = np.flatnonzero(classes[y, x] == 2)
    # Stronger peaks win within 5 m, including peaks at a different scale.
    order = candidates[np.argsort(-a[candidates, 3], kind="stable")]
    cells = {}
    sites = []
    margin = max(1, math.ceil(4 / mpp))
    ch, cw = heights.shape
    for i in order:
        fy, fx, radius, strength = a[i]
        cy, cx = y[i], x[i]
        roi = np.s_[max(0, cy-margin):cy+margin+1, max(0, cx-margin):cx+margin+1]
        if (excluded[roi].any() or airfield[roi].any() or trees[roi].any()
                or (classes[roi] != 2).any()):
            continue
        if caps is not None and caps[roi].min() < MAX_HEIGHT_M:
            continue
        # Height maps may be coarser or finer than the polygon grid.
        ry, rx = radius / (h * mpp), radius / (w * mpp)
        top = heights[max(0, int((fy-ry)*ch)):math.ceil((fy+ry)*ch),
                      max(0, int((fx-rx)*cw)):math.ceil((fx+rx)*cw)].max()
        if not 0 <= top <= MAX_HEIGHT_M:
            continue
        my, mx = fy * h * mpp, fx * w * mpp
        gy, gx = int(my // 5), int(mx // 5)
        if any((my-yy)**2 + (mx-xx)**2 < 25
               for j in range(gy-1, gy+2) for k in range(gx-1, gx+2)
               for yy, xx in cells.get((j, k), ())):
            continue
        cells.setdefault((gy, gx), []).append((my, mx))
        if radius <= 1.1:
            kind = GRASS if strength < 0.26 else LOW
        elif radius <= 1.6:
            kind = LOW if strength < 0.26 else MIXED
        else:
            kind = TALL if top >= 0.6 else DENSE if strength >= 0.28 else MIXED
        sites.append((fy, fx, kind))
    return sites


def sites(lab, cls, allowed, mpp, seed):
    """Return (row, column, forest index) for each site, at pixel centres."""
    empty = np.empty((0, 3), np.int32)
    if mpp > 2.6 or not allowed.any():
        return empty
    light, a, b = np.moveaxis(lab, -1, 0)
    open_grass = allowed & (cls == 2) & (a < -4) & (b > 7) & (light > 22)
    if not open_grass.any():
        return empty

    def mean(values, metres):
        n = max(3, round(metres / mpp) | 1)
        return cv2.blur(values, (n, n))

    # Restrict the background estimate to similar ground. A single dark
    # pixel is weak evidence unless the surrounding 14 m is also mottled.
    weight = open_grass.astype(np.float32)
    share = mean(weight, 14)
    dip = mean(weight * light, 14) / np.maximum(share, 0.01) - light
    dip[~open_grass] = 0
    del weight
    rough = mean(np.minimum(np.abs(dip), 10), 14)
    support = open_grass & (share > 0.42) & (rough > 1.8)
    del share, open_grass
    if not support.any():
        return empty
    # Mowing lines, crop rows and straight boundaries have a dominant axis.
    gx = cv2.Sobel(dip, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(dip, cv2.CV_32F, 0, 1)
    xx, yy, xy = (mean(v, 16) for v in (gx * gx, gy * gy, gx * gy))
    support &= cv2.magnitude(xx - yy, 2 * xy) < 0.62 * (xx + yy)
    del gx, gy
    trees = (cls == 5).astype(np.float32)
    wooded = mean(trees, 28) > 0.08
    nearby = mean(trees, 52) > 0.04
    del trees
    # Away from trees, mixed soils, building sites and turf can also look
    # uneven. Only accept a strong green patch within the roughest grass.
    isolated = (rough > 4.2) & (a < -10) & (b > 12)
    score = np.minimum(dip, 13) + np.minimum(rough, 6)
    score[~(support & (dip > 3.5) & (wooded | (nearby & (rough > 2.6)) | isolated))] = 0
    # Break ties before non-maximum suppression, especially on flat JPEG blocks.
    rng = np.random.default_rng(seed)
    candidates = score > 0
    score[candidates] += rng.uniform(0, 1.5, candidates.sum())
    # Sparse in the open, closer together on the broken edges of woodland.
    def peaks_at(radius):
        size = 2 * max(1, round(radius / mpp)) + 1
        return candidates & (score == cv2.dilate(score, np.ones((size, size), np.uint8)))

    peaks = peaks_at(12) | (wooded & (rough > 3.2) & peaks_at(7))
    y, x = np.nonzero(peaks)
    if not len(x):
        return empty
    # Follow the local texture across its gradient. Some patches spread
    # into long drifts, others stay compact or have just one plant.
    angle = 0.5 * np.arctan2(2 * xy[y, x], xx[y, x] - yy[y, x]) + np.pi / 2
    del xx, yy, xy, score
    angle += rng.normal(0, 0.35, len(x))
    return _groups(y, x, angle, wooded, nearby, support, dip, rough, a, b, mpp, rng)


def _groups(y, x, angle, wooded, nearby, support, dip, rough, a, b, mpp, rng):
    """Layer a woody core, lower spreading shrubs and a broken grass margin."""
    n = len(x)
    edge = wooded[y, x]
    rich = rough[y, x] > 4
    # Species vary between groups. A group shares a dominant mix instead
    # of drawing a different species distribution for every neighbour.
    core = rng.choice([LOW, MIXED, DENSE, TALL], n, p=[0.15, 0.4, 0.30, 0.15])
    core[(core == TALL) & ~rich] = MIXED
    centres = np.where(edge, core, np.where(nearby[y, x], LOW, GRASS))
    dry = (a[y, x] > -10) & (b[y, x] > 15)
    centres[~edge & dry] = DRY
    groups = [np.column_stack((y, x, centres))]
    count = rng.integers(0, 4 + 3 * edge + 2 * rich)
    reach = rng.uniform(2.1, 5.5, n)
    aspect = rng.uniform(0.35, 1, n)
    phase = rng.uniform(0, 2 * np.pi, n)
    for i in range(count.max()):
        ids = np.flatnonzero(count > i)
        t = phase[ids] + i * 2.4 + rng.normal(0, 0.3, len(ids))
        radius = np.sqrt((i + 1) / count[ids]) * reach[ids]
        u, v = radius * np.cos(t), radius * np.sin(t) * aspect[ids]
        cs, sn = np.cos(angle[ids]), np.sin(angle[ids])
        cy = y[ids] + np.rint((u * sn + v * cs) / mpp).astype(int)
        cx = x[ids] + np.rint((u * cs - v * sn) / mpp).astype(int)
        valid = (cy >= 0) & (cy < support.shape[0]) & (cx >= 0) & (cx < support.shape[1])
        cy, cx, ids = cy[valid], cx[valid], ids[valid]
        keep = support[cy, cx] & (dip[cy, cx] > -3)
        cy, cx, ids = cy[keep], cx[keep], ids[keep]
        distance = np.hypot(cy - y[ids], cx - x[ids]) * mpp
        kind = np.where((a[cy, cx] > -10) & (b[cy, cx] > 15), DRY, GRASS)
        kind[nearby[cy, cx] & (distance < 2.7) & (dip[cy, cx] > 0)] = LOW
        inner = wooded[cy, cx] & edge[ids] & (distance < 1.6) & (dip[cy, cx] > 2)
        kind[inner] = centres[ids[inner]]
        groups.append(np.column_stack((cy, cx, kind)))
    points = np.concatenate(groups).astype(np.int32)
    # A coarse pixel may receive more than one companion. Keep the centre first.
    _, first = np.unique(points[:, 0] * support.shape[1] + points[:, 1], return_index=True)
    return points[first]


def clear_ground(grass, hard, strips, pavement, mpp):
    """Keep the whole clump off roads, pavement and the runway strip."""
    r = math.ceil(4 / mpp)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    allowed = grass & ~cv2.dilate((hard | strips).astype(np.uint8), kernel).astype(bool)
    if pavement is not None and pavement.any():
        # Keep maintained taxiway islands clear even where their mowing
        # pattern and patches of bare soil read as rough grass.
        allowed &= cv2.distanceTransform((~pavement).astype(np.uint8), cv2.DIST_L2, 5) * mpp > 28
    return allowed
