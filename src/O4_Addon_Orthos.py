"""Orthophotos that scenery packs drape over the ground.

Many airport packs (and a few ortho-only packs) ship their own photos as
draped polygons: a pack-local .pol with LOAD_CENTER and TEXTURE_NOWRAP, placed
in the pack's DSF with per-vertex texture coordinates (polygon parameter
65535, points "lon lat s t").  In the sim those photos cover the Ortho4XP
ortho, so whatever is built from the ortho there -- the grass -- should look
at them instead.

find_photo_patches() collects them for one tile from every enabled pack in
scenery_packs.ini; paint() pastes them over an image of a texture footprint in
X-Plane's draw order, the way the sim shows them.

Only photos a pack defines itself are read: a photo .pol taken from another
pack's library is skipped (none of the surveyed packs do that).
"""

import math
import os
import re
from collections import namedtuple

import cv2
import numpy as np
from PIL import Image

# One draped photo polygon.  rings: [outer, hole, ...], each an (n, 4) array of
# lon, lat, s, t.  order: draw order (lower first).  bbox: lat_s, lon_w, lat_n, lon_e.
PhotoPatch = namedtuple("PhotoPatch", "pack texture rings bbox order")

# X-Plane's draped layer groups, bottom to top.
LAYER_GROUPS = ("terrain", "beaches", "shoulders", "taxiways", "runways", "markings",
                "airports", "footprints", "roads", "objects", "light_objects", "cars")
OWN_PACK_RE = re.compile(r"^[a-z]?Ortho4XP_|^O4XP_", re.I)
UV_PARAM = 65535                         # draped polygon with per-vertex s, t
PHOTO_CACHE_BYTES = 256 << 20            # decoded (shrunk) photos kept per worker


def _merc_y(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def read_photo_pol(pol_path):
    """(texture path, layer rank) of a photo .pol, or None for any other .pol."""
    try:
        with open(pol_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    texture, load_center, rank = None, False, 0
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        if key in ("TEXTURE", "TEXTURE_NOWRAP") and len(parts) > 1:
            texture = line.split(None, 1)[1].strip()
        elif key == "LOAD_CENTER":
            load_center = True
        elif key == "LAYER_GROUP" and len(parts) > 1:
            group = parts[1].lower()
            offset = int(parts[2]) if len(parts) > 2 and re.fullmatch(r"-?\d+", parts[2]) else 0
            base = LAYER_GROUPS.index(group) if group in LAYER_GROUPS else 0
            rank = base * 100 + offset
    if not (texture and load_center):
        return None
    path = os.path.join(os.path.dirname(pol_path), texture.replace("\\", "/"))
    return (path, rank) if os.path.isfile(path) else None


def dsf_photo_patches(text_path, pack_dir, pack_name, pack_rank):
    """Photo polygons of one disassembled DSF."""
    defs, out = [], []
    keep, windings, ring, n = None, [], None, 0
    with open(text_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("POLYGON_POINT "):
                if ring is not None:
                    parts = line.split()
                    if len(parts) >= 5:
                        ring.append([float(v) for v in parts[1:5]])
            elif line.startswith("BEGIN_WINDING"):
                ring = [] if keep else None
            elif line.startswith("END_WINDING"):
                if ring and len(ring) >= 3:
                    windings.append(np.asarray(ring, np.float64))
                ring = None
            elif line.startswith("BEGIN_POLYGON "):
                parts = line.split()
                idx, param = int(parts[1]), int(parts[2])
                keep = defs[idx] if idx < len(defs) and param == UV_PARAM else None
                windings = []
            elif line.startswith("END_POLYGON"):
                if keep and windings:
                    outer = windings[0]
                    bbox = (outer[:, 1].min(), outer[:, 0].min(), outer[:, 1].max(), outer[:, 0].max())
                    out.append(PhotoPatch(pack_name, keep[0], windings, bbox, (keep[1], pack_rank, n)))
                    n += 1
                keep, windings = None, []
            elif line.startswith("POLYGON_DEF "):
                rel = line.split(" ", 1)[1].strip().replace("\\", "/")
                photo = None
                if rel.lower().endswith(".pol"):
                    photo = read_photo_pol(os.path.join(pack_dir, rel))
                defs.append(photo)
    return out


def find_photo_patches(custom_scenery_dir, lat, lon, dsftool_path, cache_dir, log=print):
    """Photo polygons in tile (lat, lon) from all enabled scenery packs, in draw order."""
    import O4_Scenery_Packs as PACKS
    dsf_name = f"{lat:+03d}{lon:+04d}.dsf"
    matches = PACKS.find_active_custom_scenery_dsfs(custom_scenery_dir, dsf_name)
    n_packs = len(matches)
    patches, used = [], []
    for rank, (folder, dsf, pack_dir) in enumerate(matches):
        if OWN_PACK_RE.match(folder):
            continue
        defs = PACKS.read_dsf_definitions(dsf, dsftool_path)
        if defs is not None and not any(
                p.lower().endswith(".pol") and read_photo_pol(os.path.join(pack_dir, p.replace("\\", "/")))
                for p in defs.get("polygon", [])):
            continue
        try:
            text = PACKS.ensure_cached_dsf_text(dsf, dsftool_path, cache_dir)
            found = dsf_photo_patches(text, pack_dir, folder, n_packs - rank)   # higher in the ini draws later
        except Exception as exc:              # unreadable DSF: that pack's photos are skipped
            log(f"[Grass] {folder}: DSF unreadable, its photos skipped: {exc}")
            continue
        if found:
            patches.extend(found)
            used.append(f"{folder} ({len(found)})")
    patches.sort(key=lambda p: p.order)
    if used:
        log(f"[Grass] addon photos: " + ", ".join(used))
    return patches


def patches_in(patches, bbox):
    lat_s, lon_w, lat_n, lon_e = bbox
    return [p for p in patches
            if p.bbox[0] <= lat_n and p.bbox[2] >= lat_s and p.bbox[1] <= lon_e and p.bbox[3] >= lon_w]


# ── painting ─────────────────────────────────────────────────────────────────
def _triangulate(pts):
    """Ear clipping of a simple polygon (n, 2): index triples."""
    idx = list(range(len(pts)))
    if len(idx) > 1 and np.allclose(pts[idx[0]], pts[idx[-1]]):
        idx.pop()
    x, y = pts[idx, 0], pts[idx, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if area < 0:
        idx.reverse()

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    tris, guard = [], 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        n = len(idx)
        for k in range(n):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % n]
            a, b, c = pts[i0], pts[i1], pts[i2]
            if cross(a, b, c) <= 0:
                continue
            if any(cross(a, b, pts[j]) >= 0 and cross(b, c, pts[j]) >= 0 and cross(c, a, pts[j]) >= 0
                   for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:                                  # degenerate: fan the rest
            break
    for k in range(1, len(idx) - 1):
        tris.append((idx[0], idx[k], idx[k + 1]))
    return tris


class PhotoReader:
    """Decoded photos as RGBA, at a resolution near the target's, cached."""

    def __init__(self, max_bytes=PHOTO_CACHE_BYTES):
        self.cache, self.max_bytes, self.sizes = {}, max_bytes, {}

    def size(self, path):
        if path not in self.sizes:
            with Image.open(path) as probe:
                self.sizes[path] = probe.size
        return self.sizes[path]

    def width(self, path):
        return self.size(path)[0]

    def get(self, path, step):
        key = (path, step)
        if key in self.cache:
            return self.cache[key]
        img = np.asarray(Image.open(path).convert("RGBA"))
        # As decoded, the first row is t = 1 for DDS and PNG alike (checked
        # against Bing at EBCI: upright correlates 0.34, flipped 0.01).
        flip = False
        if step > 1:
            img = cv2.resize(img, (max(1, img.shape[1] // step), max(1, img.shape[0] // step)),
                             interpolation=cv2.INTER_AREA)
        while self.cache and sum(a.nbytes for a, _ in self.cache.values()) + img.nbytes > self.max_bytes:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = (img, flip)
        return img, flip


def paint(img, bbox, patches, reader=None):
    """Paste the photo patches over img (h, w, 3 uint8; rows in Web Mercator
    from bbox's north edge) in draw order.  Returns (img, share covered)."""
    if not patches:
        return img, 0.0
    reader = reader or PhotoReader()
    lat_s, lon_w, lat_n, lon_e = bbox
    h, w = img.shape[:2]
    ym_n, ym_s = _merc_y(lat_n), _merc_y(lat_s)
    m_per_px = (lon_e - lon_w) * 111320 * math.cos(math.radians(0.5 * (lat_s + lat_n))) / w

    def to_px(ring):
        x = (ring[:, 0] - lon_w) / (lon_e - lon_w) * w
        y = (ym_n - _merc_y(ring[:, 1])) / (ym_n - ym_s) * h
        return np.stack([x, y], -1)

    out = img.astype(np.float32)
    covered = np.zeros((h, w), np.float32)
    for p in patches_in(patches, bbox):
        outer = p.rings[0]
        dst = to_px(outer)
        if dst[:, 0].max() < 0 or dst[:, 1].max() < 0 or dst[:, 0].min() >= w or dst[:, 1].min() >= h:
            continue
        # Photo resolution: the patch's ground width over its share of the
        # texture; the photo is shrunk (power of two) to about the target's.
        try:
            tex_w = reader.width(p.texture)
            span_px = max(1.0, float(np.ptp(outer[:, 2])) * tex_w)
            ground_m = float(np.ptp(outer[:, 0])) * 111320 * math.cos(math.radians(float(outer[:, 1].mean())))
            src_m = max(1e-6, ground_m / span_px)
            step = 2 ** max(0, int(math.floor(math.log2(max(1.0, m_per_px / src_m)))))
            src, flip = reader.get(p.texture, step)
        except Exception:                      # unreadable photo: the ortho stays
            continue
        sh, sw = src.shape[:2]
        uv = np.stack([outer[:, 2] * sw, (outer[:, 3] if flip else 1.0 - outer[:, 3]) * sh], -1)
        x0, y0 = max(0, int(math.floor(dst[:, 0].min()))), max(0, int(math.floor(dst[:, 1].min())))
        x1, y1 = min(w, int(math.ceil(dst[:, 0].max())) + 1), min(h, int(math.ceil(dst[:, 1].max())) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        bw, bh = x1 - x0, y1 - y0
        hole_mask = np.zeros((bh, bw), np.uint8)
        for hole in p.rings[1:]:
            cv2.fillPoly(hole_mask, [np.round(to_px(hole) - (x0, y0)).astype(np.int32)], 1)
        rgba = np.zeros((bh, bw, 4), np.float32)
        tri_mask = np.zeros((bh, bw), np.uint8)
        for tri in _triangulate(dst):
            d = (dst[list(tri)] - (x0, y0)).astype(np.float32)
            s = uv[list(tri)].astype(np.float32)
            if abs(float((d[1, 0] - d[0, 0]) * (d[2, 1] - d[0, 1]) - (d[1, 1] - d[0, 1]) * (d[2, 0] - d[0, 0]))) < 1e-6:
                continue
            # Crop warpAffine to this triangle's tight bbox instead of the entire
            # polygon bbox (10-50x fewer warped pixels on multi-triangle orthos).
            tx0 = max(0, int(math.floor(float(d[:, 0].min()))))
            ty0 = max(0, int(math.floor(float(d[:, 1].min()))))
            tx1 = min(bw, int(math.ceil(float(d[:, 0].max()))) + 1)
            ty1 = min(bh, int(math.ceil(float(d[:, 1].max()))) + 1)
            if tx1 <= tx0 or ty1 <= ty0:
                continue
            d_loc = d - np.array([tx0, ty0], dtype=np.float32)
            m = cv2.getAffineTransform(d_loc, s)          # local target pixel -> photo pixel
            warped = cv2.warpAffine(src, m, (tx1 - tx0, ty1 - ty0),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
            tm = np.zeros((ty1 - ty0, tx1 - tx0), np.uint8)
            cv2.fillConvexPoly(tm, np.round(d_loc).astype(np.int32), 1)
            sub_mask = tri_mask[ty0:ty1, tx0:tx1]
            tm &= ~sub_mask & 1
            sel_tri = tm.astype(bool)
            rgba[ty0:ty1, tx0:tx1][sel_tri] = warped[sel_tri]
            sub_mask |= tm
        sel = tri_mask.astype(bool) & ~hole_mask.astype(bool)
        if not sel.any():
            continue
        a = np.where(sel, rgba[..., 3] / 255.0, 0.0)[..., None]
        roi = out[y0:y1, x0:x1]
        roi[:] = roi * (1 - a) + rgba[..., :3] * a
        cov = covered[y0:y1, x0:x1]
        cov[:] = np.maximum(cov, a[..., 0])
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), float((covered > 0.5).mean())


def alpha_mask(bbox, h, w, patches, reader=None):
    """Per-pixel opaque mask of UV-mapped draped pavement polygons (h, w bool).

    Only pixels whose warped texture alpha reaches ``patch.cutoff`` (outside any
    polygon hole) are marked True, so transparent regions inside a draped
    polygon keep their grass.
    """
    out = np.zeros((h, w), bool)
    if not patches:
        return out
    reader = reader or PhotoReader()
    lat_s, lon_w, lat_n, lon_e = bbox
    ym_n, ym_s = _merc_y(lat_n), _merc_y(lat_s)
    m_per_px = (lon_e - lon_w) * 111320 * math.cos(math.radians(0.5 * (lat_s + lat_n))) / w

    def to_px(ring):
        x = (ring[:, 0] - lon_w) / (lon_e - lon_w) * w
        y = (ym_n - _merc_y(ring[:, 1])) / (ym_n - ym_s) * h
        return np.stack([x, y], -1)

    for p in patches_in(patches, bbox):
        outer = p.rings[0]
        dst = to_px(outer)
        if dst[:, 0].max() < 0 or dst[:, 1].max() < 0 or dst[:, 0].min() >= w or dst[:, 1].min() >= h:
            continue
        try:
            tex_w, tex_h = reader.size(p.texture)
            gx = float(np.ptp(outer[:, 0])) * 111320.0 * math.cos(math.radians(float(outer[:, 1].mean())))
            gy = float(np.ptp(outer[:, 1])) * 110574.0
            su = float(np.ptp(outer[:, 2])) * tex_w
            sv = float(np.ptp(outer[:, 3])) * tex_h
            src_m = max(1e-6, math.hypot(gx, gy) / max(1.0, math.hypot(su, sv)))
            step = 2 ** max(0, int(math.floor(math.log2(max(1.0, m_per_px / src_m)))))
            src, flip = reader.get(p.texture, step)
        except Exception:
            continue
        sh, sw = src.shape[:2]
        src_a = np.ascontiguousarray(src[..., 3])
        uv = np.stack([outer[:, 2] * sw, (outer[:, 3] if flip else 1.0 - outer[:, 3]) * sh], -1)
        x0, y0 = max(0, int(math.floor(dst[:, 0].min()))), max(0, int(math.floor(dst[:, 1].min())))
        x1, y1 = min(w, int(math.ceil(dst[:, 0].max())) + 1), min(h, int(math.ceil(dst[:, 1].max())) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        bw, bh = x1 - x0, y1 - y0
        hole_mask = np.zeros((bh, bw), np.uint8)
        for hole in p.rings[1:]:
            cv2.fillPoly(hole_mask, [np.round(to_px(hole) - (x0, y0)).astype(np.int32)], 1)
        alpha_buf = np.zeros((bh, bw), np.uint8)
        tri_mask = np.zeros((bh, bw), np.uint8)
        border = cv2.BORDER_REPLICATE if p.nowrap else cv2.BORDER_WRAP
        for tri in _triangulate(dst):
            d = (dst[list(tri)] - (x0, y0)).astype(np.float32)
            s = uv[list(tri)].astype(np.float32)
            if abs(float((d[1, 0] - d[0, 0]) * (d[2, 1] - d[0, 1]) - (d[1, 1] - d[0, 1]) * (d[2, 0] - d[0, 0]))) < 1e-6:
                continue
            tx0 = max(0, int(math.floor(float(d[:, 0].min()))))
            ty0 = max(0, int(math.floor(float(d[:, 1].min()))))
            tx1 = min(bw, int(math.ceil(float(d[:, 0].max()))) + 1)
            ty1 = min(bh, int(math.ceil(float(d[:, 1].max()))) + 1)
            if tx1 <= tx0 or ty1 <= ty0:
                continue
            d_loc = d - np.array([tx0, ty0], dtype=np.float32)
            m = cv2.getAffineTransform(d_loc, s)
            warped = cv2.warpAffine(src_a, m, (tx1 - tx0, ty1 - ty0),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=border)
            tm = np.zeros((ty1 - ty0, tx1 - tx0), np.uint8)
            cv2.fillConvexPoly(tm, np.round(d_loc).astype(np.int32), 1)
            sub_mask = tri_mask[ty0:ty1, tx0:tx1]
            tm &= ~sub_mask & 1
            sel_tri = tm.astype(bool)
            alpha_buf[ty0:ty1, tx0:tx1][sel_tri] = warped[sel_tri]
            sub_mask |= tm
        thresh = int(math.ceil(p.cutoff * 255.0 - 1e-6))
        sel = tri_mask.astype(bool) & ~hole_mask.astype(bool) & (alpha_buf >= thresh)
        if sel.any():
            out[y0:y1, x0:x1] |= sel
    return out
