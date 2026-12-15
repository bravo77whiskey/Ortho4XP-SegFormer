"""Material maps for the orthophoto terrain (X-Plane 12).

X-Plane 12 lights an orthophoto as plain colour: no normal map, maximum
roughness and no base reflectance, so sunlight can only brighten it.  Every
land texture gets a companion map in X-Plane's normal-map layout, referenced
from its .ter file:

  R, G   tangent-space normal, R = +east, G = +north (128 = flat) -
         micro-relief from a luminance high-pass of the orthophoto
  B      base reflectance F0 (the .ter says NORMAL_METALNESS)
  A      gloss (255 = smooth, 0 = rough)

Surface types are estimated from the orthophoto colours with soft weights (no
hard class edges): vegetation (green excess), asphalt (dark grey), concrete
(mid grey), bright roofs and markings (bright, unsaturated) and soil
(everything else).

The map is <texture stem>_mat.dds next to the texture (BC3, so the gloss in
alpha survives), 1024 px at every ZL.  The land .ter gets,
right after its BASE_TEX_NOWRAP line:

    TEXTURE_NORMAL 1 ../textures/<texture stem>_mat.dds
    GLOBAL_specular 1.0
    NORMAL_METALNESS

Step 3 writes the map whenever it converts a texture (from the RGB it has in
hand) and finalize_tile() fills in the maps of the textures it kept.
retrofit_tile() adds maps and .ter lines to a tile built before this existed
(scripts/add_terrain_materials.py).

Imports nothing from Ortho4XP: the colour-correction worker uses it from the
overlay .venv python.
"""
import math
import os
import re
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageFilter

RELIEF_DEFAULT = 0.15
MAT_SUFFIX = "_mat"

# per surface type: (gloss 0..1, F0)
MATERIALS = {
    "vegetation": (0.05, 0.00),
    "soil":       (0.10, 0.02),
    "asphalt":    (0.30, 0.04),
    "concrete":   (0.25, 0.04),
    "bright":     (0.40, 0.04),
}
_GLOSS = np.array([v[0] for v in MATERIALS.values()], np.float32)
_F0 = np.array([v[1] for v in MATERIALS.values()], np.float32)

# Maps carry a stamp in DDS_HEADER.dwReserved1[0..3] (like the colour
# correction stamp on the textures): version and relief, so a rebuild knows
# whether an existing map matches the settings, and the HEIGHT_RELIEF_VERSION
# its relief from real heights was made with (0 = none).  Bump MARK_VERSION
# when the map itself changes.
MARK = b"O4MT"
MARK_VERSION = 2   # 2: relief north-south sign fixed
_MARK_OFFSET = 32

# Relief from real heights (O4_Height_Relief, after the overlays): tree canopy
# and building heights add their true slopes, smoothed over HEIGHT_FINE_M, plus
# a broad copy smoothed over HEIGHT_BROAD_M at HEIGHT_BROAD_GAIN.  The broad part
# gives each tree stand and building a wide band on its side away from the sun
# that deepens as the sun gets lower (a map cannot cast a shadow; this is the
# stand-in).  Chosen in the sim on RCKH, 2026-11-09 ("long").
HEIGHT_RELIEF_VERSION = 1
HEIGHT_FINE_M = 1.5
HEIGHT_BROAD_M = 10.0
HEIGHT_BROAD_GAIN = 1.5

TEXTURE_RE = re.compile(r"^(\d+)_(\d+)_([A-Za-z][A-Za-z0-9_]*?)(\d{2})\.dds$", re.IGNORECASE)
# Land .ter only: water / sea / overlay .ter names end in a suffix, not the ZL.
LAND_TER_RE = re.compile(r"^(\d+)_(\d+)_([A-Za-z][A-Za-z0-9_]*?)(\d{2})\.ter$", re.IGNORECASE)

_CREATE_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0


# ---------------------------------------------------------------------------
# names and .ter lines
# ---------------------------------------------------------------------------
def enabled(tile):
    return bool(getattr(tile, "terrain_materials", True))


def relief_of(tile):
    try:
        return max(0.0, float(getattr(tile, "terrain_materials_relief", RELIEF_DEFAULT)))
    except (TypeError, ValueError):
        return RELIEF_DEFAULT


def map_size(zoomlevel):
    # 1024 at every ZL: 2048 cost +50% of the ortho's VRAM at ZL17+ for an
    # effect barely visible in the sim (1024 = +12.5%).
    return 1024


def map_file_name(texture_file_name):
    return os.path.splitext(texture_file_name)[0] + MAT_SUFFIX + ".dds"


def is_map_name(name):
    return name.lower().endswith(MAT_SUFFIX + ".dds")


def ter_lines(texture_file_name):
    return [
        "TEXTURE_NORMAL 1 ../textures/" + map_file_name(texture_file_name),
        "GLOBAL_specular 1.0",
        "NORMAL_METALNESS",
    ]


def _zoomlevel(texture_file_name):
    m = TEXTURE_RE.match(os.path.basename(texture_file_name))
    return int(m.group(4)) if m else 17


# ---------------------------------------------------------------------------
# the map
# ---------------------------------------------------------------------------
def _weights(rgb):
    """Unnormalised soft weights (veg, soil, asphalt, concrete, bright) and their sum."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    exg = (2 * g - r - b) / np.maximum(r + g + b, 1e-3)    # excess green, ~0 grey, >0.1 vegetation

    def ramp(x, a, b_):
        return np.clip((x - a) / (b_ - a), 0, 1)

    veg = ramp(exg, 0.03, 0.12)
    grey = (1 - ramp(sat, 0.16, 0.32)) * (1 - veg)
    bright = grey * ramp(lum, 0.62, 0.80)
    asphalt = grey * (1 - ramp(lum, 0.30, 0.45))
    concrete = np.clip(grey - bright - asphalt, 0, 1)
    soil = np.clip(1 - veg - grey, 0, 1)
    ws = [veg, soil, asphalt, concrete, bright]
    return ws, np.maximum(veg + soil + asphalt + concrete + bright, 1e-6), lum


def surface_weights(rgb):
    """Soft per-pixel weights for each surface type; rgb float 0..1, HxWx3."""
    ws, total, _lum = _weights(np.asarray(rgb, np.float32))
    return np.stack(ws, -1) / total[..., None]


def texture_m_per_px(texture_file_name, width):
    """Ground metres per pixel of an Ortho4XP texture <til_y>_<til_x>_<prov><zl>.dds
    (16 x 16 web-mercator tiles of its ZL) at ``width`` px, or None."""
    m = TEXTURE_RE.match(os.path.basename(texture_file_name))
    if not m:
        return None
    zl = int(m.group(4))
    y = math.pi - 2 * math.pi * (int(m.group(1)) + 8) / 2 ** zl
    lat = math.atan(math.sinh(y))
    return 40075016.686 * math.cos(lat) / 2 ** zl * 16 / width


def _smoothed_slopes(heights, m_per_px, smooth_m):
    import cv2   # relief from heights runs in the overlay venv (O4_Height_Relief)
    h = cv2.GaussianBlur(np.asarray(heights, np.float32), (0, 0), max(0.5, smooth_m / m_per_px))
    gy, gx = np.gradient(h, m_per_px)                  # gy: per metre down the image (south)
    return gx, -gy


def height_slopes(heights, m_per_px):
    """East and north surface slopes (dz/dx, dz/dy) from a height map in metres."""
    fx, fy = _smoothed_slopes(heights, m_per_px, HEIGHT_FINE_M)
    bx, by = _smoothed_slopes(heights, m_per_px, HEIGHT_BROAD_M)
    return fx + bx * HEIGHT_BROAD_GAIN, fy + by * HEIGHT_BROAD_GAIN


def material_map(rgb, relief=RELIEF_DEFAULT, blur=1.5, heights=None, m_per_px=None):
    """RGBA uint8 material map from an orthophoto (float 0..1, HxWx3).

    With ``heights`` (metres, the map's size) and ``m_per_px``, the slopes of
    that surface are added to the relief (relief from real heights)."""
    rgb = np.asarray(rgb, np.float32)
    ws, total, lum = _weights(rgb)
    gloss = sum(w * v for w, v in zip(ws, _GLOSS)) / total
    f0 = sum(w * v for w, v in zip(ws, _F0)) / total
    del ws, total
    h, wd = rgb.shape[:2]
    if relief > 0:
        img = Image.fromarray((lum * 255).astype(np.uint8))
        base = np.asarray(img.filter(ImageFilter.GaussianBlur(8)), np.float32) / 255
        fine = np.asarray(img.filter(ImageFilter.GaussianBlur(blur)), np.float32) / 255
        height = fine - base                                 # high-pass: local relief only
        gy, gx = np.gradient(height)                         # gy: down the image = south
        # X-Plane reads R as +east and G as +north (dome test in the sim,
        # 2026-11-09), so the north component is +d(height)/d(row).
        nx, ny = -gx * (relief * 20), gy * (relief * 20)
    else:
        nx = ny = np.zeros((h, wd), np.float32)
    if heights is not None and m_per_px:
        # nx, ny above are minus the slopes east and north: add the real ones.
        sx, sy = height_slopes(heights, m_per_px)
        nx, ny = nx - sx, ny - sy
    nz = 1 / np.sqrt(1 + nx * nx + ny * ny)
    out = np.empty((h, wd, 4), np.uint8)
    for i, ch in enumerate(((nx * nz) * 0.5 + 0.5, (ny * nz) * 0.5 + 0.5, f0, gloss)):
        out[..., i] = np.clip(ch * 255 + 0.5, 0, 255)
    return out


def load_rgb(source, size):
    """float32 RGB at size x size from a path (jpg/png/dds), PIL image or uint8 array."""
    if isinstance(source, np.ndarray):
        im = Image.fromarray(np.ascontiguousarray(source[..., :3] if source.ndim == 3 else source))
    elif isinstance(source, Image.Image):
        im = source
    else:
        im = Image.open(source)
    if im.mode != "RGB":
        im = im.convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255


# ---------------------------------------------------------------------------
# DDS
# ---------------------------------------------------------------------------
def save_tga(arr, path):
    """Uncompressed 24/32-bit TGA, top-left origin (nvcompress honours it)."""
    h, w, c = arr.shape
    hdr = bytearray(18)
    hdr[2] = 2
    hdr[12:14] = w.to_bytes(2, "little")
    hdr[14:16] = h.to_bytes(2, "little")
    hdr[16] = 8 * c
    hdr[17] = 0x20 | (8 if c == 4 else 0)
    px = np.empty_like(arr)
    px[..., 0] = arr[..., 2]
    px[..., 1] = arr[..., 1]
    px[..., 2] = arr[..., 0]
    if c == 4:
        px[..., 3] = arr[..., 3]
    with open(path, "wb") as f:
        f.write(hdr)
        px.tofile(f)


def _relief_code(relief):
    return int(round(float(relief) * 10000))


def map_mark(path):
    """(version, relief code) stamped into a material map, or None."""
    try:
        with open(path, "rb") as f:
            head = f.read(_MARK_OFFSET + 12)
    except OSError:
        return None
    if len(head) < _MARK_OFFSET + 12 or head[_MARK_OFFSET:_MARK_OFFSET + 4] != MARK:
        return None
    return struct.unpack_from("<II", head, _MARK_OFFSET + 4)


def map_width(path):
    """Width in px from a DDS header (dwWidth), or None."""
    try:
        with open(path, "rb") as f:
            head = f.read(20)
    except OSError:
        return None
    return struct.unpack_from("<I", head, 16)[0] if len(head) == 20 else None


def map_heights(path):
    """HEIGHT_RELIEF_VERSION a map's relief from real heights was made with, 0 for none."""
    if map_mark(path) is None:
        return 0
    try:
        with open(path, "rb") as f:
            f.seek(_MARK_OFFSET + 12)
            raw = f.read(4)
    except OSError:
        return 0
    return struct.unpack("<I", raw)[0] if len(raw) == 4 else 0


def _stamp(path, relief, heights=0):
    with open(path, "r+b") as f:
        f.seek(_MARK_OFFSET)
        f.write(struct.pack("<4sIII", MARK, MARK_VERSION, _relief_code(relief), int(heights)))


def encode_dds(rgba, out_dds, converter, relief, heights=0):
    """RGBA uint8 -> BC3 DDS with mipmaps, written atomically; True on success.
    ``heights``: the HEIGHT_RELIEF_VERSION stamped into it (0 = no real heights)."""
    tool = os.path.basename(converter).lower()
    tmp_dds = out_dds + ".mat.tmp"
    if tool.startswith("nvcompress"):
        src = out_dds + ".mat.tga"
        save_tga(rgba, src)
        # Data, not colour: average the mipmaps linearly.
        cmd = [converter, "-bc3", "-fast", "-no-mip-gamma-correct", src, tmp_dds]
    else:                                               # macOS DDSTool
        src = out_dds + ".mat.png"
        Image.fromarray(rgba, "RGBA").save(src)
        cmd = [converter, "--png2dxt5", src, tmp_dds]
    ok = False
    try:
        for _ in range(3):
            rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                                 creationflags=_CREATE_NO_WINDOW)
            if rc == 0 and os.path.isfile(tmp_dds):
                _stamp(tmp_dds, relief, heights)
                os.replace(tmp_dds, out_dds)
                ok = True
                break
    finally:
        for f in (src, tmp_dds):
            try:
                os.remove(f)
            except OSError:
                pass
    return ok


def write_map(source, out_dds, zoomlevel, relief, converter):
    """Make the material map of one texture; True on success, never raises."""
    try:
        rgb = load_rgb(source, map_size(zoomlevel))
        return encode_dds(material_map(rgb, relief), out_dds, converter, relief)
    except Exception:
        for f in (out_dds + ".mat.tmp", out_dds + ".mat.tga", out_dds + ".mat.png"):
            try:
                os.remove(f)
            except OSError:
                pass
        return False


def map_is_current(map_path, texture_path, relief):
    """True when the map exists, matches the settings and size and is not older than its texture."""
    if map_mark(map_path) != (MARK_VERSION, _relief_code(relief)):
        return False
    if map_width(map_path) != map_size(_zoomlevel(texture_path)):
        return False                                 # e.g. a 2048 px map from before
    try:
        return os.path.getmtime(map_path) >= os.path.getmtime(texture_path)
    except OSError:
        return False


# ---------------------------------------------------------------------------
# .ter files
# ---------------------------------------------------------------------------
def _split_ter(text):
    nl = "\r\n" if "\r\n" in text else "\n"
    return text.splitlines(), nl


def ter_base_texture(lines):
    for line in lines:
        if line.startswith("BASE_TEX_NOWRAP "):
            return line.split(None, 1)[1].strip()
    return None


def is_land_ter(name, lines):
    return bool(LAND_TER_RE.match(name)) and "WET" not in (l.strip() for l in lines)


def add_ter_lines(text, texture_file_name):
    """.ter text with the material lines after BASE_TEX_NOWRAP (unchanged if already there)."""
    lines, nl = _split_ter(text)
    if any(l.startswith("TEXTURE_NORMAL ") for l in lines):
        return text
    out = []
    for line in lines:
        out.append(line)
        if line.startswith("BASE_TEX_NOWRAP "):
            out.extend(ter_lines(texture_file_name))
    return nl.join(out) + nl


def strip_ter_lines(text, texture_file_name):
    """.ter text without the material lines this module writes."""
    lines, nl = _split_ter(text)
    ours = set(ter_lines(texture_file_name))
    return nl.join(l for l in lines if l.strip() not in ours) + nl


def _write_text(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# whole tile
# ---------------------------------------------------------------------------
def finalize_tile(build_dir, relief, converter, workers=4, add_missing=False, prune=False,
                  make=True, should_stop=None, log=None):
    """Make every land .ter of a tile and its material map agree.

    A .ter with our TEXTURE_NORMAL line gets its map made when the map is
    missing, stale (older than the texture) or made with other settings; if
    that is impossible (no texture) the lines are taken out again.  With
    add_missing, a land .ter without any TEXTURE_NORMAL line gets a map and
    the lines (retrofit of tiles built before).  A .ter whose TEXTURE_NORMAL
    points elsewhere is left alone.  Idempotent.

    If a stale map cannot be remade the old one stays in use ("failed").

    With make=False (an interrupted build) nothing is made: any existing map
    is kept and the lines of a .ter without one are taken out.  Once
    should_stop() is true the remaining .ter files are handled that way.

    With prune, maps this module made that no .ter references any more (a
    texture used for water only, a texture gone) are deleted.

    Returns {"made", "kept", "added", "removed", "skipped", "failed",
    "pruned"} counts.
    """
    stats = dict(made=0, kept=0, added=0, removed=0, skipped=0, failed=0, pruned=0)
    ter_dir = os.path.join(build_dir, "terrain")
    tex_dir = os.path.join(build_dir, "textures")
    if not os.path.isdir(ter_dir):
        return stats
    jobs = []
    referenced = set()
    for name in sorted(os.listdir(ter_dir)):
        if not name.lower().endswith(".ter"):
            continue
        path = os.path.join(ter_dir, name)
        try:
            with open(path, "r", newline="") as f:
                text = f.read()
        except OSError:
            continue
        lines, _ = _split_ter(text)
        normal = [l for l in lines if l.startswith("TEXTURE_NORMAL ")]
        if normal:
            for l in normal:
                referenced.add(os.path.basename(l.split()[-1]).lower())
        if not is_land_ter(name, lines):
            continue
        base = ter_base_texture(lines)
        if not base or not base.startswith("../textures/"):
            continue
        tex_name = base[len("../textures/"):]
        ours = ter_lines(tex_name)[0]
        if normal and normal[0].strip() != ours:
            stats["skipped"] += 1                    # someone else's map
            continue
        if not normal and not add_missing:
            continue
        jobs.append((path, text, tex_name, bool(normal)))

    def one(job):
        path, text, tex_name, has_lines = job
        tex_path = os.path.join(tex_dir, tex_name)
        map_name = map_file_name(tex_name)
        map_path = os.path.join(tex_dir, map_name)
        making = make and not (should_stop and should_stop())
        if map_is_current(map_path, tex_path, relief) or (not making and os.path.isfile(map_path)):
            result = "kept"
        elif making and os.path.isfile(tex_path) and write_map(tex_path, map_path, _zoomlevel(tex_name),
                                                     relief, converter):
            result = "made"
        elif os.path.isfile(map_path):
            return "failed", None                    # an older map is better than none
        else:
            if has_lines:                            # never point X-Plane at a missing file
                _write_text(path, strip_ter_lines(text, tex_name))
                return "removed", ("remove", map_name.lower())
            return "failed", None
        if not has_lines:
            _write_text(path, add_ter_lines(text, tex_name))
            return result + "+added", ("add", map_name.lower())
        return result, None

    if jobs:
        removed_maps = set()
        added_maps = set()
        with ThreadPoolExecutor(max(1, int(workers))) as ex:
            for i, (res, ref_delta) in enumerate(ex.map(one, jobs), 1):
                for part in res.split("+"):
                    stats[part] += 1
                if ref_delta is not None:
                    action, mname = ref_delta
                    if action == "add":
                        added_maps.add(mname)
                    else:
                        removed_maps.add(mname)
                if log and (i % 50 == 0 and i < len(jobs)):
                    log(f"   Terrain material maps: {i}/{len(jobs)} textures checked")
        referenced.update(added_maps)
        if removed_maps:
            # Recompute only if any .ter actually stripped its TEXTURE_NORMAL line,
            # in case another .ter still references the same map.
            stats["pruned"] = prune_tile(build_dir) if prune else 0
            return stats
    if prune:
        stats["pruned"] = _prune_unreferenced(tex_dir, referenced)
    return stats


def _prune_unreferenced(tex_dir, referenced):
    if not os.path.isdir(tex_dir):
        return 0
    n = 0
    for name in os.listdir(tex_dir):
        if not is_map_name(name) or name.lower() in referenced:
            continue
        path = os.path.join(tex_dir, name)
        if map_mark(path) is None:                       # not ours
            continue
        try:
            os.remove(path)
            n += 1
        except OSError:
            pass
    return n


def prune_tile(build_dir):
    """Delete the maps made here that no .ter of the tile references; returns the count."""
    ter_dir = os.path.join(build_dir, "terrain")
    tex_dir = os.path.join(build_dir, "textures")
    if not os.path.isdir(tex_dir):
        return 0
    referenced = set()
    if os.path.isdir(ter_dir):
        for name in os.listdir(ter_dir):
            if not name.lower().endswith(".ter"):
                continue
            try:
                with open(os.path.join(ter_dir, name), "r") as f:
                    for line in f:
                        if line.startswith("TEXTURE_NORMAL "):
                            referenced.add(os.path.basename(line.split()[-1]).lower())
            except OSError:
                continue
    return _prune_unreferenced(tex_dir, referenced)


def retrofit_tile(build_dir, relief=RELIEF_DEFAULT, converter=None, workers=4, log=None):
    """Add material maps and .ter lines to an already built tile, in place."""
    return finalize_tile(build_dir, relief, converter, workers=workers, add_missing=True, log=log)
