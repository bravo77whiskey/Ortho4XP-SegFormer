"""Addon orthophotos: finding scenery packs' draped photos and painting them for the grass."""

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import O4_Addon_Orthos as AO
import O4_Grass_Overlay as GRASS
import O4_Scenery_Packs as PACKS

PHOTO_POL = """A
850
DRAPED_POLYGON

LOAD_CENTER 10.0 20.0 500 2048
TEXTURE_NOWRAP {tex}
SCALE 400 400
LAYER_GROUP {group}
"""
PAVEMENT_POL = """A
850
DRAPED_POLYGON

TEXTURE asphalt.png
SCALE 25 25
LAYER_GROUP taxiways
"""


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _quad(lon0, lat0, lon1, lat1, s0=0.0, t0=0.0, s1=1.0, t1=1.0):
    """A photo quad: south-west corner at (s0, t0), north-east at (s1, t1)."""
    return np.array([[lon0, lat0, s0, t0], [lon1, lat0, s1, t0],
                     [lon1, lat1, s1, t1], [lon0, lat1, s0, t1]], np.float64)


def _patch(texture, ring, order=(0, 0, 0)):
    bbox = (ring[:, 1].min(), ring[:, 0].min(), ring[:, 1].max(), ring[:, 0].max())
    return AO.PhotoPatch("pack", texture, [ring], bbox, order)


class PolTest(unittest.TestCase):
    def test_photo_pol_needs_load_center_and_its_texture(self):
        with tempfile.TemporaryDirectory() as tmp:
            Image.new("RGB", (8, 8)).save(os.path.join(tmp, "p.dds.png"))
            _write(os.path.join(tmp, "photo.pol"), PHOTO_POL.format(tex="p.dds.png", group="terrain 2"))
            _write(os.path.join(tmp, "missing.pol"), PHOTO_POL.format(tex="gone.dds", group="terrain"))
            _write(os.path.join(tmp, "paved.pol"), PAVEMENT_POL)
            path, rank = AO.read_photo_pol(os.path.join(tmp, "photo.pol"))
            self.assertEqual(os.path.basename(path), "p.dds.png")
            self.assertEqual(rank, 2)
            self.assertIsNone(AO.read_photo_pol(os.path.join(tmp, "missing.pol")))
            self.assertIsNone(AO.read_photo_pol(os.path.join(tmp, "paved.pol")))
            _write(os.path.join(tmp, "apt.pol"), PHOTO_POL.format(tex="p.dds.png", group="airports -1"))
            self.assertEqual(AO.read_photo_pol(os.path.join(tmp, "apt.pol"))[1],
                             AO.LAYER_GROUPS.index("airports") * 100 - 1)


DSF_TEXT = """PROPERTY sim/west 20
POLYGON_DEF Orthos/photo.pol
POLYGON_DEF ground/paved.pol
BEGIN_POLYGON 1 0 2
BEGIN_WINDING
POLYGON_POINT 20.1 10.1
POLYGON_POINT 20.2 10.1
POLYGON_POINT 20.2 10.2
END_WINDING
END_POLYGON
BEGIN_POLYGON 0 65535 4
BEGIN_WINDING
POLYGON_POINT 20.1 10.1 0.0 0.0
POLYGON_POINT 20.2 10.1 1.0 0.0
POLYGON_POINT 20.2 10.2 1.0 1.0
POLYGON_POINT 20.1 10.2 0.0 1.0
END_WINDING
END_POLYGON
"""


class DsfTest(unittest.TestCase):
    def _pack(self, root, name):
        pack = os.path.join(root, name)
        os.makedirs(os.path.join(pack, "Orthos"), exist_ok=True)
        Image.new("RGB", (8, 8)).save(os.path.join(pack, "Orthos", "p.png"))
        _write(os.path.join(pack, "Orthos", "photo.pol"), PHOTO_POL.format(tex="p.png", group="terrain"))
        _write(os.path.join(pack, "ground", "paved.pol"), PAVEMENT_POL)
        _write(os.path.join(pack, "Earth nav data", "+10+020", "+10+020.dsf"), "")
        return pack

    def test_only_uv_photo_polygons_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack = self._pack(tmp, "APT")
            _write(os.path.join(tmp, "dsf.txt"), DSF_TEXT)
            out = AO.dsf_photo_patches(os.path.join(tmp, "dsf.txt"), pack, "APT", 3)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].rings[0].shape, (4, 4))
        self.assertEqual(out[0].bbox, (10.1, 20.1, 10.2, 20.2))
        self.assertEqual(out[0].order, (0, 3, 0))

    def test_enabled_packs_only_and_the_higher_one_drawn_last(self):
        with tempfile.TemporaryDirectory() as xp:
            tmp = os.path.join(xp, "Custom Scenery")
            for name in ("High", "Low", "Off", "zOrtho4XP_+10+020"):
                self._pack(tmp, name)
            _write(os.path.join(tmp, "scenery_packs.ini"),
                   "I\n1000 Version\nSCENERY\n\n"
                   "SCENERY_PACK Custom Scenery/High/\n"
                   "SCENERY_PACK_DISABLED Custom Scenery/Off/\n"
                   "SCENERY_PACK Custom Scenery/Low/\n"
                   "SCENERY_PACK Custom Scenery/zOrtho4XP_+10+020/\n")
            _write(os.path.join(tmp, "dsf.txt"), DSF_TEXT)
            with mock.patch.object(PACKS, "ensure_cached_dsf_text", return_value=os.path.join(tmp, "dsf.txt")), \
                    mock.patch.object(PACKS, "read_dsf_definitions", return_value=None):
                out = AO.find_photo_patches(tmp, 10, 20, "DSFTool", tmp, log=lambda *a: None)
        self.assertEqual([p.pack for p in out], ["Low", "High"])


class PaintTest(unittest.TestCase):
    def setUp(self):
        self.bbox = GRASS.footprint_bbox(28176 * 8, 54800 * 8, 19)      # ~1.1 km
        self.tmp = tempfile.TemporaryDirectory()
        lat_s, lon_w, lat_n, lon_e = self.bbox
        self.west_half = _quad(lon_w, lat_s, 0.5 * (lon_w + lon_e), lat_n)

    def tearDown(self):
        self.tmp.cleanup()

    def _photo(self, name, top, bottom, alpha=255):
        a = np.zeros((64, 64, 4), np.uint8)
        a[:32, :, :3], a[32:, :, :3] = top, bottom
        a[..., 3] = alpha
        path = os.path.join(self.tmp.name, name)
        Image.fromarray(a).save(path)
        return path

    def test_photo_lands_on_its_ground_the_right_way_up(self):
        tex = self._photo("p.png", (255, 0, 0), (0, 255, 0))      # red north, green south
        img = np.full((128, 128, 3), 30, np.uint8)
        out, share = AO.paint(img, self.bbox, [_patch(tex, self.west_half)])
        self.assertAlmostEqual(share, 0.5, delta=0.03)
        self.assertEqual(tuple(out[10, 20]), (255, 0, 0))
        self.assertEqual(tuple(out[118, 20]), (0, 255, 0))
        self.assertEqual(tuple(out[64, 110]), (30, 30, 30))       # east half untouched

    def test_transparent_photo_leaves_the_ortho(self):
        tex = self._photo("clear.png", (255, 0, 0), (255, 0, 0), alpha=0)
        img = np.full((64, 64, 3), 30, np.uint8)
        out, share = AO.paint(img, self.bbox, [_patch(tex, self.west_half)])
        self.assertTrue((out == 30).all())
        self.assertEqual(share, 0.0)

    def test_later_patch_is_drawn_on_top(self):
        red = self._photo("r.png", (255, 0, 0), (255, 0, 0))
        blue = self._photo("b.png", (0, 0, 255), (0, 0, 255))
        img = np.zeros((64, 64, 3), np.uint8)
        out, _ = AO.paint(img, self.bbox, [_patch(red, self.west_half, (0, 1, 0)),
                                           _patch(blue, self.west_half, (0, 2, 0))])
        self.assertEqual(tuple(out[32, 10]), (0, 0, 255))

    def test_big_photo_is_shrunk_before_warping(self):
        tex = os.path.join(self.tmp.name, "big.png")
        Image.new("RGBA", (2048, 2048), (0, 200, 0, 255)).save(tex)
        reader = AO.PhotoReader()
        AO.paint(np.zeros((64, 64, 3), np.uint8), self.bbox, [_patch(tex, self.west_half)], reader)
        (key,) = reader.cache
        self.assertGreaterEqual(key[1], 16)

    def test_non_convex_ring_is_triangulated_inside(self):
        l_shape = np.array([[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]], float)
        tris = AO._triangulate(l_shape)
        self.assertEqual(len(tris), 4)
        area = sum(abs(np.cross(l_shape[b] - l_shape[a], l_shape[c] - l_shape[a])) / 2 for a, b, c in tris)
        self.assertAlmostEqual(area, 7.0)


class GrassUsesPhotosTest(unittest.TestCase):
    """Grey ortho the grass calls built; the pack's green photo on top grows grass."""

    def _pass1(self, photos):
        bbox = GRASS.footprint_bbox(28176 * 8, 54800 * 8, 19)
        lat, lon = math.floor(bbox[0]), math.floor(bbox[1])
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(np.full((256, 256, 3), 128, np.uint8)).save(os.path.join(tmp, "t.png"))
            np.save(os.path.join(tmp, "t_cls.npy"), np.full((256, 256), 2, np.uint8))
            green = os.path.join(tmp, "g.png")
            Image.new("RGBA", (64, 64), (70, 120, 40, 255)).save(green)
            lat_s, lon_w, lat_n, lon_e = bbox
            patches = [_patch(green, _quad(lon_w, lat_s, lon_e, lat_n))] if photos else []
            GRASS._worker_init(dict(lat=lat, lon=lon, settings=GRASS.GrassSettings(full_tile=True),
                                    airports=[], pavement=[], roads_raw=[], spill_dir=tmp, photos=patches))
            return GRASS._pass1(("t", os.path.join(tmp, "t.png"), bbox, (), os.path.join(tmp, "t_cls.npy")))

    def test_grey_ortho_alone_grows_no_grass(self):
        self.assertEqual(self._pass1(False), {"skip": None})

    def test_green_addon_photo_grows_grass(self):
        r = self._pass1(True)
        self.assertGreater(r["meta"]["grass_km2"], 0)
        self.assertGreater(r["meta"]["photo_km2"], 0)


if __name__ == "__main__":
    unittest.main()
