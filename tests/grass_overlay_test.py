"""Grass around airports: apt.dat reading, the grass rule, forest files, wiring."""

import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import O4_Apt_Pavement as APT
import O4_Grass_Overlay as GRASS
import O4_Overlay_Pipeline as PIPELINE

APT_DAT = """I
1200 Generated

1 10 0 0 TEST Test Field
100 30.00 1 0 0.25 0 0 0 09 10.0000000 20.0000000 0 60 0 0 0 0 27 10.0000000 20.0100000 0 60 0 0 0 0
110 1 0.25 0.00 Apron
111 10.0010000 20.0010000
112 10.0010000 20.0030000 10.0015000 20.0035000
111 10.0030000 20.0030000
113 10.0030000 20.0010000
111 10.0015000 20.0015000
111 10.0015000 20.0020000
113 10.0020000 20.0020000
130 Boundary
111 9.9900000 19.9900000
111 9.9900000 20.0200000
111 10.0100000 20.0200000
113 10.0100000 19.9900000

1 5 0 0 NOPV No pavement
1302 city Nowhere

99
"""


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class AptParseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "apt.dat")
        _write(self.path, APT_DAT)

    def tearDown(self):
        self.tmp.cleanup()

    def test_runway_pavement_and_boundary(self):
        airports = {icao: (pav, bnd) for icao, pav, bnd in APT.parse_apt_dat(self.path)}
        self.assertEqual(set(airports), {"TEST", "NOPV"})
        pavement, boundaries = airports["TEST"]
        self.assertEqual(len(pavement), 2)          # runway + apron
        self.assertEqual(len(boundaries), 1)
        runway = np.array(pavement[0][0])
        # 30 m wide, ~1.1 km long plus a 60 m blast pad at each end.
        width = math.hypot(*(runway[0] - runway[3]) * [111320 * math.cos(math.radians(10)), 110574])
        length = math.hypot(*(runway[1] - runway[0]) * [111320 * math.cos(math.radians(10)), 110574])
        self.assertAlmostEqual(width, 30.0, delta=0.5)
        self.assertAlmostEqual(length, 0.01 * 111320 * math.cos(math.radians(10)) + 120, delta=2)
        apron_outer, apron_holes = pavement[1]
        self.assertEqual(len(apron_holes), 1)
        # The Bezier node is sampled into extra points along its edge.
        self.assertGreater(len(apron_outer), 4)

    def test_runway_shoulders_widen_the_runway(self):
        self.assertEqual(APT.shoulder_width_m(0), 0.0)
        self.assertEqual(APT.shoulder_width_m(753), 7.0)        # XP12: 7 m of surface 53
        self.assertEqual(APT.shoulder_width_m(1529), 15.0)
        self.assertEqual(APT.shoulder_width_m(1), APT.LEGACY_SHOULDER_M)
        path = os.path.join(self.tmp.name, "shoulders.dat")
        _write(path, APT_DAT.replace("100 30.00 1 0 ", "100 30.00 1 853 "))
        runway = np.array(dict((i, p) for i, p, _ in APT.parse_apt_dat(path))["TEST"][0][0])
        width = math.hypot(*(runway[0] - runway[3]) * [111320 * math.cos(math.radians(10)), 110574])
        self.assertAlmostEqual(width, 30.0 + 2 * 8, delta=0.5)

    def test_airport_without_pavement_is_kept_but_empty(self):
        airports = {icao: (pav, bnd) for icao, pav, bnd in APT.parse_apt_dat(self.path)}
        self.assertEqual(airports["NOPV"], ([], []))

    def test_apt_turf_taxiway_is_not_excluded_as_pavement(self):
        turf = APT_DAT.replace("110 1 0.25 0.00 Apron", "110 3 0.25 0.00 GrassPad")
        path = os.path.join(self.tmp.name, "turf.dat")
        _write(path, turf)
        pavement, _ = dict((i, (p, b)) for i, p, b in APT.parse_apt_dat(path))["TEST"]
        # Only the asphalt runway stays; the turf (surface 3) polygon is skipped.
        self.assertEqual(len(pavement), 1)


class AirportPriorityTest(unittest.TestCase):
    """The first enabled pack in scenery_packs.ini defining an airport wins."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.xp = self.tmp.name
        cs = os.path.join(self.xp, "Custom Scenery")
        other = APT_DAT.replace("100 30.00", "100 90.00")
        _write(os.path.join(cs, "Airport_A", "Earth nav data", "apt.dat"), APT_DAT)
        _write(os.path.join(cs, "Airport_B", "Earth nav data", "apt.dat"), other)
        _write(os.path.join(cs, "Airport_Off", "Earth nav data", "apt.dat"), other)
        _write(os.path.join(self.xp, "Global Scenery", "Global Airports", "Earth nav data", "apt.dat"), other)
        self.ini = os.path.join(cs, "scenery_packs.ini")
        _write(self.ini, "I\n1000 Version\nSCENERY\n\n"
                         "SCENERY_PACK_DISABLED Custom Scenery/Airport_Off/\n"
                         "SCENERY_PACK Custom Scenery/Airport_A/\n"
                         "SCENERY_PACK *GLOBAL_AIRPORTS*\n"
                         "SCENERY_PACK Custom Scenery/Airport_B/\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_highest_priority_definition_wins(self):
        found = APT.airports_near(self.xp, 10.0, 20.005, 5000.0, log=lambda *_: None)
        self.assertEqual([a.icao for a in found], ["TEST"])
        self.assertEqual(found[0].pack, "Airport_A")
        self.assertEqual(len(found[0].boundaries), 1)
        self.assertGreater(found[0].reach_m, 500)

    def test_tile_cache_follows_scenery_packs_ini(self):
        cache = os.path.join(self.tmp.name, "cache")
        first = APT.airports_for_tile(self.xp, 10, 20, cache, log=lambda *_: None)
        self.assertEqual(first[0].pack, "Airport_A")
        with open(self.ini, "w", encoding="utf-8") as f:
            f.write("I\n1000 Version\nSCENERY\n\nSCENERY_PACK Custom Scenery/Airport_B/\n")
        st = os.stat(self.ini)
        os.utime(self.ini, (st.st_atime, st.st_mtime + 5))
        second = APT.airports_for_tile(self.xp, 10, 20, cache, log=lambda *_: None)
        self.assertEqual(second[0].pack, "Airport_B")


class BoundarySanityTest(unittest.TestCase):
    """A boundary that misses the runways (KMSP's pack draws one round the
    terminal) gives way to the outline of the pavement and runway strips."""

    def _airport(self, path):
        return {icao: (pav, bnd, rwy) for icao, pav, bnd, rwy in APT.parse_airports(path)}["TEST"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        # The same field with its boundary moved 3 km north, off the runway.
        self.off = os.path.join(self.tmp.name, "off.dat")
        _write(self.off, APT_DAT.replace("111 9.99", "111 10.02").replace("111 10.01", "111 10.04")
               .replace("113 10.01", "113 10.04"))
        self.good = os.path.join(self.tmp.name, "good.dat")
        _write(self.good, APT_DAT)

    def tearDown(self):
        self.tmp.cleanup()

    def test_good_boundary_is_kept(self):
        pav, bnd, rwy = self._airport(self.good)
        self.assertAlmostEqual(APT.boundary_runway_share(bnd, rwy, 10.0), 1.0, places=3)
        self.assertIs(APT.usable_boundaries("TEST", pav, bnd, rwy, 10.0, log=lambda *_: None), bnd)

    def test_boundary_off_the_runways_becomes_the_outline(self):
        pav, bnd, rwy = self._airport(self.off)
        self.assertEqual(APT.boundary_runway_share(bnd, rwy, 10.0), 0.0)
        msgs = []
        out = APT.usable_boundaries("TEST", pav, bnd, rwy, 10.0, log=msgs.append)
        self.assertEqual(len(out), 1)
        self.assertIn("0% of the runways", msgs[0])
        outer = np.array(out[0][0])
        kx = 111320 * math.cos(math.radians(10))
        # North: the apron (to 10.003); south: the 30 m runway's 140 m strip;
        # 60 m of strip past each end.
        self.assertAlmostEqual(outer[:, 1].max(), 10.003, places=6)
        self.assertAlmostEqual((10.0 - outer[:, 1].min()) * 110574, 140.0, delta=1)
        self.assertAlmostEqual((20.0 - outer[:, 0].min()) * kx, 60.0, delta=1)
        self.assertAlmostEqual((outer[:, 0].max() - 20.01) * kx, 60.0, delta=1)

    def test_small_runway_gets_the_narrow_strip(self):
        path = os.path.join(self.tmp.name, "small.dat")
        _write(path, open(self.off, encoding="utf-8").read().replace("100 30.00", "100 18.00"))
        pav, bnd, rwy = self._airport(path)
        outer = np.array(APT.usable_boundaries("TEST", pav, bnd, rwy, 10.0, log=lambda *_: None)[0][0])
        self.assertAlmostEqual((10.0 - outer[:, 1].min()) * 110574, 40.0, delta=1)

    def test_loader_applies_it(self):
        xp = self.tmp.name
        cs = os.path.join(xp, "Custom Scenery")
        _write(os.path.join(cs, "Field", "Earth nav data", "apt.dat"), open(self.off, encoding="utf-8").read())
        _write(os.path.join(cs, "scenery_packs.ini"), "I\n1000 Version\nSCENERY\n\nSCENERY_PACK Custom Scenery/Field/\n")
        found = APT.airports_near(xp, 10.0, 20.005, 5000.0, log=lambda *_: None)
        self.assertEqual(APT.boundary_runway_share(found[0].boundaries, found[0].runways, 10.0), 1.0)


DSF_TEXT = """POLYGON_DEF lib/airport/pavement/asphalt_2L.pol
POLYGON_DEF lib/vegetation/forests/broadleaves/warm.for
POLYGON_DEF local/apron.pol
POLYGON_DEF local/lawn.pol
POLYGON_DEF lib/airport/markings/DrapedDirSigns.pol
BEGIN_POLYGON 0 65535 4
BEGIN_WINDING
POLYGON_POINT 20.0 10.0 0 0
POLYGON_POINT 20.001 10.0 1 0
POLYGON_POINT 20.001 10.001 1 1
END_WINDING
BEGIN_WINDING
POLYGON_POINT 20.0002 10.0002 0 0
POLYGON_POINT 20.0004 10.0002 1 0
POLYGON_POINT 20.0004 10.0004 1 1
END_WINDING
END_POLYGON
BEGIN_POLYGON 1 255 2
BEGIN_WINDING
POLYGON_POINT 21.0 11.0
POLYGON_POINT 21.001 11.0
POLYGON_POINT 21.001 11.001
END_WINDING
END_POLYGON
BEGIN_POLYGON 2 65535 4
BEGIN_WINDING
POLYGON_POINT 22.0 12.0 0 0
POLYGON_POINT 22.001 12.0 1 0
POLYGON_POINT 22.001 12.001 1 1
END_WINDING
END_POLYGON
BEGIN_POLYGON 3 65535 4
BEGIN_WINDING
POLYGON_POINT 23.0 13.0 0 0
POLYGON_POINT 23.001 13.0 1 0
POLYGON_POINT 23.001 13.001 1 1
END_WINDING
END_POLYGON
BEGIN_POLYGON 4 65535 4
BEGIN_WINDING
POLYGON_POINT 24.0 14.0 0 0
POLYGON_POINT 24.001 14.0 1 0
POLYGON_POINT 24.001 14.001 1 1
END_WINDING
END_POLYGON
"""


class PackPavementTest(unittest.TestCase):
    """Draped pavement in an airport pack's own DSF, which apt.dat doesn't list."""

    def test_pavement_polygons_by_path_or_texture(self):
        with tempfile.TemporaryDirectory() as pack:
            _write(os.path.join(pack, "local", "apron.pol"), "A\n850\nDRAPED_POLYGON\nTEXTURE apron_concrete.dds\n")
            _write(os.path.join(pack, "local", "lawn.pol"), "A\n850\nDRAPED_POLYGON\nTEXTURE grass_cut.dds\n")
            text = os.path.join(pack, "dsf.txt")
            _write(text, DSF_TEXT)
            polys = APT.dsf_pavement(text, pack)
        # library pavement (with its hole), the pack's concrete apron, painted signs;
        # not the forest or the pack's lawn
        self.assertEqual([round(o[0][0]) for o, _ in polys], [20, 22, 24])
        self.assertEqual(len(polys[0][1]), 1)
        self.assertEqual(polys[0][0][1], (20.001, 10.0))      # lon, lat; UVs dropped

    def test_transparent_and_unpaved_pols_are_filtered_and_uv_mixed_pols_are_alpha_masked(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as pack:
            # 0: solid opaque asphalt (RGB, no alpha)
            Image.new("RGB", (16, 16), (60, 60, 60)).save(os.path.join(pack, "solid_asphalt.png"))
            _write(os.path.join(pack, "solid_asphalt.pol"),
                   "A\n850\nDRAPED_POLYGON\nTEXTURE solid_asphalt.png\nSURFACE asphalt\n")
            # 1: invisible concrete (alpha = 0 everywhere) -> skip
            Image.new("RGBA", (16, 16), (80, 80, 80, 0)).save(os.path.join(pack, "invis.png"))
            _write(os.path.join(pack, "invis_concrete.pol"),
                   "A\n850\nDRAPED_POLYGON\nTEXTURE invis.png\nSURFACE concrete\n")
            # 2: uniform 50% semi-transparent asphalt tint (alpha = 128) -> skip
            Image.new("RGBA", (16, 16), (40, 40, 40, 128)).save(os.path.join(pack, "tint.png"))
            _write(os.path.join(pack, "asphalt_semitransp.pol"),
                   "A\n850\nDRAPED_POLYGON\nTEXTURE tint.png\nSURFACE asphalt\nLAYER_GROUP runways +3\n")
            # 3: tiled sparse dirt/crack decal (5% opaque) -> skip when tiled
            sparse = np.zeros((32, 32, 4), np.uint8)
            sparse[:4, :12] = (30, 30, 30, 220)   # ~4.7% opaque
            Image.fromarray(sparse).save(os.path.join(pack, "dirt.png"))
            _write(os.path.join(pack, "apron_dirt.pol"),
                   "A\n850\nDRAPED_POLYGON\nTEXTURE dirt.png\nSURFACE asphalt\n")
            # 4: NO_ALPHA overrides low alpha -> solid
            _write(os.path.join(pack, "asphalt_noalpha.pol"),
                   "A\n850\nDRAPED_POLYGON\nTEXTURE invis.png\nNO_ALPHA\nSURFACE asphalt\n")
            # 5: unpaved grass polygon whose path contains "pavement" -> skip
            _write(os.path.join(pack, "pavement", "twy_grass.pol"),
                   "A\n850\nDRAPED_POLYGON\nTEXTURE ../solid_asphalt.png\nSURFACE grass\nLAYER_GROUP unpaved_taxiways +1\n")
            # 6: UV-mapped half-opaque / half-transparent custom apron -> AlphaPavementPatch
            half = np.zeros((32, 32, 4), np.uint8)
            half[:, :16] = (90, 90, 90, 255)
            Image.fromarray(half).save(os.path.join(pack, "half_apron.png"))
            _write(os.path.join(pack, "custom_apron.pol"),
                   "A\n850\nDRAPED_POLYGON\nTEXTURE_NOWRAP half_apron.png\nSURFACE concrete\nGLOBAL_no_blend 0.6\n")
            # 7: faint markings smudge UV decal (low opaque share & max_a < 0.9) -> skip
            smudge = np.zeros((32, 32, 4), np.uint8)
            smudge[:8, :8] = (20, 20, 20, 180)    # 6.25% >= 0.55, max_a ~ 0.71
            Image.fromarray(smudge).save(os.path.join(pack, "smudge.png"))
            _write(os.path.join(pack, "pavement_smudge.pol"),
                   "A\n850\nDRAPED_POLYGON\nTEXTURE_NOWRAP smudge.png\nLAYER_GROUP markings +2\n")

            dsf = """POLYGON_DEF solid_asphalt.pol
POLYGON_DEF invis_concrete.pol
POLYGON_DEF asphalt_semitransp.pol
POLYGON_DEF apron_dirt.pol
POLYGON_DEF asphalt_noalpha.pol
POLYGON_DEF pavement/twy_grass.pol
POLYGON_DEF custom_apron.pol
POLYGON_DEF pavement_smudge.pol
BEGIN_POLYGON 0 0 2
BEGIN_WINDING
POLYGON_POINT 20.0 10.0
POLYGON_POINT 20.1 10.0
POLYGON_POINT 20.1 10.1
END_WINDING
END_POLYGON
BEGIN_POLYGON 1 0 2
BEGIN_WINDING
POLYGON_POINT 21.0 10.0
POLYGON_POINT 21.1 10.0
POLYGON_POINT 21.1 10.1
END_WINDING
END_POLYGON
BEGIN_POLYGON 2 0 2
BEGIN_WINDING
POLYGON_POINT 22.0 10.0
POLYGON_POINT 22.1 10.0
POLYGON_POINT 22.1 10.1
END_WINDING
END_POLYGON
BEGIN_POLYGON 3 0 2
BEGIN_WINDING
POLYGON_POINT 23.0 10.0
POLYGON_POINT 23.1 10.0
POLYGON_POINT 23.1 10.1
END_WINDING
END_POLYGON
BEGIN_POLYGON 4 0 2
BEGIN_WINDING
POLYGON_POINT 24.0 10.0
POLYGON_POINT 24.1 10.0
POLYGON_POINT 24.1 10.1
END_WINDING
END_POLYGON
BEGIN_POLYGON 5 0 2
BEGIN_WINDING
POLYGON_POINT 25.0 10.0
POLYGON_POINT 25.1 10.0
POLYGON_POINT 25.1 10.1
END_WINDING
END_POLYGON
BEGIN_POLYGON 6 65535 4
BEGIN_WINDING
POLYGON_POINT 26.0 10.0 0 0
POLYGON_POINT 26.1 10.0 1 0
POLYGON_POINT 26.1 10.1 1 1
POLYGON_POINT 26.0 10.1 0 1
END_WINDING
END_POLYGON
BEGIN_POLYGON 7 65535 4
BEGIN_WINDING
POLYGON_POINT 27.0 10.0 0 0
POLYGON_POINT 27.1 10.0 1 0
POLYGON_POINT 27.1 10.1 1 1
POLYGON_POINT 27.0 10.1 0 1
END_WINDING
END_POLYGON
"""
            text = os.path.join(pack, "dsf.txt")
            _write(text, dsf)
            solid, alpha = APT.dsf_pavement_layers(text, pack)
            self.assertEqual([round(o[0][0]) for o, _ in solid], [20, 24])
            self.assertEqual(len(alpha), 1)
            self.assertEqual(round(alpha[0].bbox[1]), 26)
            self.assertAlmostEqual(alpha[0].cutoff, 0.6)
            self.assertTrue(alpha[0].nowrap)

    def test_library_pol_resolver_skips_default_grass_pavement(self):
        with tempfile.TemporaryDirectory() as xp:
            def_pack = os.path.join(xp, "Resources", "default scenery", "airport scenery")
            _write(os.path.join(def_pack, "library.txt"),
                   "A\n800\nLIBRARY\nEXPORT lib/airport/pavement/twy_grass_1.pol sim/twy_grass_1.pol\n"
                   "EXPORT lib/airport/pavement/asphalt_1.pol sim/asphalt_1.pol\n")
            _write(os.path.join(def_pack, "sim", "twy_grass_1.pol"),
                   "A\n850\nDRAPED_POLYGON\nSURFACE grass\nLAYER_GROUP unpaved_taxiways +1\n")
            _write(os.path.join(def_pack, "sim", "asphalt_1.pol"),
                   "A\n850\nDRAPED_POLYGON\nNO_ALPHA\nSURFACE asphalt\n")
            dsf = os.path.join(xp, "dsf.txt")
            _write(dsf, "POLYGON_DEF lib/airport/pavement/twy_grass_1.pol\n"
                        "POLYGON_DEF lib/airport/pavement/asphalt_1.pol\n"
                        "BEGIN_POLYGON 0 0 2\nBEGIN_WINDING\n"
                        "POLYGON_POINT 20.0 10.0\nPOLYGON_POINT 20.1 10.0\nPOLYGON_POINT 20.1 10.1\n"
                        "END_WINDING\nEND_POLYGON\n"
                        "BEGIN_POLYGON 1 0 2\nBEGIN_WINDING\n"
                        "POLYGON_POINT 21.0 10.0\nPOLYGON_POINT 21.1 10.0\nPOLYGON_POINT 21.1 10.1\n"
                        "END_WINDING\nEND_POLYGON\n")
            resolver = APT._PolLibraryResolver(xp)
            solid, alpha = APT.dsf_pavement_layers(dsf, xp, pol_resolver=resolver)
            self.assertEqual([round(o[0][0]) for o, _ in solid], [21])
            self.assertEqual(alpha, [])

    def test_library_pol_resolver_scopes_region_rect_overrides_to_matching_tile(self):
        with tempfile.TemporaryDirectory() as xp:
            cs = os.path.join(xp, "Custom Scenery")
            local_pack = os.path.join(cs, "Local_Override")
            _write(os.path.join(cs, "scenery_packs.ini"),
                   "I\n1000 Version\nSCENERY\n\nSCENERY_PACK Custom Scenery/Local_Override/\n")
            _write(os.path.join(local_pack, "library.txt"),
                   "A\n800\nLIBRARY\nREGION_DEFINE kbgr\nREGION_RECT -69 44 -69 44\n"
                   "REGION kbgr\nEXPORT_EXCLUDE lib/airport/pavement/asphalt_1.pol blank.pol\n")
            _write(os.path.join(local_pack, "blank.pol"), "A\n850\nDRAPED_POLYGON\nSURFACE grass\n")
            def_pack = os.path.join(xp, "Resources", "default scenery", "sim objects")
            _write(os.path.join(def_pack, "library.txt"),
                   "A\n800\nLIBRARY\nEXPORT lib/airport/pavement/asphalt_1.pol asphalt_1.pol\n")
            _write(os.path.join(def_pack, "asphalt_1.pol"), "A\n850\nDRAPED_POLYGON\nNO_ALPHA\nSURFACE asphalt\n")
            # Outside (-69, 44): default asphalt_1.pol wins.
            far = APT._PolLibraryResolver(xp, tile_lat=47, tile_lon=8)
            self.assertTrue(far("lib/airport/pavement/asphalt_1.pol").endswith("asphalt_1.pol"))
            # Inside (-69, 44): local override wins.
            near = APT._PolLibraryResolver(xp, tile_lat=44, tile_lon=-69)
            self.assertTrue(near("lib/airport/pavement/asphalt_1.pol").endswith("blank.pol"))

    def test_uv_alpha_pavement_only_excludes_opaque_pixels_from_grass(self):
        from PIL import Image
        import O4_Addon_Orthos as AO
        bbox = GRASS.footprint_bbox(28176 * 8, 54800 * 8, 19)     # ~1.1 km
        lat_s, lon_w, lat_n, lon_e = bbox
        lat, lon = math.floor(lat_s), math.floor(lon_w)
        n = 128
        with tempfile.TemporaryDirectory() as tmp:
            img = np.zeros((n, n, 3), np.uint8)
            img[...] = (70, 120, 40)                              # meadow green everywhere
            Image.fromarray(img).save(os.path.join(tmp, "t.png"))
            np.save(os.path.join(tmp, "t_cls.npy"), np.full((n, n), 2, np.uint8))
            # Half-opaque concrete (west) / half-transparent (east) draped over whole tile.
            tex = np.zeros((64, 64, 4), np.uint8)
            tex[:, :32] = (100, 100, 100, 255)
            tex_path = os.path.join(tmp, "half.png")
            Image.fromarray(tex).save(tex_path)
            ring = np.array([[lon_w, lat_s, 0.0, 0.0], [lon_e, lat_s, 1.0, 0.0],
                             [lon_e, lat_n, 1.0, 1.0], [lon_w, lat_n, 0.0, 1.0]], np.float64)
            patch = APT.AlphaPavementPatch(tex_path, [ring], (lat_s, lon_w, lat_n, lon_e), 0.55, True)
            mask = AO.alpha_mask(bbox, n, n, [patch])
            self.assertTrue(mask[n // 2, n // 4])
            self.assertFalse(mask[n // 2, 3 * n // 4])

            GRASS._worker_init(dict(lat=lat, lon=lon, settings=GRASS.GrassSettings(full_tile=True),
                                    airports=[], pavement=[], pavement_alpha=[patch],
                                    roads_raw=[], spill_dir=tmp))
            r = GRASS._pass1(("t", os.path.join(tmp, "t.png"), bbox, (), os.path.join(tmp, "t_cls.npy")))
            with np.load(r["spill"]) as npz:
                sel = np.unpackbits(npz["sel"])[:n * n].reshape(n, n).astype(bool)
            # West half (opaque concrete) has no grass; east half (transparent) grows grass.
            self.assertFalse(sel[n // 2, n // 4])
            self.assertTrue(sel[n // 2, 3 * n // 4])

    def test_uv_alpha_mask_supports_wrapped_uvs_and_holes(self):
        from PIL import Image
        import O4_Addon_Orthos as AO
        bbox = GRASS.footprint_bbox(28176 * 8, 54800 * 8, 19)
        lat_s, lon_w, lat_n, lon_e = bbox
        n = 128
        with tempfile.TemporaryDirectory() as tmp:
            # West half of texture opaque, tiled 2x horizontally (s in 0..2).
            tex = np.zeros((32, 32, 4), np.uint8)
            tex[:, :16] = (255, 255, 255, 255)
            tex_path = os.path.join(tmp, "wrap.png")
            Image.fromarray(tex).save(tex_path)
            outer = np.array([[lon_w, lat_s, 0.0, 0.0], [lon_e, lat_s, 2.0, 0.0],
                              [lon_e, lat_n, 2.0, 1.0], [lon_w, lat_n, 0.0, 1.0]], np.float64)
            # Cut a hole inside the first opaque stripe (x in 0..0.25).
            hole = np.array([
                [lon_w + 0.05 * (lon_e - lon_w), lat_s + 0.3 * (lat_n - lat_s), 0, 0],
                [lon_w + 0.20 * (lon_e - lon_w), lat_s + 0.3 * (lat_n - lat_s), 0, 0],
                [lon_w + 0.20 * (lon_e - lon_w), lat_s + 0.7 * (lat_n - lat_s), 0, 0],
                [lon_w + 0.05 * (lon_e - lon_w), lat_s + 0.7 * (lat_n - lat_s), 0, 0],
            ], np.float64)
            patch = APT.AlphaPavementPatch(tex_path, [outer, hole], (lat_s, lon_w, lat_n, lon_e), 0.55, False)
            mask = AO.alpha_mask(bbox, n, n, [patch])
            # Stripes at [0..0.25) and [0.5..0.75) are opaque; [0.25..0.5) and [0.75..1.0) transparent; hole is clear.
            self.assertFalse(mask[n // 2, int(n * 0.12)])   # inside the hole
            self.assertTrue(mask[int(n * 0.1), int(n * 0.12)])   # opaque stripe outside hole
            self.assertFalse(mask[n // 2, int(n * 0.37)])   # first transparent band
            self.assertTrue(mask[n // 2, int(n * 0.62)])    # second wrapped opaque stripe
            self.assertFalse(mask[n // 2, int(n * 0.87)])   # second transparent band


def _lab(l, a, b, shape=(40, 40)):
    out = np.zeros(shape + (3,), np.float32)
    out[...] = (l, a, b)
    return out


class GrassRuleTest(unittest.TestCase):
    MPP = 1.0

    def _grass(self, lab, cls, climate="Cfa"):
        g, s = GRASS.fused_grass(_lab(*lab), np.full((40, 40), cls, np.uint8), self.MPP, climate)
        return bool(g[20, 20]), bool(s[20, 20])

    def test_vegetation_class_grows_grass_unless_it_looks_built(self):
        self.assertEqual(self._grass((45, -8, 20), 2), (True, False))      # straw-ish rangeland
        self.assertEqual(self._grass((60, 0, 2), 2), (False, False))       # grey: built
        self.assertEqual(self._grass((85, -5, 15), 5), (False, False))     # very bright: built

    def test_clearly_green_pixels_are_rescued_from_other_classes(self):
        self.assertEqual(self._grass((45, -25, 20), 3), (True, False))     # green, 'developed'
        self.assertEqual(self._grass((45, 5, 25), 3), (False, False))      # straw, 'developed'
        self.assertEqual(self._grass((45, -25, 20), 8), (False, False))    # green roof: building

    def test_climate_regime(self):
        straw, green = (45, 5, 25), (45, -25, 20)
        self.assertEqual(self._grass(straw, 2, "BWh"), (False, False))     # desert: green only
        self.assertEqual(self._grass(green, 2, "BWh"), (True, False))
        self.assertEqual(self._grass(straw, 2, "BSk"), (True, True))       # steppe: sparse
        self.assertEqual(self._grass(green, 2, "BSk"), (True, False))


class ForestFileTest(unittest.TestCase):
    def test_x_plane_12_forest_with_empty_last_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c00.for")
            GRASS.write_for(path, "c00.png", 0, GRASS.Geometry(varied=False))
            lines = open(path).read().splitlines()
        self.assertEqual(lines[:3], ["A", "1200", "FOREST"])
        self.assertIn(f"\tTEXTURE {GRASS.BILLBOARD_TEX}", lines)
        self.assertIn("LOD\t230", lines)
        meshes = [l.split("\t") for l in lines if l.startswith("MESH\t")]
        self.assertEqual(len(meshes), 9)                     # 3 tuft sizes x 3 detail levels
        last = [m for m in meshes if m[1].endswith("2")]
        self.assertTrue(all(m[4] == "3" and m[5] == "3" for m in last))   # one zero-area triangle
        self.assertTrue(all(l.split("\t")[2] == "0 1 0" for l in lines if l.startswith("VERTEX")))
        self.assertEqual(sum(l.startswith("MESH_3D") for l in lines), 9)

    def test_varied_tufts_cost_no_more_than_the_classic_tuft(self):
        with tempfile.TemporaryDirectory() as tmp:
            classic, varied = os.path.join(tmp, "c.for"), os.path.join(tmp, "v.for")
            GRASS.write_for(classic, "c00.png", 5, GRASS.Geometry(varied=False))
            GRASS.write_for(varied, "c00.png", 5)
            c_lines = open(classic).read().splitlines()
            v_lines = open(varied).read().splitlines()

        def meshes(lines):
            out = {}
            for i, l in enumerate(lines):
                if l.startswith("MESH\t"):
                    m = l.split("\t")
                    nv, ni = int(m[4]), int(m[5])
                    body = lines[i + 1:i + 1 + nv + (ni + 9) // 10]
                    idx = [int(x) for b in body if b.startswith("IDX") for x in b.split("\t")[1].split()]
                    self.assertEqual(sum(b.startswith("VERTEX") for b in body), nv)
                    self.assertEqual(len(idx), ni)
                    self.assertTrue(all(0 <= x < nv for x in idx))
                    out[m[1]] = (float(m[2]), float(m[3]), ni // 3)
            return out

        cm, vm = meshes(c_lines), meshes(v_lines)
        # Same detail-level distances (the LOD stays), never more triangles.
        levels = sorted({(near, far) for near, far, _ in cm.values()})
        self.assertEqual(levels, sorted({(near, far) for near, far, _ in vm.values()}))
        for near, far in levels:
            c_tris = max(t for n, f, t in cm.values() if (n, f) == (near, far))
            v_tris = [t for n, f, t in vm.values() if (n, f) == (near, far)]
            self.assertTrue(all(t <= max(c_tris, 2) for t in v_tris), (near, far, c_tris, v_tris))
        self.assertIn("LOD\t230", v_lines)
        self.assertTrue(all(l.split("\t")[2] == "0 1 0" for l in v_lines if l.startswith("VERTEX")))
        self.assertEqual(len(vm), 3 * len(GRASS.TUFT_TYPES))
        # Groups and the trees in each add up to 100 %, every tree has all its levels.
        groups, trees, n_3d = [], [], 0
        for l in v_lines:
            f = l.strip().split("\t")
            if f[0] == "GROUP":
                groups.append(int(f[2]))
                trees.append([])
            elif f[0] == "TREE":
                trees[-1].append(int(f[6]))
                self.assertLess(float(f[7]), float(f[8]))      # a height range: tufts vary in size
            elif f[0] == "MESH_3D":
                self.assertIn(f[1], vm)
                n_3d += 1
        self.assertEqual(sum(groups), 100)
        self.assertTrue(all(sum(t) == 100 for t in trees))
        self.assertEqual(n_3d, 3 * sum(len(t) for t in trees))
        self.assertTrue(any(l.startswith("CHOICE_PARAMS") for l in v_lines))

    def test_two_sided_blades_add_the_reverse_winding_only(self):
        def meshes(geo):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "c.for")
                GRASS.write_for(path, "c00.png", 2, geo)
                lines = open(path).read().splitlines()
            out, cur = {}, None
            for l in lines:
                if l.startswith("MESH\t"):
                    cur = l.split("\t")[1]
                    out[cur] = ([], [])
                elif l.startswith("VERTEX"):
                    out[cur][0].append(l)
                elif l.startswith("IDX"):
                    out[cur][1].extend(int(x) for x in l.split("\t")[1].split())
            return out

        for varied in (True, False):
            one = meshes(GRASS.Geometry(varied=varied))
            two = meshes(GRASS.Geometry(varied=varied, two_sided=True))
            self.assertEqual(one.keys(), two.keys())
            for name, (verts, idx) in one.items():
                verts2, idx2 = two[name]
                self.assertEqual(verts, verts2)
                if len(idx) == 3:                       # the empty mesh
                    self.assertEqual(idx2, idx)
                    continue
                self.assertEqual(len(idx2), 2 * len(idx))
                for k in range(0, len(idx), 3):
                    a, b, c = idx[k:k + 3]
                    self.assertEqual(idx2[2 * k:2 * k + 6], [a, b, c, a, c, b])

    def test_varied_texture_is_one_shade_folded_across_the_blade(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c00.png")
            GRASS.build_texture((55.0, -20.0, 30.0), path, varied=True)
            img = Image.open(path)
            self.assertEqual(img.mode, "RGB")                  # never palette mode
            self.assertEqual(img.size, (GRASS.VTEX_W, GRASS.TEX_H))
            a = np.asarray(img).astype(float)
        half = GRASS.VTEX_W // 2
        self.assertGreater(a[:, half:].mean(), a[:, :half].mean())     # one half lit, one shaded
        self.assertGreater(a[0].mean(), a[-1].mean())                   # tip lighter than root
        # One colour: no column of the texture strays from the rest.
        cols = a.mean(0).mean(1)
        self.assertLess(np.abs(cols - cols.mean()).max(), 12)
        # A fine vein on each side of the fold, visible across the near blade.
        profile = a[20:44].mean(axis=(0, 2))
        for side in (profile[2:half], profile[half:-2]):
            self.assertTrue(np.any((side[1:-1] > side[:-2]) & (side[1:-1] > side[2:])))

    def test_distant_mesh_samples_only_ground_colour(self):
        from PIL import Image
        colour = (55, -20, 30)
        with tempfile.TemporaryDirectory() as tmp:
            forest = Path(tmp) / "c00.for"
            texture = Path(tmp) / "c00.png"
            for varied in (True, False):
                with self.subTest(varied=varied):
                    GRASS.write_for(forest, texture.name, 0, GRASS.Geometry(varied=varied))
                    GRASS.build_texture(colour, texture, varied=varied)
                    near, far = set(), set()
                    for line in forest.read_text().splitlines():
                        fields = line.split("\t")
                        if fields[0] == "MESH":
                            span = tuple(map(float, fields[2:4]))
                        elif fields[0] == "VERTEX":
                            uv = tuple(map(float, fields[3].split()))
                            if span == (0, 110):
                                near.add(uv)
                            elif span == (110, 220):
                                far.add(uv)
                    self.assertGreater(len(near), 1)
                    self.assertEqual(far, {(0.5, 0.5)})
                    # All four texels in the bilinear footprint must be neutral.
                    with Image.open(texture) as img:
                        x, y = img.width // 2, img.height // 2
                        patch = np.asarray(img)[y-1:y+1, x-1:x+1]
                        self.assertTrue(np.all(patch == GRASS.lab2rgb(colour)[0]))

    def test_blade_root_shade_preserves_distant_colour(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c00.png")
            for varied in (True, False):
                for colour in ((55, -20, 30), (72, 3, 36), (32, -9, 12)):
                    with self.subTest(varied=varied, colour=colour):
                        GRASS.build_texture(colour, path, varied=varied)
                        with Image.open(path) as img:
                            self.assertEqual((img.mode, img.size), ("RGB", (16, 64)))
                            # Coarsest mip should still match the ortho palette.
                            avg = img.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
                            np.testing.assert_allclose(avg, GRASS.lab2rgb(colour)[0], atol=2)
                            # Exclude the UV margins. The base emerges from shade
                            # faster than the middle brightens towards the tip.
                            rows = np.asarray(img)[2:-2, 2:-2].mean(axis=(1, 2))
                            self.assertGreater(rows[-13] - rows[-1], 2 * (rows[23] - rows[35]))


class FullTileTest(unittest.TestCase):
    """Grass away from any airport only with full_tile set."""

    def _pass1(self, full_tile, tmp):
        from PIL import Image
        bbox = GRASS.footprint_bbox(28176, 54800, 16)  # a ZL16 footprint near Taiwan
        lat, lon = math.floor(bbox[0]), math.floor(bbox[1])
        img = np.zeros((256, 256, 3), np.uint8)
        img[...] = (70, 120, 40)                                  # meadow green
        Image.fromarray(img).save(os.path.join(tmp, "t.png"))
        np.save(os.path.join(tmp, "t_cls.npy"), np.full((256, 256), 2, np.uint8))
        GRASS._worker_init(dict(lat=lat, lon=lon, settings=GRASS.GrassSettings(full_tile=full_tile),
                                airports=[], pavement=[], roads_raw=[], spill_dir=tmp))
        return GRASS._pass1(("t", os.path.join(tmp, "t.png"), bbox, (), os.path.join(tmp, "t_cls.npy")))

    def test_no_airport_no_grass(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._pass1(False, tmp), {"skip": None})

    def test_full_tile_grows_grass_without_airports(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self._pass1(True, tmp)
            self.assertGreater(r["meta"]["grass_km2"], 0)
            self.assertTrue(os.path.exists(r["spill"]))           # masks wait on disk for pass 2
            centres = r["sample"][:1]
            out = GRASS._pass2((r["meta"], r["spill"], centres, 0))
            self.assertGreater(out["n_poly"], 0)

    def test_simplified_outlines_stay_off_pavement(self):
        """A round apron: its hole in the grass, simplified, must not shrink onto it."""
        from PIL import Image
        bbox = GRASS.footprint_bbox(28176 * 8, 54800 * 8, 19)     # ~1.1 km, ~2.2 m/px at 512 px
        lat, lon = math.floor(bbox[0]), math.floor(bbox[1])
        n = 512
        lat_c, lon_c = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
        kx = 111320 * math.cos(math.radians(lat_c))
        ring = [(lon_c + 90 * math.cos(t) / kx, lat_c + 90 * math.sin(t) / 110574)
                for t in np.linspace(0, 2 * math.pi, 90, endpoint=False)]
        with tempfile.TemporaryDirectory() as tmp:
            img = np.zeros((n, n, 3), np.uint8)
            img[...] = (70, 120, 40)
            Image.fromarray(img).save(os.path.join(tmp, "t.png"))
            np.save(os.path.join(tmp, "t_cls.npy"), np.full((n, n), 2, np.uint8))
            # A coarse tolerance, so the plain simplification does cut across.
            class Coarse(GRASS.GrassSettings):
                simplify_m = 10.0
            settings = Coarse(full_tile=True)
            GRASS._worker_init(dict(lat=lat, lon=lon, settings=settings,
                                    airports=[], pavement=[(ring, [])], roads_raw=[], spill_dir=tmp))
            r = GRASS._pass1(("t", os.path.join(tmp, "t.png"), bbox, (), os.path.join(tmp, "t_cls.npy")))
            out = GRASS._pass2((r["meta"], r["spill"], r["sample"][:1], 0))
        drawn = np.zeros((n, n), np.uint8)
        for poly in out["text"].split("BEGIN_POLYGON")[1:]:
            wind = [np.array([[float(v) for v in l.split()[1:3]] for l in w.splitlines() if l.startswith("POLYGON_POINT")])
                    for w in poly.split("BEGIN_WINDING")[1:]]
            px = [GRASS._to_px(w[:, 0], w[:, 1], bbox, n, n) for w in wind]
            one = np.zeros((n, n), np.uint8)
            cv2.fillPoly(one, px[:1], 1)
            cv2.fillPoly(one, px[1:], 0)
            drawn |= one
        mpp = (bbox[3] - bbox[1]) * kx / n
        pave = GRASS.pavement_mask([(ring, [])], bbox, n, n, mpp, 0)
        self.assertGreater(drawn.sum(), 0.5 * n * n)
        self.assertEqual(int((drawn.astype(bool) & pave).sum()), 0)

    def test_class_map_kept_at_grass_resolution(self):
        bbox = GRASS.footprint_bbox(28176 * 8, 54800 * 8, 19)     # ZL19: ~0.27 m/px
        tile = GRASS.GrassTile.__new__(GRASS.GrassTile)
        with tempfile.TemporaryDirectory() as tmp:
            tile.cache_dir, tile.settings, tile.class_maps = tmp, GRASS.GrassSettings(), {}
            tile.sources = {"x.png": (bbox, ())}
            tile.take_class_map("x.png", np.zeros((4096, 4096), np.int8))
            self.assertEqual(np.load(tile.class_maps["x.png"]).shape, (1024, 1024))


class GrassStepTest(unittest.TestCase):
    """Grass as a step of its own: class maps, DSF, and leaving trees alone."""

    ZL16 = "34336_26384_BI16.dds"
    ZL19 = "274688_211072_BI19.dds"

    def _tile(self, tmp, names):
        tile = GRASS.GrassTile.__new__(GRASS.GrassTile)
        tile.tex_dir = tile.cache_dir = tmp
        tile.settings, tile.class_maps, tile.log = GRASS.GrassSettings(), {}, lambda *_a: None
        tile.sources = {n: (GRASS.footprint_bbox(0, 0, int(n[-6:-4])), ()) for n in names}
        return tile

    def test_cached_class_maps_are_reused_and_the_rest_inferred(self):
        from PIL import Image
        import O4_Landcover_Inference as SEG
        with tempfile.TemporaryDirectory() as tmp:
            # The vegetation overlay's cache: ZL16 at full size, ZL19 read at ZL17 scale.
            np.save(os.path.join(tmp, self.ZL16.replace(".dds", "_veg.npy")), np.full((64, 64), 2, np.int8))
            Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(os.path.join(tmp, self.ZL19), "PNG")
            tile = self._tile(tmp, [self.ZL16, self.ZL19])
            infer = mock.Mock(return_value=np.full((64, 64), 5, np.int8))
            with mock.patch.object(SEG, "load_vegetation_model", return_value=("m", "p", "d")), \
                    mock.patch.object(SEG, "run_inference_downscaled", infer):
                tile.collect_class_maps(reuse_cache=True)
            self.assertEqual(infer.call_count, 1)
            self.assertEqual(infer.call_args.kwargs["factor"], 4)
            self.assertEqual(sorted(tile.class_maps), sorted([self.ZL16, self.ZL19]))
            self.assertTrue((np.load(tile.class_maps[self.ZL16]) == 2).all())
            # With the vegetation cache off, nothing cached is trusted.
            tile = self._tile(tmp, [self.ZL16])
            Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(os.path.join(tmp, self.ZL16), "PNG")
            with mock.patch.object(SEG, "load_vegetation_model", return_value=("m", "p", "d")), \
                    mock.patch.object(SEG, "run_inference_downscaled", infer):
                tile.collect_class_maps(reuse_cache=False)
            self.assertEqual(infer.call_count, 2)
            self.assertEqual(infer.call_args.kwargs["factor"], 1)

    def _run(self, tmp, result):
        import O4_Landcover_Inference as SEG
        import O4_Vegetation_Overlay as VEG
        out_dsf = os.path.join(tmp, GRASS.PACK_NAME, "Earth nav data", "+40+000", "+47+008.dsf")
        sources = {self.ZL16: None} if result is not None else {}
        compiled = []

        def compile_fixture(src, dst):
            compiled.append(Path(src).read_text())
            Path(dst).write_bytes(b"compiled fixture")
            return True

        tile = mock.Mock(sources=sources)
        tile.build.return_value = result
        with mock.patch.object(GRASS, "GrassTile", return_value=tile), \
                mock.patch.object(SEG, "compile_dsf", side_effect=compile_fixture), \
                mock.patch.object(VEG, "validate_compiled_overlay", return_value=None):
            n = GRASS.run(tmp, 47, 8, out_dsf, tmp, tmp, "dsftool", log=lambda *_a: None)
        return n, out_dsf, compiled, tile

    def test_run_writes_the_grass_dsf_in_its_own_pack(self):
        body = ("BEGIN_POLYGON 0 255 2\nBEGIN_WINDING\nPOLYGON_POINT 8.0 47.0\nPOLYGON_POINT 8.1 47.0\n"
                "POLYGON_POINT 8.1 47.1\nEND_WINDING\nEND_POLYGON\n")
        with tempfile.TemporaryDirectory() as tmp:
            n, out_dsf, compiled, tile = self._run(tmp, (["grass/+47+008/c00.for"], body * 3, {"polygons": 3}))
            self.assertEqual(n, 3)
            self.assertEqual(Path(out_dsf).read_bytes(), b"compiled fixture")
            self.assertEqual(len(compiled), 1)
            self.assertNotIn("sim/exclude", compiled[0])
            tile.collect_class_maps.assert_called_once()
            tile.cleanup.assert_called_once()

    def test_no_airports_removes_the_old_grass(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dsf = os.path.join(tmp, GRASS.PACK_NAME, "Earth nav data", "+40+000", "+47+008.dsf")
            os.makedirs(os.path.dirname(out_dsf))
            Path(out_dsf).write_bytes(b"old")
            n, _, compiled, tile = self._run(tmp, None)
            self.assertEqual(n, 0)
            self.assertFalse(os.path.exists(out_dsf))
            self.assertEqual(compiled, [])
            tile.collect_class_maps.assert_not_called()

    def test_a_failure_keeps_the_old_grass(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dsf = os.path.join(tmp, GRASS.PACK_NAME, "Earth nav data", "+40+000", "+47+008.dsf")
            os.makedirs(os.path.dirname(out_dsf))
            Path(out_dsf).write_bytes(b"old")
            tile = mock.Mock(sources={self.ZL16: None})
            tile.build.side_effect = RuntimeError("boom")
            with mock.patch.object(GRASS, "GrassTile", return_value=tile), \
                    self.assertRaisesRegex(RuntimeError, "boom"):
                GRASS.run(tmp, 47, 8, out_dsf, tmp, tmp, "dsftool", log=lambda *_a: None)
            self.assertEqual(Path(out_dsf).read_bytes(), b"old")
            tile.cleanup.assert_called_once()


class PipelineWiringTest(unittest.TestCase):
    def _patches(self, tmp, captured):
        def _capture(code):
            captured.append(code)
            return 0

        return [
            mock.patch.object(PIPELINE, "grass_airport_buffer_m", 750.0),
            mock.patch.object(PIPELINE, "_overlay_cache_dir", return_value=tmp),
            mock.patch.object(PIPELINE, "_check_tile_imagery", return_value=True),
            mock.patch.object(PIPELINE, "_auto_setup", return_value=True),
            mock.patch.object(PIPELINE, "_run_venv", side_effect=_capture),
            mock.patch.object(PIPELINE, "_dsftool_path", return_value=None),
            mock.patch.object(PIPELINE, "_scenery_paths", return_value=""),
            mock.patch.object(PIPELINE, "_resolve_remote_host", return_value=""),
            mock.patch.object(PIPELINE, "_finish_veg_tile_replacement"),
        ]

    def _code(self, step, disable_cache=False):
        from contextlib import ExitStack
        captured = []
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            for patch in self._patches(tmp, captured):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(PIPELINE, "veg_disable_cache", disable_cache))
            result = step(10, 20, tmp)
        return captured[0], result

    def test_grass_settings_reach_the_grass_step(self):
        code, result = self._code(PIPELINE.process_grass_tile)
        self.assertTrue(result)
        self.assertIn("GrassSettings(airport_buffer_m=750.0, full_tile=False, colour_detail_m=8.0, "
                      "addon_orthos=True, varied_tufts=True, two_sided_blades=False, wild_plants=False)", code)
        with mock.patch.object(PIPELINE, "grass_wild_plants", True):
            self.assertIn("wild_plants=True", self._code(PIPELINE.process_grass_tile)[0])
        self.assertIn("GRASS.run(", code)
        self.assertIn("reuse_cache        = True", code)
        self.assertRegex(code, r"out_dsf            = '[^']*yOrtho4XP_Grass_Overlays[^']*\+10\+020\.dsf'")

    def test_grass_infers_itself_when_the_vegetation_cache_is_off(self):
        code, _ = self._code(PIPELINE.process_grass_tile, disable_cache=True)
        self.assertIn("reuse_cache        = False", code)

    def test_the_vegetation_overlay_makes_no_grass(self):
        code, _ = self._code(PIPELINE.process_veg_tile)
        self.assertNotIn("Grass", code)
        self.assertNotIn("grass", code)

    def test_grass_failure_raises(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(PIPELINE, "_overlay_cache_dir", return_value=tmp), \
                mock.patch.object(PIPELINE, "_check_tile_imagery", return_value=True), \
                mock.patch.object(PIPELINE, "_auto_setup", return_value=True), \
                mock.patch.object(PIPELINE, "_run_venv", return_value=1), \
                mock.patch.object(PIPELINE, "_red_flag_set", return_value=False), \
                mock.patch.object(PIPELINE, "_dsftool_path", return_value=None), \
                mock.patch.object(PIPELINE, "_scenery_paths", return_value=""), \
                mock.patch.object(PIPELINE, "_resolve_remote_host", return_value=""), \
                self.assertRaisesRegex(RuntimeError, "Grass overlay subprocess failed"):
            PIPELINE.process_grass_tile(10, 20, tmp)


if __name__ == "__main__":
    unittest.main()
