"""Wild plants fill small patches of rough grass, leaving maintained grass clear."""
import numpy as np
import cv2
import pytest
from PIL import Image

import O4_Grass_Overlay as grass
import O4_Wild_Plants as wild
import O4_Vegetation_Overlay as veg


def test_ground_crowns_respect_spacing_height_and_exclusions():
    cls = np.full((100, 100), 2, np.uint8)
    trees, excluded, field = (np.zeros_like(cls, bool) for _ in range(3))
    heights = np.zeros((50, 50), np.float32)
    caps = np.full_like(cls, 255)
    peaks = [np.array([[.50, .50, 1.1, .21], [.50, .53, 1.6, .31], [.20, .20, 2.3, .32]])]

    def sites():
        return wild.crown_sites(peaks, cls, trees, excluded, field, heights, caps, 1)

    assert sites() == [(.20, .20, wild.DENSE), (.50, .53, wild.MIXED)]
    heights[10, 10] = .8
    assert sites()[0][2] == wild.TALL
    heights[10, 10] = 3
    assert len(sites()) == 1
    for mask in (trees, excluded, field):
        mask[49, 51] = True
        assert not sites()
        mask[:] = False
    caps[50, 51] = 1
    assert not sites()
    caps[:] = 255
    for cover in (1, 3, 4, 5, 6, 7, 8, 255):
        cls[50, 51] = cover
        assert not sites()


def test_ground_crown_point_forests_respect_tile_ownership():
    sites = [(.5, .25, wild.LOW), (.5, .75, wild.TALL), (.25, .125, wild.LOW)]
    assert veg._crown_plant_polys(sites, 48, 47, 8, 10, 47, 8) == [
        (wild.FORESTS[wild.LOW], 767, [(8.5, 47.5), (8.25, 47.75)])]


def field(mpp=1):
    n = int(180 / mpp)
    lab = np.full((n, n, 3), (52, -18, 28), np.float32)
    cls = np.full((n, n), 2, np.uint8)
    cls[:, :n // 5] = 5
    lab[:, :n // 5, 0] = 30
    return lab, cls, np.ones_like(cls, bool)


def rough(lab, mpp):
    rng = np.random.default_rng(42)
    for x, y in rng.uniform([40, 40], [140, 140], (190, 2)):
        cv2.circle(lab, (int(x / mpp), int(y / mpp)), max(1, round(2 / mpp)), (36, -22, 23), -1)


@pytest.mark.parametrize("mpp", [0.6, 1.1, 2.2])
def test_rough_patches_only(mpp):
    lab, cls, ok = field(mpp)
    assert not len(wild.sites(lab, cls, ok, mpp, 7))  # lawn meets a dark tree line
    rough(lab, mpp)
    ok[:, int(100 / mpp):] = False
    sites = wild.sites(lab, cls, ok, mpp, 7)
    np.testing.assert_array_equal(sites, wild.sites(lab, cls, ok, mpp, 7))
    assert len(sites) > 5
    y, x, kind = sites.T
    assert len(sites) == len(set(zip(y, x)))
    assert np.all(ok[y, x] & (cls[y, x] == 2))
    assert np.all((x * mpp < 100) & (y * mpp > 30) & (y * mpp < 150))
    assert wild.GRASS in kind and wild.LOW in kind
    assert np.all(x[kind >= wild.MIXED] * mpp < 52)
    for cover in (0, 1, 3, 4, 5, 6, 7, 8, 255):
        cls[:] = cover
        assert not len(wild.sites(lab, cls, ok, mpp, 7))


def test_mowing_stripes_are_not_wild_plants():
    lab, cls, ok = field()
    lab[:, ::4, 0] -= 16
    assert not len(wild.sites(lab, cls, ok, 1, 7))


def test_wild_plant_mixes_follow_cover_and_colour():
    lab, cls, ok = field()
    rough(lab, 1)
    cls[:, ::32] = 5
    cls[:, 1::32] = 5
    cls[:, 2::32] = 5
    lab[90:, :, 1] = -7
    sites = np.concatenate([wild.sites(lab, cls, ok, 1, seed) for seed in range(6)])
    y, x, kind = sites.T
    assert set(kind) == set(range(len(wild.FORESTS)))
    assert np.all(y[kind == wild.DRY] >= 90)
    assert np.all(cls[y, x] == 2)
    assert not len(wild.sites(lab, cls, ok, 4, 7))  # too coarse for small patches


def test_pavement_islands_strips_and_roads_are_clear():
    sel = np.ones((120, 120), bool)
    hard, strips, pavement = (np.zeros_like(sel) for _ in range(3))
    strips[:20] = True
    hard[:, :5] = True
    pavement[:, 60:65] = True
    allowed = wild.clear_ground(sel, hard, strips, pavement, 1)
    assert not allowed[:24].any()
    assert not allowed[:, :9].any()
    assert not allowed[:, 32:93].any()
    assert allowed[50, 20] and allowed[50, 110]


def test_plants_are_open_point_windings_and_do_not_change_grass(tmp_path, monkeypatch):
    lab, cls, ok = field()
    rough(lab, 1)
    img = tmp_path / "field.png"
    Image.fromarray(grass.lab2rgb(lab).reshape(lab.shape)).save(img)
    np.save(tmp_path / "cls.npy", cls)
    m = 1 / 111320
    bbox = (10.1, 20.1, 10.1 + len(cls)*m, 20.1 + len(cls)*m)
    monkeypatch.setattr(grass, "_climate", lambda *args: "Cfb")
    monkeypatch.setattr(grass, "_W", {})

    def run(enabled):
        grass._worker_init(dict(lat=10, lon=20, airports=[], pavement=[], roads_raw=[],
                                spill_dir=str(tmp_path), settings=grass.GrassSettings(
                                    full_tile=True, wild_plants=enabled)))
        result = grass._pass1(("sample", img, bbox, ((0.5, 0, 1, 1),), tmp_path / "cls.npy"))
        return grass._pass2((result["meta"], result["spill"], result["sample"][:1], 12))

    base, mixed = run(False), run(True)
    assert base["wild_plants"] == 0 and mixed["wild_plants"] > 0
    assert mixed["text"].startswith(base["text"])
    points = []
    for part in mixed["text"][len(base["text"]):].split("BEGIN_POLYGON ")[1:]:
        definition, mode, dims = map(int, part.splitlines()[0].split())
        assert (mode, dims) == (767, 2)
        assert 13 <= definition < 13 + len(wild.FORESTS)
        points.extend(tuple(map(float, line.split()[1:])) for line in part.splitlines()
                      if line.startswith("POLYGON_POINT"))
    assert len(points) == len(set(points)) == mixed["wild_plants"]
    assert all(20.1 < x < 20.1 + 90*m for x, _ in points)
