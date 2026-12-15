"""Texture tree check merged with SegFormer forest, for ZL16 and up.

Marks pixels of the ortho that look like tree canopy: green, with uneven
leafy texture, and not in the long parallel lines of crop rows. (The
2026-10-20 experiment called this RGB "option F", and its merge with SegFormer
"option G"; see experiments/veg_rgb_lowzoom_20261020/REPORT.md.)

Uses native RGB and the existing land-cover map, with no extra inference or
downloads. RGB plants wherever its checks pass, so forest SegFormer calls
farmland stays planted, and SegFormer forest fills what RGB misses. Thresholds
match the reviewed low-zoom experiment. They are image heuristics, not
calibrated tree probabilities.
"""
import math

import cv2
import numpy as np

# Bump when the algorithm changes so polygon caches cannot replay older masks.
SIGNATURE = "rgb-f-1m2-segformer-forest-merge-v2"
MIN_AREA_M2 = 1


def applies(zl):
    return zl >= 16


def metres_per_pixel(lat_n, lat_s, lon_w, lon_e, height, width):
    """Use the same ground scale as the reviewed RGB experiment."""
    radius = 6378137.0
    y = math.radians(lat_n - lat_s) * radius / height
    x = (math.radians(lon_e - lon_w) * radius
         * math.cos(math.radians((lat_n + lat_s) / 2)) / width)
    return (x + y) / 2


def _mean(a, metres, mpp):
    size = max(3, int(round(metres / mpp)) | 1)
    return cv2.blur(a.astype(np.float32), (size, size), borderType=cv2.BORDER_REFLECT)


def _remove_small(mask, mpp, min_area_m2):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] * mpp * mpp >= min_area_m2
    keep[0] = False
    return keep[labels]


def _coherence_from_tensors(st_3ch, metres, mpp):
    size = max(3, int(round(metres / mpp)) | 1)
    blurred = cv2.blur(st_3ch, (size, size), borderType=cv2.BORDER_REFLECT)
    xx = blurred[..., 0]
    yy = blurred[..., 1]
    xy = blurred[..., 2]
    return np.sqrt((xx - yy) ** 2 + 4 * xy * xy) / (xx + yy + 1e-7)


def tree_mask(rgb, classes, mpp, *, forest_class=5, min_area_m2=MIN_AREA_M2):
    """Return native uint8 0/1 mask; do not expand it with morphology."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected HxWx3 uint8 RGB")
    if classes.shape != rgb.shape[:2]:
        raise ValueError("RGB and SegFormer must use the same native image grid")
    if not math.isfinite(mpp) or mpp <= 0:
        raise ValueError("metres/pixel must be positive and finite")

    f = rgb.astype(np.float32) * np.float32(1.0 / 255.0)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    lum = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    exg = (2 * g - r - b) / np.maximum(r + g + b, np.float32(0.06))
    green = (exg > 0.065) & (g > r * 1.025) & (g > b * 1.08) & (lum > 0.055)
    green_share = _mean(green, 12, mpp)
    smooth = cv2.GaussianBlur(lum, (0, 0), max(0.45, 0.7 / mpp))
    local_mean = _mean(smooth, 18, mpp)
    local_std = np.sqrt(np.maximum(
        0, _mean(smooth * smooth, 18, mpp) - local_mean * local_mean))
    contrast = local_std / np.maximum(local_mean, 0.08)
    coarse = cv2.GaussianBlur(smooth, (0, 0), max(0.7, 3.0 / mpp))
    fine_energy = np.sqrt(np.maximum(0, _mean((smooth - coarse) ** 2, 18, mpp)))
    detail = fine_energy / np.maximum(local_std, 0.004)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    # Pack structure-tensor planes once so all three scales (22, 50, 80 m) share
    # gx*gx, gy*gy, gx*gy and blur all 3 channels in a single OpenCV SIMD pass.
    st_3ch = np.empty(smooth.shape + (3,), dtype=np.float32)
    np.multiply(gx, gx, out=st_3ch[..., 0])
    np.multiply(gy, gy, out=st_3ch[..., 1])
    np.multiply(gx, gy, out=st_3ch[..., 2])
    eligible = green & (green_share > 0.55) & (local_mean < 0.50)
    textured = (eligible & (local_std > 0.012) & (contrast > 0.065)
                & (detail > 0.28) & (_coherence_from_tensors(st_3ch, 22, mpp) < 0.80))
    aligned = (_coherence_from_tensors(st_3ch, 50, mpp) > 0.55) | (
        _coherence_from_tensors(st_3ch, 80, mpp) > 0.55
    )
    # Any component smaller than min_area_m2 in `textured` stays smaller after
    # masking by `~aligned`, so a single _remove_small pass is exact.
    fill = _remove_small(textured & ~aligned, mpp, min_area_m2)
    return (fill | (classes == forest_class)).astype(np.uint8)
