"""Per-image measurements used to clean a Roboflow export. Pure functions on decoded images.

Each test answers one question about one copy of a photo:
- is it tilted (Roboflow's +-45 degree rotation leaves black padding)?
- is it too dark, washed out, low in contrast or covered in salt-and-pepper noise?
- what does it look like at 32x32, to compare it with the photo's other copies?
"""

from __future__ import annotations

import cv2
import numpy as np

THUMB = 32


def black_corner_triangles(img: np.ndarray) -> int:
    """Corners filled by rotation padding: a small pure-black triangle at the very corner
    (Roboflow pads rotated images with 0,0,0)."""
    h, w = img.shape[:2]
    k = max(6, min(h, w) // 30)
    m = img.max(axis=2)
    tri = np.tril(np.ones((k, k), bool))[::-1]
    patches = [m[:k, :k], m[:k, -k:][:, ::-1], m[-k:, :k][::-1], m[-k:, -k:][::-1, ::-1]]
    return int(sum((p[tri] <= 3).mean() > 0.9 for p in patches))


def _run_len(v: np.ndarray, black_level: int) -> int:
    above = np.nonzero(v > black_level)[0]
    return int(above[0]) if len(above) else len(v)


def sliver_corners(img: np.ndarray, black_level: int, min_run: int, min_cross: int) -> int:
    """Corners with a black sliver left by a tilt. After a 5x5 median filter (which removes
    noise specks inside the padding), walk from each corner along both edges and measure the
    run of near-black pixels. A tilt leaves a sliver at every corner; a letterbox bar instead
    runs along the whole edge and is not counted."""
    h, w = img.shape[:2]
    mx = cv2.medianBlur(img.max(axis=2), 5)
    count = 0
    for top in (True, False):
        for left in (True, False):
            row = mx[0 if top else h - 1, :]
            col = mx[:, 0 if left else w - 1]
            a = _run_len(row if left else row[::-1], black_level)
            b = _run_len(col if top else col[::-1], black_level)
            if max(a, b) >= min_run and min(a, b) >= min_cross and a < 0.9 * w and b < 0.9 * h:
                count += 1
    return count


def letterbox_bars(img: np.ndarray, black_level: int) -> list[str]:
    """Edges covered by a black letterbox bar."""
    mx = cv2.medianBlur(img.max(axis=2), 5)
    edges = {"top": mx[:3], "bottom": mx[-3:], "left": mx[:, :3], "right": mx[:, -3:]}
    return [k for k, v in edges.items() if (v <= black_level).mean() > 0.95]


def hull_fill(img: np.ndarray, black_level: int) -> float:
    """Convex hull of the non-black content over its bounding box. An untilted image,
    letterboxed or not, is an axis-aligned rectangle and fills its box; a tilted one is a
    rotated rectangle and fills clearly less."""
    mx = cv2.medianBlur(img.max(axis=2), 5)
    mask = cv2.morphologyEx(
        (mx > black_level).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
    )
    pts = cv2.findNonZero(mask)
    if pts is None:
        return 0.0
    _, _, w, h = cv2.boundingRect(pts)
    return float(cv2.contourArea(cv2.convexHull(pts)) / (w * h))


def salt_and_pepper_fraction(gray: np.ndarray) -> float:
    """Share of near-black or near-white pixels far from their 3x3 median. Real photos have
    almost none; Roboflow's noise augmentation adds thousands."""
    med = cv2.medianBlur(gray, 3)
    extreme = (gray <= 20) | (gray >= 235)
    return float((extreme & (cv2.absdiff(gray, med) > 90)).mean())


def dhash(gray: np.ndarray) -> int:
    """64-bit difference hash: near-identical shots differ in only a few bits."""
    s = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def thumbnail(gray: np.ndarray) -> np.ndarray:
    """32x32 grey thumbnail with zero mean and unit spread, so copies that differ only in
    brightness or contrast still correlate. Stored as float16 like the cleaning cache."""
    t = cv2.resize(gray, (THUMB, THUMB), interpolation=cv2.INTER_AREA).astype(np.float32)
    return ((t - t.mean()) / (t.std() + 1e-6)).astype(np.float16)


def measure(img: np.ndarray, cfg: dict) -> tuple[dict, np.ndarray]:
    """All measurements of one decoded BGR image, and its thumbnail."""
    black = cfg["black_level"]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    row = {
        "w": w,
        "h": h,
        "mean": round(float(gray.mean()), 2),
        "std": round(float(gray.std()), 2),
        "black_corners": black_corner_triangles(img),
        "sliver_corners": sliver_corners(
            img, black, cfg["tilt_sliver_min_run_px"], cfg["tilt_sliver_min_cross_px"]
        ),
        "bars": letterbox_bars(img, black),
        "hull_fill": round(hull_fill(img, black), 4),
        "sp_frac": round(salt_and_pepper_fraction(gray), 6),
        "dhash": [dhash(np.rot90(gray, r)) for r in range(4)],
    }
    return row, thumbnail(gray)
