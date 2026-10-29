import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from training.cleaning.decide import reference_matches  # noqa: E402
from training.cleaning.measure import measure  # noqa: E402
from training.prepare_construction_ppe import (  # noqa: E402
    NAMES,
    content_rect,
    crop_boxes,
    decide,
    fingerprint,
    head_direction,
    pair_files,
)

CFG = load_config(ROOT / "configs" / "default.yaml")["dataset_cleaning"]
HELMET, VEST, PERSON = NAMES.index("helmet"), NAMES.index("vest"), NAMES.index("Person")


def scene(seed: int = 0, size: int = 320) -> np.ndarray:
    """A smooth random colour image with structure at several scales, like a photo."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32)
    for k in (4, 8, 16):
        noise = rng.uniform(0, 255, (k, k, 3)).astype(np.float32)
        img += cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC) / 3
    img = (img - img.min()) / (img.max() - img.min())
    return (10 + img * 240).astype(np.uint8)  # wide enough to pass the low_std check


def row(img: np.ndarray, name: str, split: str = "train") -> tuple[dict, np.ndarray]:
    m, t = measure(img, CFG)
    return {"image": name, "split": split, "boxes": []} | m, t.astype(np.float32)


def test_pair_files_finds_orphan_labels_and_renames_val():
    pairs, orphans = pair_files(
        [
            "images/train/image1.jpg",
            "labels/train/image1.txt",
            "labels/train/image1(1).txt",
            "images/val/image2.jpeg",
            "labels/val/image2.txt",
            "images/test/image3.png",
        ]
    )
    assert pairs == [
        ("test", "images/test/image3.png", ""),
        ("train", "images/train/image1.jpg", "labels/train/image1.txt"),
        ("val", "images/val/image2.jpeg", "labels/val/image2.txt"),
    ]
    assert orphans == ["labels/train/image1(1).txt"]


def test_letterbox_crop_keeps_the_photo_and_moves_the_boxes():
    photo = scene(1, 200)
    img = np.zeros((300, 200, 3), np.uint8)
    img[50:250] = photo  # bars of 50 px above and below
    bars = measure(img, CFG)[0]["bars"]
    assert sorted(bars) == ["bottom", "top"]
    rect = content_rect(img, bars, CFG["black_level"])
    assert rect == (0, 50, 200, 250)
    # a box at pixels x 40-80, y 100-160 of the letterboxed image
    box = [PERSON, 60 / 200, 130 / 300, 40 / 200, 60 / 300]
    (moved,), dropped = crop_boxes([box], (200, 300), rect)
    assert dropped == 0
    assert moved[0] == PERSON
    assert moved[1:] == pytest.approx([60 / 200, 80 / 200, 40 / 200, 60 / 200])


def test_crop_drops_boxes_inside_a_bar_and_clips_boxes_across_it():
    rect = (0, 50, 200, 250)
    in_bar = [HELMET, 0.5, 10 / 300, 0.1, 10 / 300]
    across = [PERSON, 0.5, 60 / 300, 0.2, 40 / 300]  # y 40-80, the bar ends at 50
    (kept,), dropped = crop_boxes([in_bar, across], (200, 300), rect)
    assert dropped == 1
    assert kept[2] - kept[4] / 2 == pytest.approx(0.0)
    assert kept[4] == pytest.approx(30 / 200)


def test_dark_photo_edge_without_a_bar_is_not_cut():
    img = scene(2, 200)
    img[:, :30] = 0  # dark but not reported as a bar
    assert content_rect(img, [], CFG["black_level"]) == (0, 0, 200, 200)


def worker(cx: float, cy: float, turned: str = "") -> list[list[float]]:
    """A helmet and a vest 0.1 apart: below the helmet when upright."""
    dx, dy = {"": (0, 0.1), "left": (0.1, 0), "right": (-0.1, 0), "down": (0, -0.1)}[turned]
    return [[HELMET, cx, cy, 0.05, 0.05], [VEST, cx + dx, cy + dy, 0.08, 0.1]]


def test_head_direction():
    gap = CFG["orientation_hint_max_gap"]
    assert head_direction(worker(0.3, 0.3) + worker(0.7, 0.3), (100, 100), gap) == "up"
    assert head_direction(worker(0.3, 0.3, "left"), (100, 100), gap) == "left"
    assert head_direction(worker(0.3, 0.3, "down"), (100, 100), gap) == "down"
    assert head_direction(worker(0.3, 0.3) + worker(0.7, 0.7, "right"), (100, 100), gap) == "mixed"
    assert head_direction([[HELMET, 0.5, 0.5, 0.05, 0.05]], (100, 100), gap) == ""
    # a helmet far from any vest (held, or on a shelf) does not vote
    far = [[HELMET, 0.1, 0.1, 0.05, 0.05], [VEST, 0.9, 0.1, 0.08, 0.1]]
    assert head_direction(far, (100, 100), gap) == ""


def test_reference_matches_finds_the_same_shot_only():
    a, b = scene(3), scene(4)
    ref = [fingerprint(cv2.convertScaleAbs(a, alpha=1.1)), fingerprint(scene(5))]
    rows = [fingerprint(a), fingerprint(b)]
    hits = reference_matches(
        np.array([h for h, _ in rows], dtype=np.uint64),
        np.stack([t for _, t in rows]),
        np.array([h for h, _ in ref], dtype=np.uint64),
        np.stack([t for _, t in ref]),
        CFG,
    )
    assert hits == {0: 0}


def test_decide_order_overrides_test_set_and_near_duplicates():
    a, b, c, d = scene(10), scene(11), scene(12), scene(13)
    tilted_img = cv2.warpAffine(
        c, cv2.getRotationMatrix2D((160, 160), 30, 1.0), (320, 320), borderValue=(0, 0, 0)
    )
    items = [
        row(a, "images/train/a.jpg"),
        row(cv2.convertScaleAbs(a, alpha=1.05), "images/test/a2.jpg", "test"),
        row(b, "images/train/b.jpg"),
        row(tilted_img, "images/train/c.jpg"),
        row(tilted_img, "images/train/c_kept.jpg"),
        row(d, "images/train/d.jpg"),
    ]
    rows, thumbs = [r for r, _ in items], np.stack([t for _, t in items])
    h, t = fingerprint(b)
    tests = {"peru": (["peru/b.jpg"], np.array([h], dtype=np.uint64), t[None])}
    overrides = {
        "images/train/c_kept.jpg": ("keep", "checked: not tilted"),
        "images/train/d.jpg": ("remove", "not a worker"),
    }
    decided = decide(rows, thumbs, CFG, tests, {}, overrides)
    photos = {r["image"]: p for r, p in zip(rows, decided, strict=True)}
    assert photos["images/train/b.jpg"].removed == "in_test_set"
    assert rows[2]["matches"] == "peru:peru/b.jpg"
    assert photos["images/train/c.jpg"].removed == "tilted"
    assert photos["images/train/c_kept.jpg"].removed is None
    assert photos["images/train/d.jpg"].removed == "removed_by_hand"
    pair = [photos["images/train/a.jpg"], photos["images/test/a2.jpg"]]
    assert sorted(p.removed or "kept" for p in pair) == ["kept", "near_duplicate"]
    assert next(p for p in pair if p.removed is None).final_split == "train"
