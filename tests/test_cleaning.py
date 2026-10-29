import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from training.cleaning.decide import (  # noqa: E402
    choose_copy,
    decide_all,
    group_photos,
    photo_name,
    quality_problem,
    tilted,
)
from training.cleaning.measure import measure, salt_and_pepper_fraction  # noqa: E402
from training.cleaning.orientation import orientation_classes  # noqa: E402

CFG = load_config(ROOT / "configs" / "default.yaml")["dataset_cleaning"]


def scene(seed: int = 0, size: int = 320) -> np.ndarray:
    """A smooth random colour image with structure at several scales, like a photo."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32)
    for k in (4, 8, 16):
        noise = rng.uniform(0, 255, (k, k, 3)).astype(np.float32)
        img += cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC) / 3
    img = (img - img.min()) / (img.max() - img.min())
    return (30 + img * 200).astype(np.uint8)


def tilt(img: np.ndarray, degrees: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderValue=(0, 0, 0))


def letterbox(img: np.ndarray, bar: int = 50) -> np.ndarray:
    out = np.zeros_like(img)
    out[bar:-bar] = cv2.resize(img, (img.shape[1], img.shape[0] - 2 * bar))
    return out


def row_for(img: np.ndarray, split="train", file="000001_jpg.rf.aa.jpg", boxes=None):
    m, t = measure(img, CFG)
    return {
        "split": split,
        "file": file,
        "path": f"{split}/images/{file}",
        "boxes": boxes or [[5, 0.5, 0.5, 0.4, 0.4]],
    } | m, t.astype(np.float32)


def test_untilted_image_is_not_tilted():
    r, _ = row_for(scene())
    assert not tilted(r, CFG)


def test_tilted_image_is_tilted():
    for degrees in (5, 20, 40, -30):
        r, _ = row_for(tilt(scene(), degrees))
        assert tilted(r, CFG), degrees


def test_letterboxed_image_is_not_tilted_but_tilted_letterbox_is():
    r, _ = row_for(letterbox(scene()))
    assert not tilted(r, CFG)
    r, _ = row_for(tilt(letterbox(scene()), 15))
    assert tilted(r, CFG)


def test_tilt_with_noise_in_the_padding_is_still_found():
    img = tilt(scene(), 12)
    rng = np.random.default_rng(1)
    specks = rng.random(img.shape[:2]) < 0.02
    img[specks] = 255
    r, _ = row_for(img)
    assert tilted(r, CFG)


def test_salt_and_pepper_noise_is_measured():
    img = scene()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert salt_and_pepper_fraction(gray) < CFG["noise_sp_frac"]
    rng = np.random.default_rng(2)
    noisy = gray.copy()
    r = rng.random(gray.shape)
    noisy[r < 0.01] = 0
    noisy[r > 0.99] = 255
    assert salt_and_pepper_fraction(noisy) > CFG["noise_sp_frac"]


def test_quality_problems():
    base = {"mean": 120, "std": 50, "sp_frac": 0.0}
    assert quality_problem(base, CFG) is None
    assert quality_problem(base | {"mean": 20}, CFG) == "too_dark"
    assert quality_problem(base | {"mean": 240}, CFG) == "washed_out"
    assert quality_problem(base | {"std": 5}, CFG) == "no_contrast"
    assert quality_problem(base | {"sp_frac": 0.02}, CFG) == "salt_and_pepper_noise"


def test_photo_name_strips_roboflow_hash():
    assert photo_name("002789_jpg.rf.6f32436808b0872452a824f3ed7a4def.jpg") == "002789_jpg.jpg"


def test_copies_in_one_orientation_group_together_despite_brightness():
    img = scene()
    copies = [
        img,
        cv2.convertScaleAbs(img, alpha=0.6),
        cv2.convertScaleAbs(img, alpha=1.2, beta=10),
        np.ascontiguousarray(np.rot90(img)),
        np.ascontiguousarray(img[::-1]),
    ]
    thumbs = np.stack([row_for(c)[1] for c in copies])
    classes = orientation_classes(list(range(5)), thumbs, CFG["same_orientation_corr"])
    assert sorted(classes[0]) == [0, 1, 2]
    assert len(classes) == 3


def test_majority_orientation_copy_is_chosen_and_tilted_copies_are_ignored():
    img = scene(3)
    copies = [
        tilt(img, 25),
        np.ascontiguousarray(np.rot90(img, 2)),
        img,
        cv2.convertScaleAbs(img, alpha=0.8),
        tilt(img, -10),
    ]
    rows, thumbs = zip(
        *(row_for(c, file=f"000007_jpg.rf.{k:02x}.jpg") for k, c in enumerate(copies)), strict=True
    )
    rows, thumbs = list(rows), np.stack(thumbs)
    (photo,) = group_photos(rows)
    choose_copy(photo, rows, thumbs, CFG)
    assert photo.removed is None
    assert photo.orientation == "majority"
    assert photo.chosen in (2, 3)
    assert photo.untilted_copies == 3


def test_tied_orientation_is_removed():
    img = scene(4)
    copies = [img, np.ascontiguousarray(np.rot90(img))]
    rows, thumbs = zip(
        *(row_for(c, file=f"000008_jpg.rf.{k:02x}.jpg") for k, c in enumerate(copies)), strict=True
    )
    (photo,) = group_photos(list(rows))
    choose_copy(photo, list(rows), np.stack(thumbs), CFG)
    assert photo.removed == "orientation_uncertain"


def test_near_duplicates_are_removed_and_kept_in_one_split():
    a, b = scene(5), scene(6)
    items = [
        row_for(a, "train", "000010_jpg.rf.01.jpg"),
        row_for(cv2.convertScaleAbs(a, alpha=1.05), "test", "000011_jpg.rf.02.jpg"),
        row_for(b, "test", "000012_jpg.rf.03.jpg"),
    ]
    rows, thumbs = [r for r, _ in items], np.stack([t for _, t in items])
    photos = {p.base: p for p in decide_all(rows, thumbs, CFG)}
    pair = [photos["000010_jpg.jpg"], photos["000011_jpg.jpg"]]
    assert sorted(p.removed or "kept" for p in pair) == ["kept", "near_duplicate"]
    assert next(p for p in pair if p.removed is None).final_split == "train"
    assert photos["000012_jpg.jpg"].removed is None
    assert photos["000012_jpg.jpg"].final_split == "test"


def test_cctv_frames_are_removed_by_name():
    rows, thumbs = zip(*[row_for(scene(7), "valid", "frame_0012_jpg.rf.ab.jpg")], strict=True)
    (photo,) = decide_all(list(rows), np.stack(thumbs), CFG)
    assert photo.removed == "incomplete_labels_cctv"
