"""Decide, for every photo, which copy to keep or why the photo is removed; then group
near-duplicates and assign splits. Pure logic on measurement rows (see measure.py).

A photo is one (Roboflow split, original file name) group of copies; Roboflow names every
copy `<original name>.rf.<hash>.jpg`."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from training.cleaning.orientation import best_corr, orientation_classes

RF_HASH = re.compile(r"\.rf\.[0-9a-f]+")


def photo_name(file_name: str) -> str:
    return RF_HASH.sub("", file_name)


@dataclass(slots=True)
class Photo:
    split: str
    base: str
    copies: list[int]
    chosen: int = -1
    removed: str | None = None
    orientation: str = ""
    orientation_classes: list[int] = field(default_factory=list)
    untilted_copies: int | None = None
    label_versions: int | None = None
    cluster: int | None = None
    cluster_size: int | None = None
    duplicate_of: int | None = None
    final_split: str | None = None


def tilted(r: dict, cfg: dict) -> bool:
    """Padding left by a tilt: slivers at 2+ corners, 2+ black corner triangles without a
    letterbox bar (letterboxed photos also have black corners and are fine), or non-black
    content that is not an axis-aligned rectangle (catches tilted letterboxed video frames).
    Only used on train copies: dark or black-background originals can fail the hull test,
    and train photos have other copies to fall back on."""
    n = cfg["tilt_min_corners"]
    return (
        r["sliver_corners"] >= n
        or (r["black_corners"] >= n and not r["bars"])
        or r["hull_fill"] < cfg["tilt_hull_fill"]
    )


def quality_problem(r: dict, cfg: dict) -> str | None:
    if r["mean"] < cfg["dark_mean"]:
        return "too_dark"
    if r["mean"] > cfg["washed_mean"]:
        return "washed_out"
    if r["std"] < cfg["low_std"]:
        return "no_contrast"
    if r["sp_frac"] > cfg["noise_sp_frac"]:
        return "salt_and_pepper_noise"
    return None


def copy_score(r: dict) -> float:
    """Lower is better: least added noise, brightness nearest a normal photo. Which of the
    uploaded brightness versions was the photographer's original cannot be told apart."""
    return r["sp_frac"] * 2000 + abs(r["mean"] - 125) / 40 + (r["std"] < 30) * 1.0


def box_key(r: dict) -> tuple:
    return tuple(sorted((b[0], *(round(v, 2) for v in b[1:5])) for b in r["boxes"]))


def group_photos(rows: list[dict]) -> list[Photo]:
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["split"], photo_name(r["file"]))].append(i)
    return [Photo(split, base, idx) for (split, base), idx in sorted(groups.items())]


def choose_copy(p: Photo, rows: list[dict], thumbs: np.ndarray, cfg: dict) -> None:
    """Pick the copy to keep. Valid and test were not augmented by the export, so their
    copy is taken as it is; train copies go through the tilt and orientation tests."""
    best = lambda idx: min(idx, key=lambda i: copy_score(rows[i]))  # noqa: E731
    if p.split != "train":
        p.chosen = best(p.copies)
        p.orientation = "original (valid/test copy)"
        return
    cand = [i for i in p.copies if not tilted(rows[i], cfg)]
    p.untilted_copies = len(cand)
    if not cand:
        p.removed, p.chosen = "no_untilted_copy", best(p.copies)
        return
    classes = orientation_classes(cand, thumbs, cfg["same_orientation_corr"])
    p.orientation_classes = [len(c) for c in classes]
    if len(classes) > 1 and len(classes[0]) == len(classes[1]):
        p.removed, p.chosen = "orientation_uncertain", best(classes[0])
        return
    p.orientation = "majority" if len(classes[0]) >= 2 else "single_untilted_copy"
    keys = Counter(box_key(rows[i]) for i in classes[0])
    p.label_versions = len(keys)
    # copies of one photo in one orientation must carry the same boxes; if they differ, keep
    # a copy with the most common boxes
    common = keys.most_common(1)[0][0]
    members = [i for i in classes[0] if box_key(rows[i]) == common] or classes[0]
    p.chosen = best(members)


def drop_photo(p: Photo, rows: list[dict], cfg: dict) -> None:
    """Remove a photo whose best copy is still bad, or whose source is known to be bad."""
    q = quality_problem(rows[p.chosen], cfg)
    if q:
        p.removed = q
        return
    for reason, pattern in cfg["drop_name_patterns"].items():
        if re.search(pattern, p.base, re.I):
            p.removed = reason
            return


def near_duplicate_pairs(
    chosen: list[int], rows: list[dict], thumbs: np.ndarray, cfg: dict
) -> list[tuple[int, int]]:
    """Pairs (positions in `chosen`) that are the same shot: dHash distance within the limit
    in any of the 4 turns, confirmed by thumbnail correlation under the best turn or mirror."""
    H = np.array([rows[i]["dhash"] for i in chosen], dtype=np.uint64)  # n x 4 turns
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    pairs = []
    for s in range(0, len(chosen), 400):
        x = H[s : s + 400, :, None] ^ H[None, :, 0][None]
        d = lut[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1).min(1)
        for a, b in zip(*np.nonzero(d <= cfg["near_dup_hamming"]), strict=True):
            a = int(a) + s
            b = int(b)
            if a < b and best_corr(thumbs[chosen[a]], thumbs[chosen[b]]) >= cfg["near_dup_corr"]:
                pairs.append((a, b))
    return pairs


def reference_matches(
    hashes: np.ndarray,
    thumbs: np.ndarray,
    ref_hashes: np.ndarray,
    ref_thumbs: np.ndarray,
    cfg: dict,
) -> dict[int, int]:
    """For each image (n x 4 dHash turns) that shows the same shot as a reference image
    (m x 4), the position of its best-matching reference. Same test as near_duplicate_pairs,
    across two sets instead of within one; used to keep test photos out of training."""
    if not len(hashes) or not len(ref_hashes):
        return {}
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    out: dict[int, int] = {}
    for s in range(0, len(hashes), 400):
        x = hashes[s : s + 400, :, None] ^ ref_hashes[None, :, 0][None]
        d = lut[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1).min(1)
        for a in np.unique(np.nonzero(d <= cfg["near_dup_hamming"])[0]):
            a = int(a)
            refs = np.nonzero(d[a] <= cfg["near_dup_hamming"])[0]
            scores = [best_corr(thumbs[a + s], ref_thumbs[r]) for r in refs]
            if max(scores) >= cfg["near_dup_corr"]:
                out[a + s] = int(refs[int(np.argmax(scores))])
    return out


def dedupe_and_split(photos: list[Photo], rows: list[dict], thumbs: np.ndarray, cfg: dict) -> None:
    """Keep one photo per set of near-identical shots, and put every near-duplicate cluster
    and every video in one split (the one most of its photos were in; ties go to train), so
    no shot appears on both sides of a split."""
    keep = [p for p in photos if p.removed is None]
    chosen = [p.chosen for p in keep]
    pairs = near_duplicate_pairs(chosen, rows, thumbs, cfg)
    parent = list(range(len(keep)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        parent[find(a)] = find(b)
    by_video: dict[str, list[int]] = defaultdict(list)
    for n, p in enumerate(keep):
        m = re.match(cfg["video_name_pattern"], p.base)
        if m:
            by_video[m.group(1)].append(n)
    for members in by_video.values():
        for n in members[1:]:
            parent[find(n)] = find(members[0])

    clusters: dict[int, list[int]] = defaultdict(list)
    for n in range(len(keep)):
        clusters[find(n)].append(n)
    dup_of: dict[int, set[int]] = defaultdict(set)
    for a, b in pairs:
        dup_of[a].add(b)
        dup_of[b].add(a)
    for root, members in clusters.items():
        splits = Counter(keep[n].split for n in members)
        top = max(splits.values())
        target = (
            "train"
            if splits["train"] == top
            else max(splits, key=lambda s: (splits[s], s == "valid"))
        )
        kept_here: list[int] = []
        for n in sorted(members, key=lambda n: copy_score(rows[chosen[n]])):
            p = keep[n]
            p.cluster, p.cluster_size = root, len(members)
            twin = next((k for k in kept_here if k in dup_of[n]), None)
            if twin is not None:
                p.removed, p.duplicate_of = "near_duplicate", chosen[twin]
                continue
            kept_here.append(n)
            p.final_split = target


def decide_all(rows: list[dict], thumbs: np.ndarray, cfg: dict) -> list[Photo]:
    photos = group_photos(rows)
    for p in photos:
        choose_copy(p, rows, thumbs, cfg)
        if p.removed is None:
            drop_photo(p, rows, cfg)
    dedupe_and_split(photos, rows, thumbs, cfg)
    return photos
