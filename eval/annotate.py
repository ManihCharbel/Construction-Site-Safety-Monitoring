"""Ground-truth labelling workflow (eval/docs/LABELLING_GUIDE.md).

Steps, per clip:

1. `sample`: pick truth samples on frames the node processes (every Nth processed frame inside
   scored shots) and save them as JPEG.
2. `draft`: draft person boxes from RT-DETR-l (COCO) and machine boxes from SiteSense YOLO26-L.
   Neither model is part of any system under test.
3. `link`: link draft boxes into annotation tracks within each shot by overlap (annotation
   only; the systems never see the tracks).
4. `sheets`: review images: full frames with numbered draft boxes and a coordinate grid, and
   one strip of crops per track across time.
5. `build`: merge the drafts with the labeller's decisions (`labels/<clip>.yaml`) into the
   truth JSON read by eval/truth.py.

    python -m eval.annotate sample --clip mixkit_31449 --video footage/... --shots ...
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from eval.truth import link_fragments

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "eval" / "configs" / "protocol.yaml"
DATA = (
    ROOT.parents[1] / "data" / "system_eval"
    if ROOT.parent.name == ".worktrees"
    else ROOT / "data" / "system_eval"
)
SITESENSE_TO_OURS = {
    "excavator": "excavator",
    "dump_truck": "dump_truck",
    "bulldozer": "dozer",
    "wheel_loader": "wheel_loader",
    "mobile_crane": "mobile_crane",
    "tower_crane": "tower_crane",
    "roller_compactor": "compactor",
    "cement_mixer": "cement_truck",
}


def processed_frames(total: int, fps: float, target_fps: float) -> list[int]:
    """Frame indices the node processes, exactly as edge_camera/run.py picks them."""
    out, next_time = [], 0.0
    rate = min(fps, target_fps)
    for index in range(total):
        seconds = index / fps
        if seconds + 1e-9 < next_time:
            continue
        next_time += 1 / rate
        out.append(index)
    return out


def scored_shots(shots: list[dict], min_seconds: float, kinds: tuple[str, ...]) -> list[dict]:
    return [
        s
        for s in shots
        if s.get("view", "fixed" if s.get("fixed_view") else "moving") in kinds
        and s["end"] - s["start"] >= min_seconds
    ]


def sample(
    clip: str,
    video: Path,
    shots: list[dict],
    every: int,
    out: Path,
    min_seconds: float,
    kinds: tuple[str, ...] = ("fixed", "slow_pan"),
    target_fps: float = 5.0,
) -> list[dict]:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    frames = processed_frames(total, fps, target_fps)
    keep = scored_shots(shots, min_seconds, kinds)
    picked = []
    for shot in keep:
        inside = [f for f in frames if shot["start"] <= f / fps <= shot["end"]]
        picked += [(f, shot["id"]) for f in inside[::every]]
    folder = out / clip
    folder.mkdir(parents=True, exist_ok=True)
    samples = []
    wanted = dict(picked)
    index = 0
    for f in sorted(wanted):
        if f < index:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if not ok:
            continue
        path = folder / f"{f:07d}.jpg"
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        samples.append({"t": round(f / fps, 4), "frame": f, "shot": wanted[f], "image": path.name})
    cap.release()
    meta = {
        "clip": clip,
        "video": str(video),
        "fps": fps,
        "frames": total,
        "size": size,
        "samples": samples,
    }
    (folder / "samples.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return samples


def draft(clip: str, frames_dir: Path, weights_root: Path) -> dict:
    """Draft boxes on the sample frames, from models outside every system under test."""
    from ultralytics import RTDETR, YOLO

    folder = frames_dir / clip
    meta = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
    people_model = RTDETR(str(weights_root / "weights/baselines/rtdetr-l.pt"))
    machine_model = YOLO(
        str(weights_root / "weights/baselines/sitesense_zaafan/yolo26l_construction_v1.pt")
    )
    drafts = {}
    for s in meta["samples"]:
        img = str(folder / s["image"])
        r = people_model.predict(img, imgsz=1280, conf=0.3, classes=[0], verbose=False)[0]
        people = [
            [round(v, 1) for v in b] + [round(c, 3)]
            for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), strict=True)
        ]
        m = machine_model.predict(img, imgsz=960, conf=0.3, verbose=False)[0]
        machines = [
            [round(v, 1) for v in b] + [round(c, 3), SITESENSE_TO_OURS[m.names[int(k)]]]
            for b, c, k in zip(
                m.boxes.xyxy.tolist(), m.boxes.conf.tolist(), m.boxes.cls.tolist(), strict=True
            )
        ]
        drafts[str(s["frame"])] = {"people": people, "machines": machines}
    (folder / "drafts.json").write_text(json.dumps(drafts), encoding="utf-8")
    return drafts


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _near(a: list[float], b: list[float]) -> float:
    """Link score: IoU, or for small boxes a centre distance under one box height."""
    iou = _iou(a, b)
    h = max(a[3] - a[1], b[3] - b[1], 1.0)
    d = math.dist(((a[0] + a[2]) / 2, (a[1] + a[3]) / 2), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    return max(iou, 0.3 * max(0.0, 1 - d / (0.6 * h)))


def _dedupe(boxes: list) -> list:
    """Drop draft boxes that repeat a more confident one (IoU above 0.5, or 80% contained)."""
    kept: list = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
        dup = False
        for k in kept:
            ix = max(0.0, min(b[2], k[2]) - max(b[0], k[0]))
            iy = max(0.0, min(b[3], k[3]) - max(b[1], k[1]))
            if _iou(b[:4], k[:4]) > 0.5 or ix * iy / area > 0.8:
                dup = True
                break
        if not dup:
            kept.append(b)
    return kept


def link(clip: str, frames_dir: Path, max_gap: int = 3) -> dict:
    """Greedy track linking of draft boxes within each shot (annotation only). A track may skip
    up to `max_gap` samples. Writes tracks.json: track id -> list of [frame, box]."""
    folder = frames_dir / clip
    meta = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
    drafts = json.loads((folder / "drafts.json").read_text(encoding="utf-8"))
    out: dict[str, dict] = {"people": {}, "machines": {}}
    for kind, prefix in (("people", "P"), ("machines", "M")):
        counter = 0
        by_shot = defaultdict(list)
        for s in meta["samples"]:
            by_shot[s["shot"]].append(s)
        for shot, samples in by_shot.items():
            live: list[dict] = []  # {id, last_box, last_k}
            for k, s in enumerate(samples):
                boxes = _dedupe(drafts[str(s["frame"])][kind])
                pairs = sorted(
                    (
                        (_near(t["box"], b[:4]), ti, bi)
                        for ti, t in enumerate(live)
                        for bi, b in enumerate(boxes)
                        if k - t["k"] <= max_gap + 1
                    ),
                    reverse=True,
                )
                used_t, used_b = set(), set()
                for score, ti, bi in pairs:
                    if score < 0.2 or ti in used_t or bi in used_b:
                        continue
                    used_t.add(ti)
                    used_b.add(bi)
                    t = live[ti]
                    t["box"], t["k"] = boxes[bi][:4], k
                    out[kind][t["id"]]["points"].append([s["frame"], boxes[bi]])
                for bi, b in enumerate(boxes):
                    if bi in used_b:
                        continue
                    counter += 1
                    tid = f"{prefix}{counter}"
                    live.append({"id": tid, "box": b[:4], "k": k})
                    out[kind][tid] = {"shot": shot, "points": [[s["frame"], b]]}
    (folder / "tracks.json").write_text(json.dumps(out), encoding="utf-8")
    return out


def _grid(img: np.ndarray, step: int = 100) -> None:
    h, w = img.shape[:2]
    for x in range(0, w, step):
        cv2.line(img, (x, 0), (x, h), (200, 200, 200), 1)
        cv2.putText(img, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w, y), (200, 200, 200), 1)
        cv2.putText(img, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)


def _overview(img: np.ndarray, labels: list, caption: str) -> np.ndarray:
    img = img.copy()
    _grid(img)
    for label, b, kind in labels:
        colour = (0, 255, 0) if kind == "people" else (255, 128, 0)
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), colour, 3)
        cv2.putText(
            img,
            label,
            (int(b[0]), max(14, int(b[1]) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            colour,
            2,
        )
    cv2.rectangle(img, (0, img.shape[0] - 40), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
    cv2.putText(
        img, caption, (10, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2
    )
    return img


def sheets(clip: str, frames_dir: Path, every_s: float = 5.0, tile_width: int = 960) -> list[Path]:
    """Review images. Overview mosaics: four sampled frames (every `every_s` s) per image, each
    with numbered track boxes and a grid in full-resolution coordinates. Track sheets: one row
    per track, up to 8 crops across its time span (time and box height under each), 12 tracks
    per image."""
    folder = frames_dir / clip
    meta = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
    tracks = json.loads((folder / "tracks.json").read_text(encoding="utf-8"))
    review = folder / "review"
    review.mkdir(exist_ok=True)
    for old in review.glob("*.jpg"):
        old.unlink()
    at_frame: dict[int, list] = defaultdict(list)
    for kind in ("people", "machines"):
        for tid, tr in tracks[kind].items():
            for frame, b in tr["points"]:
                label = tid if kind == "people" else f"{tid}:{b[5]}"
                at_frame[frame].append((label, b[:4], kind))
    picked, last_t = [], -1e9
    for s in meta["samples"]:
        if s["t"] - last_t >= every_s - 1e-6:
            picked.append(s)
            last_t = s["t"]
    written = []
    for k in range(0, len(picked), 4):
        tiles = []
        for s in picked[k : k + 4]:
            img = cv2.imread(str(folder / s["image"]))
            cap = f"t={s['t']:.1f}s f={s['frame']} {s['shot']}"
            img = _overview(img, at_frame[s["frame"]], cap)
            scale = tile_width / img.shape[1]
            tiles.append(
                cv2.resize(
                    img, (tile_width, round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA
                )
            )
        while len(tiles) < 4:
            tiles.append(np.zeros_like(tiles[0]))
        mosaic = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        path = review / f"overview_{k // 4:03d}.jpg"
        cv2.imwrite(str(path), mosaic, [cv2.IMWRITE_JPEG_QUALITY, 82])
        written.append(path)
    images = {s["frame"]: folder / s["image"] for s in meta["samples"]}
    times = {s["frame"]: s["t"] for s in meta["samples"]}
    cache: dict[int, np.ndarray] = {}

    def frame_img(f: int) -> np.ndarray:
        if f not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[f] = cv2.imread(str(images[f]))
        return cache[f]

    rows = []
    for kind in ("people", "machines"):
        for tid, tr in tracks[kind].items():
            pts = tr["points"]
            n = min(8, len(pts))
            pick = [pts[round(i * (len(pts) - 1) / max(1, n - 1))] for i in range(n)]
            tiles = []
            for frame, b in pick:
                img = frame_img(frame)
                x1, y1, x2, y2 = b[:4]
                pw, ph = (x2 - x1) * 0.15, (y2 - y1) * 0.15
                crop = img[max(0, int(y1 - ph)) : int(y2 + ph), max(0, int(x1 - pw)) : int(x2 + pw)]
                if crop.size == 0:
                    continue
                th = 150
                tw = min(220, max(40, round(crop.shape[1] * th / crop.shape[0])))
                tile = cv2.resize(crop, (tw, th))
                tile = cv2.copyMakeBorder(tile, 0, 16, 0, 3, cv2.BORDER_CONSTANT)
                cv2.putText(
                    tile,
                    f"{times[frame]:.0f}s h{int(y2 - y1)}",
                    (1, th + 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    1,
                )
                tiles.append(tile)
            if not tiles:
                continue
            label = np.zeros((tiles[0].shape[0], 120, 3), np.uint8)
            span = f"{times[pts[0][0]]:.0f}-{times[pts[-1][0]]:.0f}s"
            cv2.putText(label, tid, (4, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.putText(
                label, f"{len(pts)} smp", (4, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )
            cv2.putText(label, span, (4, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            if kind == "machines":
                cv2.putText(
                    label,
                    str(pts[0][1][5])[:14],
                    (4, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 128, 0),
                    1,
                )
            rows.append(np.hstack([label, *tiles]))
    for k in range(0, len(rows), 12):
        chunk = rows[k : k + 12]
        width = max(r.shape[1] for r in chunk)
        chunk = [
            cv2.copyMakeBorder(
                r, 0, 4, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40)
            )
            for r in chunk
        ]
        path = review / f"tracks_{k // 12:03d}.jpg"
        cv2.imwrite(str(path), np.vstack(chunk), [cv2.IMWRITE_JPEG_QUALITY, 85])
        written.append(path)
    return written


def _segment_value(segments: Any, t: float, default: Any) -> Any:
    """A label that may be one value or a list of [from, to, value] time segments."""
    if not isinstance(segments, list):
        return segments if segments is not None else default
    for seg in segments:
        lo, hi, value = seg
        if lo - 1e-6 <= t <= hi + 1e-6:
            return value
    return default


AUTO_MIN_HEIGHT = 40.0  # labelling guide: judgeable `auto` needs this native height


def _judgeable(value: object, box: list[float], helmet: str) -> bool:
    """`auto`: the box is at least AUTO_MIN_HEIGHT px tall and the helmet state is known."""
    if value == "auto":
        return box[3] - box[1] >= AUTO_MIN_HEIGHT and helmet != "cant_tell"
    return bool(value)


def _interpolate(keyframes: dict[float, list[float]], t: float) -> list[float] | None:
    keys = sorted(keyframes)
    if not keys or t < keys[0] - 1e-6 or t > keys[-1] + 1e-6:
        return None
    for a, b in zip(keys, keys[1:], strict=False):
        if a - 1e-6 <= t <= b + 1e-6:
            w = 0 if b == a else (t - a) / (b - a)
            return [ka + w * (kb - ka) for ka, kb in zip(keyframes[a], keyframes[b], strict=True)]
    return list(keyframes[keys[-1]])


def build(clip: str, frames_dir: Path, labels_path: Path, out: Path, extra: dict) -> dict:
    """Truth JSON from drafts, tracks and the labeller's decisions.

    labels/<clip>.yaml keys: `shots` (list, from shot detection, edited), `people` (track id ->
    {helmet, vest, judgeable, operator, head_covering, delete, merge_into, from, to}, where
    helmet, vest and judgeable may be time segments [[from, to, value], ...]), `default_person`
    (applied to tracks not listed), `add_people` (token -> {keyframes: {t: box}, labels}),
    `machines` (track id -> {type, activity, delete, merge_into}), `add_machines`,
    `cameras` (shot id -> team camera dict), `lighting` (shot id -> day|shade|night),
    `shot_defaults` (shot id -> person labels, between `default_person` and a track's own)."""
    folder = frames_dir / clip
    meta = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
    tracks = json.loads((folder / "tracks.json").read_text(encoding="utf-8"))
    labels = yaml.safe_load(labels_path.read_text(encoding="utf-8")) or {}
    side = labels_path.with_name(labels_path.stem + ".adjudicated.yaml")
    if side.exists():
        # Protocol v1.4 blind check: people the drafts missed, kept apart from the labels.
        extra_people = (yaml.safe_load(side.read_text(encoding="utf-8")) or {}).get("add_people")
        labels["add_people"] = {**(labels.get("add_people") or {}), **(extra_people or {})}
    default_person = labels.get("default_person", {})
    people_labels = labels.get("people", {}) or {}
    machine_labels = labels.get("machines", {}) or {}
    times = {s["frame"]: s["t"] for s in meta["samples"]}
    shot_of = {s["frame"]: s["shot"] for s in meta["samples"]}
    # Per-shot defaults for compilations whose shots show different crews.
    shot_defaults = labels.get("shot_defaults") or {}
    width, height = meta["size"]

    def clip_box(box: list[float]) -> list[float]:
        x1, y1, x2, y2 = box[:4]
        return [
            round(min(max(x1, 0.0), width - 1.0), 1),
            round(min(max(y1, 0.0), height - 1.0), 1),
            round(min(max(x2, 1.0), float(width)), 1),
            round(min(max(y2, 1.0), float(height)), 1),
        ]

    per_frame_people: dict[int, list[dict]] = defaultdict(list)
    per_frame_machines: dict[int, list[dict]] = defaultdict(list)

    def resolve(tid: str, table: dict) -> tuple[str, dict]:
        seen = set()
        while tid in table and table[tid] and table[tid].get("merge_into") and tid not in seen:
            seen.add(tid)
            tid = table[tid]["merge_into"]
        return tid, table.get(tid, {}) or {}

    for tid, tr in tracks["people"].items():
        own = people_labels.get(tid, {}) or {}
        if own.get("delete"):
            continue
        token, lab = resolve(tid, people_labels)
        base = {**default_person, **shot_defaults.get(shot_of.get(tr["points"][0][0]), {})}
        lab = {**base, **lab}
        if lab.get("delete"):
            continue
        points = list(tr["points"])
        if own.get("fill"):
            # The labeller saw this worker stay in view: draft misses between two of the
            # track's points (at most `fill` seconds apart, default 8) get an interpolated box.
            limit = 8.0 if own["fill"] is True else float(own["fill"])
            have = {f for f, _ in points}
            filled = []
            for (f0, b0), (f1, b1) in zip(points, points[1:], strict=False):
                t0, t1 = times[f0], times[f1]
                if t1 - t0 > limit:
                    continue
                for f, tt in times.items():
                    if t0 < tt < t1 and f not in have:
                        w = (tt - t0) / (t1 - t0)
                        box = [x + w * (y - x) for x, y in zip(b0[:4], b1[:4], strict=True)]
                        filled.append([f, box])
            points = sorted(points + filled, key=lambda x: x[0])
        for frame, b in points:
            t = times[frame]
            if "from" in own and t < own["from"] - 1e-6 or "to" in own and t > own["to"] + 1e-6:
                continue
            if own.get("split"):
                # The draft track jumps between workers: each time segment is its own worker
                # (token) with its own labels; points outside every segment are dropped.
                seg = next(
                    (x for x in own["split"] if x["from"] - 1e-6 <= t <= x["to"] + 1e-6), None
                )
                if seg is None:
                    continue
                token, lab = seg["token"], {**base, **seg}
            box = own.get("boxes", {}).get(frame) or b[:4]
            helmet = _segment_value(lab.get("helmet"), t, "cant_tell")
            per_frame_people[frame].append(
                {
                    "token": token,
                    "box": clip_box(box),
                    "helmet": helmet,
                    "vest": _segment_value(lab.get("vest"), t, "cant_tell"),
                    "judgeable": _judgeable(
                        _segment_value(lab.get("judgeable"), t, False), box, helmet
                    ),
                    "occluded": bool(_segment_value(lab.get("occluded"), t, False)),
                    "operator": bool(_segment_value(lab.get("operator"), t, False)),
                    "head_covering": bool(lab.get("head_covering", False)),
                }
            )
    for token, add in (labels.get("add_people") or {}).items():
        keys = {float(k): v for k, v in add["keyframes"].items()}
        for frame, t in times.items():
            box = _interpolate(keys, t)
            if box is None:
                continue
            helmet = _segment_value(add.get("helmet"), t, "cant_tell")
            per_frame_people[frame].append(
                {
                    "token": token,
                    "box": clip_box(box),
                    "helmet": helmet,
                    "vest": _segment_value(add.get("vest"), t, "cant_tell"),
                    "judgeable": _judgeable(
                        _segment_value(add.get("judgeable"), t, False), box, helmet
                    ),
                    "occluded": bool(_segment_value(add.get("occluded"), t, False)),
                    "operator": bool(add.get("operator", False)),
                    "head_covering": bool(add.get("head_covering", False)),
                }
            )
    for tid, tr in tracks["machines"].items():
        own = machine_labels.get(tid, {}) or {}
        if own.get("delete"):
            continue
        token, lab = resolve(tid, machine_labels)
        if lab.get("delete"):
            continue
        for frame, b in tr["points"]:
            t = times[frame]
            per_frame_machines[frame].append(
                {
                    "token": token,
                    "box": clip_box(b[:4]),
                    "type": lab.get("type", b[5]),
                    "activity": _segment_value(lab.get("activity"), t, "unsure"),
                }
            )
    for token, add in (labels.get("add_machines") or {}).items():
        keys = {float(k): v for k, v in add["keyframes"].items()}
        for frame, t in times.items():
            box = _interpolate(keys, t)
            if box is not None:
                per_frame_machines[frame].append(
                    {
                        "token": token,
                        "box": clip_box(box),
                        "type": add["type"],
                        "activity": _segment_value(add.get("activity"), t, "unsure"),
                    }
                )
    shots = labels.get("shots") or json.loads((folder / "shots.json").read_text(encoding="utf-8"))
    cameras = labels.get("cameras") or {}
    lighting = labels.get("lighting") or {}
    truth_shots = []
    for s in shots:
        view = s.get("view", "fixed" if s.get("fixed_view") else "moving")
        entry = {
            "id": s["id"],
            "start": s["start"],
            "end": s["end"],
            "fixed_view": view == "fixed",
            "view": view,
            "lighting": lighting.get(s["id"], "day"),
        }
        if s["id"] in cameras:
            entry["camera"] = cameras[s["id"]]
        truth_shots.append(entry)

    def shot_for(t: float, fallback: str) -> str:
        for sh in truth_shots:
            if sh["start"] - 1e-6 <= t <= sh["end"] + 1e-6:
                return sh["id"]
        return fallback

    samples = []
    for s in meta["samples"]:
        people = per_frame_people.get(s["frame"], [])
        # one entry per token per sample: a merged track can overlap itself; keep the larger box
        uniq: dict[str, dict] = {}
        for p in people:
            q = uniq.get(p["token"])
            if q is None or (p["box"][3] - p["box"][1]) > (q["box"][3] - q["box"][1]):
                uniq[p["token"]] = p
        mach: dict[str, dict] = {}
        for m in per_frame_machines.get(s["frame"], []):
            mach.setdefault(m["token"], m)
        samples.append(
            {
                "t": s["t"],
                "frame": s["frame"],
                "shot": shot_for(s["t"], s["shot"]),
                "people": list(uniq.values()),
                "machines": list(mach.values()),
            }
        )
    ep = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))["episodes"]
    links = link_fragments(samples, ep["link_gap_seconds"], ep["link_min_iou"])
    truth = {
        "clip": clip,
        "fps": meta["fps"],
        "size": meta["size"],
        "sample_period_s": labels.get("sample_period_s", extra.get("sample_period_s", 1.0)),
        "site": labels.get("site", extra.get("site", clip)),
        "use": labels.get("use", extra.get("use", "")),
        "shots": truth_shots,
        "samples": samples,
        "links": links,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{clip}.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    return truth


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--clip", required=True)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--shots", type=Path, required=True)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--min-seconds", type=float, default=10.0)
    p.add_argument("--kinds", nargs="+", default=["fixed", "slow_pan"])
    for name in ("draft", "link", "sheets"):
        q = sub.add_parser(name)
        q.add_argument("--clip", required=True)
        q.add_argument("--every-s", type=float, default=5.0)
    b = sub.add_parser("build")
    b.add_argument("--clip", required=True)
    b.add_argument("--labels", type=Path, required=True)
    b.add_argument("--out", type=Path, default=DATA / "truth")
    b.add_argument("--site", default="")
    b.add_argument("--use", default="")
    b.add_argument("--sample-period", type=float, default=1.0)
    parser.add_argument("--frames", type=Path, default=DATA / "frames")
    parser.add_argument(
        "--weights-root",
        type=Path,
        default=ROOT.parents[1] if ROOT.parent.name == ".worktrees" else ROOT,
    )
    args = parser.parse_args(argv)
    if args.cmd == "sample":
        shots = json.loads(args.shots.read_text(encoding="utf-8"))["shots"]
        s = sample(
            args.clip,
            args.video,
            shots,
            args.every,
            args.frames,
            args.min_seconds,
            tuple(args.kinds),
        )
        (args.frames / args.clip / "shots.json").write_text(
            json.dumps(shots, indent=1), encoding="utf-8"
        )
        print(f"{args.clip}: {len(s)} samples")
    elif args.cmd == "draft":
        d = draft(args.clip, args.frames, args.weights_root)
        print(f"{args.clip}: drafts on {len(d)} samples")
    elif args.cmd == "link":
        t = link(args.clip, args.frames)
        print(f"{args.clip}: {len(t['people'])} person tracks, {len(t['machines'])} machine tracks")
    elif args.cmd == "sheets":
        w = sheets(args.clip, args.frames, args.every_s)
        print(f"{args.clip}: {len(w)} review images")
    elif args.cmd == "build":
        truth = build(
            args.clip,
            args.frames,
            args.labels,
            args.out,
            {"site": args.site, "use": args.use, "sample_period_s": args.sample_period},
        )
        from eval.truth import parse

        parse(truth)
        n = sum(len(s["people"]) for s in truth["samples"])
        print(f"{args.clip}: truth with {len(truth['samples'])} samples, {n} person-samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
