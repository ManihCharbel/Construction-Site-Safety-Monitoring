"""Model-stage cache and logic replay for the system evaluation.

The models are the slow part, so they run once per clip and their outputs are cached per
processed frame (`build_cache`):

- the proposed detector's detections and which machines frame differencing flags as active;
- for the people the quality gate passes, each PPE candidate's raw boxes on the padded crop
  and the colour shares the colour-rule baseline needs;
- each PPE model's raw boxes on the full frame (full-frame baselines).

`augment_cache` adds a model to an existing cache without rerunning the detector.

`replay` then runs the decision stages for one system and one parameter setting: the
tri-state rule (edge_camera/ppe.py), checks, persistence vote and rules engine, through the
same functions the node uses (edge_camera/pipeline.py). Grids over thresholds therefore cost
seconds, not hours, and every system runs exactly the same vote and rules.
"""

from __future__ import annotations

import copy
import gzip
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from edge_camera.activity import MachineActivity
from edge_camera.gate import QualityGate
from edge_camera.geometry import CameraGeometry
from edge_camera.pipeline import AlertStage, checks_for, crops_for, rule_results
from edge_camera.ppe import PPEBox, decide
from edge_camera.schema import Box, Check, Detection, EventType, PPEResult, PPEState
from eval.annotate import processed_frames
from eval.truth import ClipTruth, camera_geometry

CLOCK = datetime(2026, 1, 1, tzinfo=UTC)
PPE_TYPES = {EventType.NO_HELMET, EventType.NO_VEST}
ALL_TYPES = set(EventType)

# Colour-rule baseline (B1), HSV in OpenCV units (H 0-180). Fixed before any run.
HAT_COLOURS = {
    "white": ((0, 0, 185), (180, 45, 255)),
    "yellow": ((18, 100, 120), (35, 255, 255)),
    "orange": ((5, 120, 120), (18, 255, 255)),
    "red_low": ((0, 120, 100), (5, 255, 255)),
    "red_high": ((170, 120, 100), (180, 255, 255)),
    "blue": ((100, 120, 80), (125, 255, 255)),
    "green": ((40, 100, 80), (85, 255, 255)),
}
VEST_COLOURS = {
    "fluo_yellow_green": ((25, 120, 150), (45, 255, 255)),
    "fluo_orange": ((5, 150, 150), (18, 255, 255)),
}


def colour_share(hsv: np.ndarray, ranges: dict) -> float:
    if hsv.size == 0:
        return 0.0
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges.values():
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return float(np.count_nonzero(mask)) / mask.size


def colour_features(frame: np.ndarray, person: Detection, ppe_cfg: dict) -> tuple[float, float]:
    """Share of hard-hat colours in the head band and of vest colours in the torso band of the
    worker's own box, on the full-resolution frame."""
    b = person.box
    h = b.height
    x1, x2 = int(b.x1), int(math.ceil(b.x2))
    head = frame[int(b.y1) : int(b.y1 + ppe_cfg["head_region_fraction"] * h), x1:x2]
    t0, t1 = ppe_cfg["torso_region"]
    torso = frame[int(b.y1 + t0 * h) : int(b.y1 + t1 * h), x1:x2]
    hat = colour_share(cv2.cvtColor(head, cv2.COLOR_BGR2HSV), HAT_COLOURS) if head.size else 0.0
    vest = colour_share(cv2.cvtColor(torso, cv2.COLOR_BGR2HSV), VEST_COLOURS) if torso.size else 0.0
    return hat, vest


# --------------------------------------------------------------------------------------------
# Cache


def _dets(rows: list) -> list[Detection]:
    return [Detection(0, r[0], Box(*r[1:5]), r[5]) for r in rows]


def _det_rows(dets: list[Detection]) -> list:
    # Full precision: the replayed quality gate must see exactly the boxes the cached run saw.
    return [[d.label, *d.box.as_list(), d.confidence] for d in dets]


def _ppe_rows(boxes: list[PPEBox]) -> list:
    # Full precision, like detections: rounding can collapse a sliver box the live node keeps.
    return [[b.item, *b.box.as_list(), b.confidence] for b in boxes]


ROUNDED_PX = 0.1  # caches written before full precision rounded PPE boxes to this step


def _ppe_boxes(rows: list) -> list[PPEBox]:
    out = []
    for r in rows:
        x1, y1, x2, y2 = r[1:5]
        # A box the live node kept (x2 > x1) can round to zero width in an older cache; give
        # it back the rounding step so it stays present, as it was live.
        x2 = x2 if x2 > x1 else x1 + ROUNDED_PX
        y2 = y2 if y2 > y1 else y1 + ROUNDED_PX
        out.append(PPEBox(r[0], Box(x1, y1, x2, y2), r[5]))
    return out


def build_cache(
    video: Path,
    truth: ClipTruth,
    cfg: dict[str, Any],
    detector: Any,
    ppe_models: dict[str, Any],
    full_frame_models: dict[str, Any],
    out: Path,
    target_fps: float = 5.0,
    progress: bool = False,
    warmup: float = 3.0,
) -> Path:
    """Run the models on the processed frames of a clip's scored shots (fixed or slow-pan, at
    least 10 s), plus `warmup` seconds before each so the vote and frame differencing start
    with history, and write the cache (gzip JSONL)."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    windows = [
        (s.start - warmup, s.end)
        for s in truth.shots.values()
        if s.view in ("fixed", "slow_pan") and s.duration >= 10.0
    ]
    frames = {
        f
        for f in processed_frames(total, fps, target_fps)
        if any(lo <= f / fps <= hi for lo, hi in windows)
    }
    gate = QualityGate(cfg)
    geo = cfg["geometry"]
    activity = None
    shot_of_prev = None
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with gzip.open(out, "wt", encoding="utf-8") as stream:
        index = 0
        while True:
            if not cap.grab():
                break
            if index not in frames:
                index += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            t = index / fps
            shot = next((s.id for s in truth.shots.values() if s.start <= t <= s.end), None)
            if shot != shot_of_prev or activity is None:
                activity = MachineActivity(
                    geo["activity_window_seconds"],
                    geo["activity_min_change"],
                    geo["activity_min_visible_fraction"],
                )
                shot_of_prev = shot
            dets = detector.detect(frame, index)
            active = activity.update(frame, t, dets)
            results = gate.judge(dets)
            passed = [r.detection for r in results if r.passed]
            record: dict[str, Any] = {
                "t": round(t, 4),
                "frame": index,
                "shot": shot,
                "det": _det_rows(dets),
                "active": [dets.index(a) for a in active],
                "passed": [dets.index(p) for p in passed],
            }
            if passed:
                regions = crops_for(frame, passed, cfg["ppe"]["crop_padding"])
                record["regions"] = [[round(v, 1) for v in r.as_list()] for r, _ in regions]
                record["ppe"] = {}
                for name, model in ppe_models.items():
                    boxes = model.detect([v for _, v in regions], cfg["ppe"]["crop_size"])
                    record["ppe"][name] = [_ppe_rows(b) for b in boxes]
                record["colour"] = [
                    [round(v, 4) for v in colour_features(frame, p, cfg["ppe"])] for p in passed
                ]
            if full_frame_models:
                record["ff"] = {
                    name: _ppe_rows(model.detect([frame], 640)[0])
                    for name, model in full_frame_models.items()
                }
            stream.write(json.dumps(record) + "\n")
            count += 1
            if progress and count % 500 == 0:
                print(f"  {video.name}: {count} frames", flush=True)
            index += 1
    cap.release()
    return out


def augment_cache(
    path: Path,
    video: Path,
    cfg: dict[str, Any],
    ppe_models: dict[str, Any],
    full_frame_models: dict[str, Any],
) -> Path:
    """Add PPE models to an existing cache, in place: their boxes on the crops of the people the
    cached gate passed, and on the full frame. The detector, gate and frame differencing are
    not rerun, so a new model sees exactly the crops every other model saw."""
    records = load_cache(path)
    by_frame = {r["frame"]: r for r in records}
    cap = cv2.VideoCapture(str(video))
    index, last = 0, max(by_frame, default=-1)
    while index <= last and cap.grab():
        rec = by_frame.get(index)
        if rec is not None:
            ok, frame = cap.retrieve()
            if not ok:
                break
            if rec["passed"]:
                dets = _dets(rec["det"])
                people = [dets[i] for i in rec["passed"]]
                views = [v for _, v in crops_for(frame, people, cfg["ppe"]["crop_padding"])]
                for name, model in ppe_models.items():
                    boxes = model.detect(views, cfg["ppe"]["crop_size"])
                    rec.setdefault("ppe", {})[name] = [_ppe_rows(b) for b in boxes]
            for name, model in full_frame_models.items():
                rec.setdefault("ff", {})[name] = _ppe_rows(model.detect([frame], 640)[0])
        index += 1
    cap.release()
    missing = [r["frame"] for r in records if r["frame"] >= index]
    if missing:
        raise RuntimeError(f"{path.name}: video ended before frame {missing[0]}")
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as stream:
        for r in records:
            stream.write(json.dumps(r) + "\n")
    tmp.replace(path)
    return path


def load_cache(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------------------------
# Replay


@dataclass
class SystemSpec:
    """One system under test and its parameters."""

    name: str
    kind: str  # "S", "colour", "crop_ppe", "full_frame"
    ppe_model: str | None = None
    min_box_confidence: float | None = None
    required_flags: int | None = None
    lo: float | None = None
    hi: float | None = None
    missing_vest_means_not_wearing: bool | None = None
    gate_min_height: int | None = None  # must match the gate the cache was built with

    def types(self) -> list[str]:
        if self.kind == "S":
            return [t.value for t in EventType]
        return ["no_helmet", "no_vest"]

    def config(self, cfg: dict[str, Any]) -> dict[str, Any]:
        c = copy.deepcopy(cfg)
        if self.min_box_confidence is not None:
            c["ppe"]["min_box_confidence"] = self.min_box_confidence
        if self.missing_vest_means_not_wearing is not None:
            c["ppe"]["missing_vest_means_not_wearing"] = self.missing_vest_means_not_wearing
        if self.required_flags is not None:
            c["vote"]["required_flags"] = self.required_flags
        if self.gate_min_height is not None:
            c["quality_gate"]["min_box_height_px"] = self.gate_min_height
        return c


def _tri(share: float, lo: float, hi: float) -> PPEState:
    if share >= hi:
        return PPEState.WEARING
    if share <= lo:
        return PPEState.NOT_WEARING
    return PPEState.CANT_TELL


def replay(
    cache: list[dict],
    truth: ClipTruth,
    spec: SystemSpec,
    cfg: dict[str, Any],
    camera_id: str,
    keep_frames: set[int] | None = None,
    ppe_override: Any = None,
    active_override: Any = None,
) -> tuple[list[dict], list[dict]]:
    """Alerts (new events only) and per-frame judgements for one system on one clip.
    `keep_frames` restricts the replay to those processed frames (CPU-constrained replay).
    The overrides replace a stage with the truth (oracle runs, Section 9):
    `ppe_override(t, people) -> list[PPEResult]`, `active_override(t, detections) -> list`."""
    c = spec.config(cfg)
    geo = c["geometry"]
    min_spread = geo["calibration_min_spread"]
    cameras: dict[str, CameraGeometry | None] = {
        sid: camera_geometry(s, min_spread) for sid, s in truth.shots.items()
    }
    alerts_stage = AlertStage(c, camera_id, CLOCK)
    gate = QualityGate(c)
    types = {EventType(t) for t in spec.types()}
    alerts, judgements = [], []
    for rec in cache:
        if keep_frames is not None and rec["frame"] not in keep_frames:
            continue
        t = rec["t"]
        dets = _dets(rec["det"])
        camera = cameras.get(rec["shot"]) if rec["shot"] else None
        checks: list[Check] = []
        facts = []
        rows = []
        if spec.kind in ("S", "colour", "crop_ppe"):
            results = gate.judge(dets)
            passed_idx = [dets.index(r.detection) for r in results if r.passed]
            if keep_frames is None and passed_idx != rec["passed"]:
                raise RuntimeError(f"gate replay diverged at frame {rec['frame']}")
            # In a CPU-constrained replay the crop-cap rotation can pick other people than the
            # cached run; only people with cached model outputs are judged then.
            slot = {i: k for k, i in enumerate(rec["passed"])}
            passed_idx = [i for i in passed_idx if i in slot]
            passed = [dets[i] for i in passed_idx]
            if spec.kind in ("S", "crop_ppe") and passed:
                raw = [
                    (Box(*rec["regions"][slot[i]]), _ppe_boxes(rec["ppe"][spec.ppe_model][slot[i]]))
                    for i in passed_idx
                ]
                ppe = rule_results(passed, raw, c["ppe"])
                if ppe_override is not None:
                    ppe = ppe_override(t, passed)
            elif spec.kind == "colour" and passed:
                ppe = [
                    PPEResult(
                        dets[i],
                        _tri(rec["colour"][slot[i]][0], spec.lo, spec.hi),
                        _tri(rec["colour"][slot[i]][1], spec.lo, spec.hi),
                    )
                    for i in passed_idx
                ]
            else:
                ppe = []
            if spec.kind == "S" and camera is not None:
                active = [dets[i] for i in rec["active"]]
                if active_override is not None:
                    active = active_override(t, dets)
                facts = camera.evaluate(dets, active, geo)
            checks = checks_for(
                t, ppe, dets, facts, camera if spec.kind == "S" else None, geo, types
            )
            judged = {id(r.detection): r for r in ppe}
            for r in results:
                j = judged.get(id(r.detection))
                rows.append(
                    {
                        "box": r.detection.box.as_list(),
                        "gate": r.reason.value if r.reason else None,
                        "helmet": j.helmet.value if j else None,
                        "vest": j.vest.value if j else None,
                    }
                )
        elif spec.kind == "full_frame":
            boxes = _ppe_boxes(rec["ff"][spec.ppe_model])
            workers = [
                b
                for b in boxes
                if b.item == "person" and b.confidence >= c["ppe"]["min_box_confidence"]
            ]
            ppe = []
            for w in workers:
                helmet, vest = decide(boxes, w.box, c["ppe"])
                ppe.append(
                    PPEResult(Detection(rec["frame"], "person", w.box, w.confidence), helmet, vest)
                )
                rows.append(
                    {
                        "box": w.box.as_list(),
                        "gate": None,
                        "helmet": helmet.value,
                        "vest": vest.value,
                    }
                )
            checks = checks_for(t, ppe, [], [], None, geo, types)
            if not any(b.item == "person" for b in boxes):
                # A helmet-only model (no person class): its helmet and no-helmet boxes are
                # the places, as published models of this kind are used.
                floor = c["ppe"]["min_box_confidence"]
                for b in boxes:
                    if b.confidence >= floor and b.item in ("helmet", "no_helmet"):
                        checks.append(Check(EventType.NO_HELMET, b.box, b.item == "no_helmet", t))
        confirmed, outputs = alerts_stage.step(t, checks, facts)
        for confirmation, o in zip(confirmed, outputs, strict=True):
            e = o.event
            new = o.kind == "new"
            alerts.append(
                {
                    "system": spec.name,
                    "clip": truth.clip,
                    "type": e.type.value,
                    "kind": o.kind,
                    # an update is matched where and when its confirmation happened
                    "confirmed_s": (e.confirmed_at - CLOCK).total_seconds()
                    if new
                    else confirmation.confirmed_at,
                    "first_seen_s": (e.first_seen - CLOCK).total_seconds(),
                    "box": e.box.as_list() if new else confirmation.box.as_list(),
                    "event_id": e.event_id,
                    "zone": e.zone,
                }
            )
        judgements.append(
            {
                "t": t,
                "people": rows,
                "checks": [[ch.event_type.value, ch.box.as_list(), ch.flagged] for ch in checks],
                "confirmed": [[cf.event_type.value, cf.box.as_list()] for cf in confirmed],
            }
        )
    return alerts, judgements


def write_run(
    folder: Path, spec: SystemSpec, per_clip: dict[str, tuple[list, list]], extra: dict
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"types": spec.types(), "spec": spec.__dict__, **extra}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for clip, (alerts, judgements) in per_clip.items():
        (folder / f"{clip}.alerts.jsonl").write_text(
            "".join(json.dumps(a) + "\n" for a in alerts), encoding="utf-8"
        )
        (folder / f"{clip}.judgements.jsonl").write_text(
            "".join(json.dumps(j) + "\n" for j in judgements), encoding="utf-8"
        )
