"""Ground truth for the system evaluation: file format, validation and episode building
(eval/docs/PROTOCOL.md, Section 4).

One JSON file per clip. Samples sit on frames the node processes; each lists every person and
machine with the labels of eval/docs/LABELLING_GUIDE.md. Worker and machine tokens are
anonymous links within one shot, used only to build episodes; no system ever reads them.

Episodes are built here, never by hand, so the rules of Section 4.4 are applied the same way to
every clip.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from edge_camera.geometry import CameraGeometry
from edge_camera.schema import Box, Detection

PPE_STATES = {"wearing", "not_wearing", "cant_tell"}
ACTIVITY = {"active", "parked", "unsure"}
MACHINE_TYPES = {
    "excavator",
    "wheel_loader",
    "backhoe_loader",
    "dozer",
    "compactor",
    "grader",
    "dump_truck",
    "mobile_crane",
    "tower_crane",
    "truck",
    "cement_truck",
    "other_machine",
}
LIGHTING = {"day", "shade", "night"}
VIEWS = {"fixed", "slow_pan", "moving", "excluded"}  # excluded: not labelled (dev subset)
# Protocol v1.1: PPE events are scored on fixed and slow-pan shots (PPE judgement does not need
# a still camera); zone events only on fixed shots (zones, frame differencing and the homography
# do).
PPE_TYPES = ("no_helmet", "no_vest")
PPE_VIEWS = ("fixed", "slow_pan")
ZONE_VIEWS = ("fixed",)


def views_for(event_type: str) -> tuple[str, ...]:
    return PPE_VIEWS if event_type in PPE_TYPES else ZONE_VIEWS


class TruthError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Person:
    token: str
    box: Box
    helmet: str
    vest: str
    judgeable: bool
    occluded: bool = False
    operator: bool = False
    head_covering: bool = False


@dataclass(frozen=True, slots=True)
class Machine:
    token: str
    box: Box
    type: str
    activity: str


@dataclass(frozen=True, slots=True)
class Sample:
    t: float
    frame: int
    shot: str
    people: tuple[Person, ...]
    machines: tuple[Machine, ...]


@dataclass(frozen=True, slots=True)
class Shot:
    id: str
    start: float
    end: float
    fixed_view: bool
    lighting: str = "day"
    camera: dict | None = None  # team camera format: image_size, references, restricted_zones
    view: str = "fixed"

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(slots=True)
class ClipTruth:
    clip: str
    fps: float
    size: tuple[int, int]
    sample_period: float
    shots: dict[str, Shot]
    samples: list[Sample]
    site: str = ""
    use: str = ""

    def scored_shots(self, min_seconds: float, views: tuple[str, ...] = ZONE_VIEWS) -> list[Shot]:
        return [s for s in self.shots.values() if s.view in views and s.duration >= min_seconds]

    def shot_at(
        self, t: float, min_seconds: float, views: tuple[str, ...] = ZONE_VIEWS
    ) -> Shot | None:
        for s in self.scored_shots(min_seconds, views):
            if s.start <= t <= s.end:
                return s
        return None

    def scored_hours(self, min_seconds: float, views: tuple[str, ...] = ZONE_VIEWS) -> float:
        return sum(s.duration for s in self.scored_shots(min_seconds, views)) / 3600

    def hours_for(self, event_type: str, min_seconds: float) -> float:
        return self.scored_hours(min_seconds, views_for(event_type))


@dataclass(slots=True)
class Episode:
    id: str
    clip: str
    shot: str
    type: str
    token: str
    start: float
    end: float
    flags: list[tuple[float, Box]]
    judgeable_flags: int
    required: bool
    zone: str | None = None
    height_px: float = math.nan
    occluded: bool = False
    head_covering: bool = False
    crowd: bool = False
    lighting: str = "day"
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def box_near(self, t: float) -> Box:
        """The worker's labelled box at the flagged sample nearest to time t."""
        return min(self.flags, key=lambda f: abs(f[0] - t))[1]


def _box(values: Any, where: str) -> Box:
    try:
        return Box.from_list(values)
    except ValueError as error:
        raise TruthError(f"{where}: {error}") from error


def _choice(value: Any, allowed: set[str], where: str) -> str:
    if value not in allowed:
        raise TruthError(f"{where}: {value!r} not in {sorted(allowed)}")
    return value


def parse(data: dict[str, Any]) -> ClipTruth:
    """Validate and load one clip's truth from its JSON form."""
    clip = data.get("clip")
    if not isinstance(clip, str) or not clip:
        raise TruthError("truth needs a clip name")
    shots = {}
    for s in data.get("shots", []):
        view = s.get("view", "fixed" if s.get("fixed_view") else "moving")
        shot = Shot(
            id=str(s["id"]),
            start=float(s["start"]),
            end=float(s["end"]),
            fixed_view=view == "fixed",
            lighting=_choice(s.get("lighting", "day"), LIGHTING, f"{clip} shot {s['id']}"),
            camera=s.get("camera"),
            view=_choice(view, VIEWS, f"{clip} shot {s['id']}"),
        )
        if shot.end <= shot.start:
            raise TruthError(f"{clip} shot {shot.id}: end must be after start")
        if shot.id in shots:
            raise TruthError(f"{clip}: shot {shot.id} given twice")
        shots[shot.id] = shot
    ordered = sorted(shots.values(), key=lambda s: s.start)
    for a, b in zip(ordered, ordered[1:], strict=False):
        if b.start < a.end - 1e-6:
            raise TruthError(f"{clip}: shots {a.id} and {b.id} overlap")
    samples = []
    last_t = -math.inf
    for i, s in enumerate(data.get("samples", [])):
        where = f"{clip} sample {i}"
        t = float(s["t"])
        if t <= last_t:
            raise TruthError(f"{where}: samples must be in strictly increasing time")
        last_t = t
        shot_id = str(s["shot"])
        if shot_id not in shots:
            raise TruthError(f"{where}: unknown shot {shot_id}")
        if not shots[shot_id].start - 1e-6 <= t <= shots[shot_id].end + 1e-6:
            raise TruthError(f"{where}: time {t} outside shot {shot_id}")
        people, tokens = [], set()
        for p in s.get("people", []):
            token = str(p["token"])
            if token in tokens:
                raise TruthError(f"{where}: worker token {token} twice in one sample")
            tokens.add(token)
            people.append(
                Person(
                    token=token,
                    box=_box(p["box"], where),
                    helmet=_choice(p["helmet"], PPE_STATES, where),
                    vest=_choice(p["vest"], PPE_STATES, where),
                    judgeable=bool(p["judgeable"]),
                    occluded=bool(p.get("occluded", False)),
                    operator=bool(p.get("operator", False)),
                    head_covering=bool(p.get("head_covering", False)),
                )
            )
        machines, mtokens = [], set()
        for m in s.get("machines", []):
            token = str(m["token"])
            if token in mtokens:
                raise TruthError(f"{where}: machine token {token} twice in one sample")
            mtokens.add(token)
            machines.append(
                Machine(
                    token=token,
                    box=_box(m["box"], where),
                    type=_choice(m["type"], MACHINE_TYPES, where),
                    activity=_choice(m["activity"], ACTIVITY, where),
                )
            )
        samples.append(Sample(t, int(s["frame"]), shot_id, tuple(people), tuple(machines)))
    size = data.get("size")
    if not isinstance(size, list) or len(size) != 2:
        raise TruthError(f"{clip}: size must be [width, height]")
    return ClipTruth(
        clip=clip,
        fps=float(data["fps"]),
        size=(int(size[0]), int(size[1])),
        sample_period=float(data["sample_period_s"]),
        shots=shots,
        samples=samples,
        site=str(data.get("site", "")),
        use=str(data.get("use", "")),
    )


def load(path: Path) -> ClipTruth:
    return parse(json.loads(Path(path).read_text(encoding="utf-8")))


def load_dir(folder: Path, clips: list[str] | None = None) -> dict[str, ClipTruth]:
    truths = {}
    for path in sorted(Path(folder).glob("*.json")):
        truth = load(path)
        if clips is None or truth.clip in clips:
            truths[truth.clip] = truth
    return truths


def camera_geometry(shot: Shot, min_spread: float) -> CameraGeometry | None:
    """The shot's camera in the team's format, or None. Calibrated when it has references;
    otherwise image space, which still tests restricted zones but no danger zones."""
    if not shot.camera:
        return None
    cfg = dict(shot.camera)
    calibrated = "reference_pixels" in cfg and "reference_ground_m" in cfg
    if not calibrated:
        cfg.pop("reference_pixels", None)
        cfg.pop("reference_ground_m", None)
    return CameraGeometry.from_config(cfg, image_space=not calibrated, min_spread=min_spread)


ADJUDICATED = "ADJ_"  # token prefix of people added by the blind check (eval/adjudicate.py)


def centre_in(a: Box, b: Box) -> bool:
    cx, cy = (a.x1 + a.x2) / 2, (a.y1 + a.y2) / 2
    return b.x1 <= cx <= b.x2 and b.y1 <= cy <= b.y2


def same_place(a: Box, b: Box, min_iou: float) -> bool:
    """IoU at least `min_iou`, or the centre of either box inside the other."""
    if a.iou(b) >= min_iou:
        return True
    return centre_in(a, b) or centre_in(b, a)


def link_fragments(samples: list[dict], gap: float, min_iou: float) -> list[dict]:
    """Protocol v1.3: join one worker's track fragments within a shot.

    Draft tracks break when a worker is missed for a sample or moves fast, and each fragment
    would otherwise be its own episode: a worker seen once would count as several required
    episodes, which only a system raising duplicate alerts could hit. Fragment B continues
    fragment A when B starts after A's last sample, at most `gap` seconds later, the two never
    share a sample, and A's last box and B's first box are at the same place. Each fragment has
    at most one successor; the closest in time wins, then the higher IoU. Tokens are renamed in
    place to the first token of their chain; the links are returned for the truth file.
    People added by the blind check (tokens starting with `ADJ_`, v1.4) are never linked: an
    addition stays one sample, so it can never create a required episode."""
    by_shot: dict[str, dict[str, list[tuple[float, Box]]]] = defaultdict(lambda: defaultdict(list))
    for s in samples:
        for p in s["people"]:
            if p["token"].startswith(ADJUDICATED):
                continue
            by_shot[s["shot"]][p["token"]].append((s["t"], Box.from_list(p["box"])))
    links: list[dict] = []
    head: dict[tuple[str, str], str] = {}
    for shot, tracks in by_shot.items():
        times = {k: {t for t, _ in v} for k, v in tracks.items()}
        pairs = []
        for a, va in tracks.items():
            last_t, last_box = max(va, key=lambda x: x[0])
            for b, vb in tracks.items():
                first_t, first_box = min(vb, key=lambda x: x[0])
                dt = first_t - last_t
                if a == b or dt <= 1e-9 or dt > gap + 1e-9 or times[a] & times[b]:
                    continue
                if same_place(last_box, first_box, min_iou):
                    pairs.append((dt, -last_box.iou(first_box), a, b))
        succ: dict[str, str] = {}
        pred: dict[str, str] = {}
        for _, _, a, b in sorted(pairs):
            if a not in succ and b not in pred:
                succ[a], pred[b] = b, a
        for token in tracks:
            root = token
            while root in pred:
                root = pred[root]
            if root != token:
                head[(shot, token)] = root
                links.append({"shot": shot, "from": token, "to": root})
    for s in samples:
        for p in s["people"]:
            p["token"] = head.get((s["shot"], p["token"]), p["token"])
    return sorted(links, key=lambda x: (x["shot"], x["to"], x["from"]))


def _runs(seq: list[tuple[float, str, Person]], bridge: float) -> list[list[tuple[float, Person]]]:
    """Split one worker's (time, state, person) samples into runs of flagged samples.
    `flag` extends a run, `clear` ends it, `gap` neither, but a run also ends when two flags
    are more than `bridge` seconds apart."""
    runs: list[list[tuple[float, Person]]] = []
    current: list[tuple[float, Person]] = []
    for t, state, person in seq:
        if state == "clear":
            if current:
                runs.append(current)
            current = []
        elif state == "flag":
            if current and t - current[-1][0] > bridge + 1e-9:
                runs.append(current)
                current = []
            current.append((t, person))
    if current:
        runs.append(current)
    return runs


def _ppe_state(person: Person, item: str) -> str:
    value = person.helmet if item == "helmet" else person.vest
    return {"not_wearing": "flag", "wearing": "clear"}.get(value, "gap")


def build_episodes(
    truth: ClipTruth,
    protocol: dict[str, Any],
    danger_radius_m: dict[str, float],
    min_spread: float,
) -> list[Episode]:
    """Every episode of every type in one clip (Section 4.4)."""
    ep_cfg = protocol["episodes"]
    min_shot = protocol["shots"]["min_scored_seconds"]
    crowd_min = protocol["slices"]["crowd_min_people"]
    episodes: list[Episode] = []
    scored = {s.id for s in truth.scored_shots(min_shot, PPE_VIEWS)}
    zone_scored = {s.id for s in truth.scored_shots(min_shot, ZONE_VIEWS)}
    by_shot: dict[str, list[Sample]] = defaultdict(list)
    for sample in truth.samples:
        if sample.shot in scored:
            by_shot[sample.shot].append(sample)

    for shot_id, samples in by_shot.items():
        shot = truth.shots[shot_id]
        geometry = camera_geometry(shot, min_spread)
        tokens = sorted({p.token for s in samples for p in s.people})
        crowd_times = {s.t for s in samples if len(s.people) >= crowd_min}
        for token in tokens:
            seq = [(s.t, p, s) for s in samples for p in s.people if p.token == token]
            # PPE episodes; operators are judged like anyone else for PPE.
            for item, etype in (("helmet", "no_helmet"), ("vest", "no_vest")):
                states = [(t, _ppe_state(p, item), p) for t, p, _ in seq]
                for run in _runs(states, ep_cfg["bridge_gap_seconds"]):
                    judgeable = sum(p.judgeable for _, p in run)
                    episodes.append(
                        _episode(truth, shot, etype, token, run, judgeable, crowd_times, ep_cfg)
                    )
            if geometry is None or shot_id not in zone_scored:
                continue
            # Restricted zones: foot point in an image-space polygon, operators never count.
            zones = (shot.camera or {}).get("restricted_zones", {}) or {}
            for name, polygon in zones.items():
                states = []
                for t, p, _ in seq:
                    if p.operator:
                        states.append((t, "gap", p))
                        continue
                    foot = p.box.foot_point
                    if foot[1] >= truth.size[1] - 0.5:
                        states.append((t, "gap", p))  # feet cut off: position unknown
                        continue
                    inside = _inside(polygon, foot)
                    states.append((t, "flag" if inside else "clear", p))
                for run in _runs(states, ep_cfg["bridge_gap_seconds"]):
                    episodes.append(
                        _episode(
                            truth,
                            shot,
                            "in_restricted_zone",
                            token,
                            run,
                            len(run),
                            crowd_times,
                            ep_cfg,
                            zone=name,
                        )
                    )
            if geometry.calibration is None:
                continue
            states = []
            for t, p, s in seq:
                if p.operator:
                    states.append((t, "gap", p))
                    continue
                pos = geometry.position(Detection(s.frame, "person", p.box, 1.0))
                if pos is None:
                    states.append((t, "gap", p))
                    continue
                active = [m for m in s.machines if m.type in danger_radius_m]
                if any(m.activity == "unsure" for m in active):
                    near_unsure = any(
                        _distance(geometry, s, m, pos) <= danger_radius_m[m.type]
                        for m in active
                        if m.activity == "unsure"
                    )
                else:
                    near_unsure = False
                inside = any(
                    _distance(geometry, s, m, pos) <= danger_radius_m[m.type]
                    for m in active
                    if m.activity == "active"
                )
                if inside:
                    states.append((t, "flag", p))
                elif near_unsure:
                    states.append((t, "gap", p))
                else:
                    states.append((t, "clear", p))
            for run in _runs(states, ep_cfg["bridge_gap_seconds"]):
                episodes.append(
                    _episode(
                        truth,
                        shot,
                        "in_machine_danger_zone",
                        token,
                        run,
                        len(run),
                        crowd_times,
                        ep_cfg,
                    )
                )
    for i, e in enumerate(sorted(episodes, key=lambda e: (e.type, e.start, e.token))):
        e.id = f"{truth.clip}/{e.shot}/{e.type}/{e.token}/{i}"
    return episodes


def _inside(polygon: list[list[float]], point: tuple[float, float]) -> bool:
    """Point in polygon, boundary counted as inside (ray casting plus an edge check)."""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if (
            abs(cross) < 1e-9
            and min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9
            and min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9
        ):
            return True
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xin:
                inside = not inside
    return inside


def _distance(
    geometry: CameraGeometry, sample: Sample, machine: Machine, pos: tuple[float, float]
) -> float:
    centre = geometry.position(Detection(sample.frame, machine.type, machine.box, 1.0))
    if centre is None:
        return math.inf
    return math.dist(pos, centre)


def _episode(
    truth: ClipTruth,
    shot: Shot,
    etype: str,
    token: str,
    run: list[tuple[float, Person]],
    judgeable: int,
    crowd_times: set[float],
    ep_cfg: dict[str, Any],
    zone: str | None = None,
) -> Episode:
    start, end = run[0][0], run[-1][0]
    required = (
        end - start >= ep_cfg["min_duration_seconds"] - 1e-9
        and len(run) >= ep_cfg["min_flagged_samples"]
    )
    if etype in ("no_helmet", "no_vest"):
        required = required and judgeable >= ep_cfg["min_judgeable_flagged"]
    heights = sorted(p.box.height for _, p in run)
    return Episode(
        id="",
        clip=truth.clip,
        shot=shot.id,
        type=etype,
        token=token,
        start=start,
        end=end,
        flags=[(t, p.box) for t, p in run],
        judgeable_flags=judgeable,
        required=required,
        zone=zone,
        height_px=heights[len(heights) // 2],
        occluded=any(p.occluded for _, p in run),
        head_covering=any(p.head_covering for _, p in run),
        crowd=any(t in crowd_times for t, _ in run),
        lighting=shot.lighting,
    )
