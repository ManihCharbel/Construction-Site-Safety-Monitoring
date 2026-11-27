"""One processed frame through the whole node pipeline (doc Section 1, Figure 1).

detector -> quality gate -> PPE on padded full-resolution crops -> tri-state rule
         -> geometry (activity, zones)
         -> checks -> persistence vote -> rules engine -> events

The stages after the models (`checks_for`, `AlertStage`) are shared with the evaluation, which
replays them from cached model outputs; the node and the evaluation therefore run the same
decision code.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

import numpy as np

from edge_camera.detector import Detector
from edge_camera.gate import QualityGate
from edge_camera.geometry import CameraGeometry, GeometryMonitor, is_operator
from edge_camera.ppe import PPEBox, crop_region, decide
from edge_camera.rules import RuleOutput, RulesEngine
from edge_camera.schema import (
    Box,
    Check,
    Confirmation,
    Detection,
    EventType,
    GateResult,
    PPEResult,
    PPEState,
    ZoneFact,
    ZoneKind,
)
from edge_camera.vote import PersistenceVote


class PPEJudge(Protocol):
    """Turns the workers that passed the gate into PPE results."""

    def judge(self, frame: np.ndarray, people: list[Detection]) -> list[PPEResult]: ...


def crops_for(
    frame: np.ndarray, people: Sequence[Detection], padding: float
) -> list[tuple[Box, np.ndarray]]:
    """Padded crop regions and views into the full-resolution frame (D7)."""
    h, w = frame.shape[:2]
    out = []
    for person in people:
        padded = crop_region(person.box, padding, w, h)
        x1, y1 = int(padded.x1), int(padded.y1)
        x2, y2 = int(np.ceil(padded.x2)), int(np.ceil(padded.y2))
        # Model boxes are relative to the pixel slice, so use that same origin for the worker.
        region = Box(x1, y1, x2, y2)
        view = frame[y1:y2, x1:x2]
        out.append((region, view))
    return out


def worker_in_crop(person: Detection, region: Box) -> Box:
    b = person.box
    return Box(b.x1 - region.x1, b.y1 - region.y1, b.x2 - region.x1, b.y2 - region.y1)


class ModelJudge:
    """The proposed PPE step: one batched pass of the PPE model on the crops, then the rule."""

    def __init__(self, model: Any, cfg: dict[str, Any]) -> None:
        self.model = model
        self.cfg = cfg

    def raw(self, frame: np.ndarray, people: list[Detection]) -> list[tuple[Box, list[PPEBox]]]:
        crops = crops_for(frame, people, self.cfg["ppe"]["crop_padding"])
        boxes = self.model.detect([view for _, view in crops], self.cfg["ppe"]["crop_size"])
        return [(region, b) for (region, _), b in zip(crops, boxes, strict=True)]

    def judge(self, frame: np.ndarray, people: list[Detection]) -> list[PPEResult]:
        return rule_results(people, self.raw(frame, people), self.cfg["ppe"])


def rule_results(
    people: Sequence[Detection], raw: Sequence[tuple[Box, list[PPEBox]]], ppe: dict[str, Any]
) -> list[PPEResult]:
    results = []
    for person, (region, boxes) in zip(people, raw, strict=True):
        helmet, vest = decide(boxes, worker_in_crop(person, region), ppe)
        results.append(PPEResult(person, helmet, vest))
    return results


def checks_for(
    t: float,
    ppe_results: Sequence[PPEResult],
    detections: Sequence[Detection],
    facts: Sequence[ZoneFact],
    camera: CameraGeometry | None,
    geometry: dict[str, Any],
    types: set[EventType] | None = None,
) -> list[Check]:
    """Checks for the vote (doc 2.4). Can't tell gives no check (D8). A zone check is made for
    every person whose ground position is known and who is not an operator: flagged when a
    zone fact names them, clear otherwise."""
    types = types or set(EventType)
    checks = []
    for r in ppe_results:
        for kind, state in ((EventType.NO_HELMET, r.helmet), (EventType.NO_VEST, r.vest)):
            if kind in types and state is not PPEState.CANT_TELL:
                checks.append(Check(kind, r.detection.box, state is PPEState.NOT_WEARING, t))
    if camera is None:
        return checks
    zone_types = []
    if EventType.IN_RESTRICTED_ZONE in types and camera.zones:
        zone_types.append((EventType.IN_RESTRICTED_ZONE, ZoneKind.RESTRICTED))
    if EventType.IN_MACHINE_DANGER_ZONE in types and camera.calibration is not None:
        zone_types.append((EventType.IN_MACHINE_DANGER_ZONE, ZoneKind.MACHINE_DANGER))
    if not zone_types:
        return checks
    radii = geometry["danger_radius_m"]
    cabs = [d for d in detections if not d.is_person and d.label in radii]
    for person in (d for d in detections if d.is_person):
        if any(
            is_operator(
                person, m, geometry["operator_inside_fraction"], geometry["operator_foot_band"]
            )
            for m in cabs
        ):
            continue
        if camera.position(person) is None:
            continue
        for kind, zone_kind in zone_types:
            flagged = any(f.detection is person and f.kind is zone_kind for f in facts)
            checks.append(Check(kind, person.box, flagged, t))
    return checks


def zone_name(confirmation: Confirmation, facts: Sequence[ZoneFact]) -> str | None:
    kind = {
        EventType.IN_RESTRICTED_ZONE: ZoneKind.RESTRICTED,
        EventType.IN_MACHINE_DANGER_ZONE: ZoneKind.MACHINE_DANGER,
    }.get(confirmation.event_type)
    if kind is None:
        return None
    best = max(
        (f for f in facts if f.kind is kind),
        key=lambda f: f.detection.box.iou(confirmation.box),
        default=None,
    )
    return best.zone if best is not None else None


@dataclass(slots=True)
class AlertStage:
    """Persistence vote and rules engine for one camera."""

    cfg: dict[str, Any]
    camera_id: str
    clock_start: datetime
    vote: PersistenceVote = field(init=False)
    rules: RulesEngine = field(init=False)

    def __post_init__(self) -> None:
        self.vote = PersistenceVote(self.cfg)
        self.rules = RulesEngine(self.cfg, self.camera_id, self.clock_start)

    def step(
        self, t: float, checks: Sequence[Check], facts: Sequence[ZoneFact] = ()
    ) -> tuple[list[Confirmation], list[RuleOutput]]:
        self.vote.expire(t)
        self.rules.expire(t)
        confirmations, outputs = [], []
        for check in sorted(checks, key=lambda c: (c.event_type.value, c.box.x1, c.box.y1)):
            c = self.vote.add(check)
            if c is not None:
                confirmations.append(c)
                outputs.append(self.rules.add(c, zone_name(c, facts)))
        return confirmations, outputs


@dataclass(slots=True)
class FrameResult:
    t: float
    detections: list[Detection]
    gate: list[GateResult]
    ppe: list[PPEResult]
    active: list[Detection]
    facts: list[ZoneFact]
    checks: list[Check]
    confirmations: list[Confirmation]
    outputs: list[RuleOutput]

    def judgements(self) -> list[dict[str, Any]]:
        """Per person detection: gate reason and PPE states, for coverage and attribution."""
        judged = {id(r.detection): r for r in self.ppe}
        rows = []
        for g in self.gate:
            r = judged.get(id(g.detection))
            rows.append(
                {
                    "box": g.detection.box.as_list(),
                    "confidence": g.detection.confidence,
                    "gate": g.reason.value if g.reason else None,
                    "helmet": r.helmet.value if r else None,
                    "vest": r.vest.value if r else None,
                }
            )
        return rows


class NodePipeline:
    def __init__(
        self,
        cfg: dict[str, Any],
        detector: Detector,
        judge: PPEJudge,
        camera: CameraGeometry | None,
        camera_id: str,
        clock_start: datetime,
        types: set[EventType] | None = None,
        activity_override: Callable[[float, list[Detection]], list[Detection]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.detector = detector
        self.judge = judge
        self.camera = camera
        self.monitor = GeometryMonitor(camera, cfg) if camera else None
        self.gate = QualityGate(cfg)
        self.alerts = AlertStage(cfg, camera_id, clock_start)
        self.types = types
        self.activity_override = activity_override

    def process(self, frame: np.ndarray, t: float, frame_index: int) -> FrameResult:
        detections = self.detector.detect(frame, frame_index)
        gate = self.gate.judge(detections)
        passed = [g.detection for g in gate if g.passed]
        ppe = self.judge.judge(frame, passed) if passed else []
        active: list[Detection] = []
        facts: list[ZoneFact] = []
        if self.monitor is not None:
            active = self.monitor.activity.update(frame, t, detections)
            if self.activity_override is not None:
                active = self.activity_override(t, detections)
            facts = self.camera.evaluate(detections, active, self.cfg["geometry"])
        checks = checks_for(
            t, ppe, detections, facts, self.camera, self.cfg["geometry"], self.types
        )
        confirmations, outputs = self.alerts.step(t, checks, facts)
        return FrameResult(t, detections, gate, ppe, active, facts, checks, confirmations, outputs)
