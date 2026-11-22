"""Match a system's alerts to the truth episodes of one clip (eval/docs/PROTOCOL.md, Section 5).

An alert is a hit, a duplicate, neutral (it found an optional episode), a false alarm, or
unscored (outside every scored shot). False alarms get a cause for the error analysis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from edge_camera.schema import Box
from eval.truth import ClipTruth, Episode, centre_in, same_place, views_for

HIT, DUPLICATE, NEUTRAL, FALSE_ALARM, UNSCORED, UPDATE_HIT = (
    "hit",
    "duplicate",
    "neutral",
    "false_alarm",
    "unscored",
    "update_hit",
)
UPDATE_KINDS = ("merge", "escalation")


@dataclass(frozen=True, slots=True)
class Alert:
    """One event a system raised, in seconds from the clip start."""

    system: str
    clip: str
    type: str
    confirmed: float
    box: Box
    first_seen: float | None = None
    event_id: str = ""
    # `new` notifies the officer; `merge` and `escalation` are confirmations the rules engine
    # added to an open event at the same place (protocol v1.3): they can hit an episode, since
    # the officer already has an event for that place, but never count as alarms.
    kind: str = "new"


@dataclass(slots=True)
class AlertOutcome:
    alert: Alert
    outcome: str
    episode: str | None = None
    cause: str | None = None
    view: str | None = None  # view of the scored shot the alert fell in


@dataclass(slots=True)
class ClipMatch:
    clip: str
    outcomes: list[AlertOutcome] = field(default_factory=list)
    hits: dict[str, Alert] = field(default_factory=dict)  # episode id -> first hit

    def count(
        self, outcome: str, types: set[str] | None = None, views: set[str] | None = None
    ) -> int:
        return sum(
            o.outcome == outcome
            and (types is None or o.alert.type in types)
            and (views is None or o.view in views)
            for o in self.outcomes
        )


def match_clip(
    alerts: list[Alert],
    episodes: list[Episode],
    truth: ClipTruth,
    protocol: dict[str, Any],
) -> ClipMatch:
    cfg = protocol["matching"]
    min_shot = protocol["shots"]["min_scored_seconds"]
    result = ClipMatch(truth.clip)
    for alert in sorted(alerts, key=lambda a: (a.confirmed, a.event_id)):
        update = alert.kind in UPDATE_KINDS
        shot = truth.shot_at(alert.confirmed, min_shot, views_for(alert.type))
        if shot is None:
            if not update:
                result.outcomes.append(AlertOutcome(alert, UNSCORED))
            continue
        candidates = []
        for e in episodes:
            if e.type != alert.type or e.shot != shot.id:
                continue
            if (
                not e.start - cfg["before_seconds"]
                <= alert.confirmed
                <= e.end + cfg["after_seconds"]
            ):
                continue
            box = e.box_near(alert.confirmed)
            if same_place(alert.box, box, cfg["min_iou"]):
                candidates.append((alert.box.iou(box), e))
        if update:
            fresh = [e for _, e in sorted(candidates, key=lambda c: (-c[0], c[1].id))]
            fresh = [e for e in fresh if e.required and e.id not in result.hits]
            if fresh:
                result.hits[fresh[0].id] = alert
                result.outcomes.append(AlertOutcome(alert, UPDATE_HIT, fresh[0].id, view=shot.view))
            continue
        if not candidates:
            result.outcomes.append(
                AlertOutcome(
                    alert, FALSE_ALARM, cause=_cause(alert, truth, episodes, cfg), view=shot.view
                )
            )
            continue
        candidates.sort(key=lambda c: (-c[0], c[1].id))
        fresh = [e for _, e in candidates if e.required and e.id not in result.hits]
        taken = [e for _, e in candidates if e.required and e.id in result.hits]
        optional = [e for _, e in candidates if not e.required]
        if fresh:
            result.hits[fresh[0].id] = alert
            result.outcomes.append(AlertOutcome(alert, HIT, fresh[0].id, view=shot.view))
        elif taken:
            result.outcomes.append(AlertOutcome(alert, DUPLICATE, taken[0].id, view=shot.view))
        else:
            result.outcomes.append(AlertOutcome(alert, NEUTRAL, optional[0].id, view=shot.view))
    return result


def _cause(alert: Alert, truth: ClipTruth, episodes: list[Episode], cfg: dict[str, Any]) -> str:
    """Why a false alarm happened, from the truth sample nearest in time in the same shot."""
    same_shot = [
        s
        for s in truth.samples
        if truth.shots[s.shot].start <= alert.confirmed <= truth.shots[s.shot].end
    ]
    if not same_shot:
        return "no_person"
    sample = min(same_shot, key=lambda s: abs(s.t - alert.confirmed))
    people = [
        p
        for p in sample.people
        if alert.box.iou(p.box) >= cfg["no_person_iou"]
        or centre_in(alert.box, p.box)
        or centre_in(p.box, alert.box)
    ]
    if not people:
        return "no_person"
    person = max(people, key=lambda p: alert.box.iou(p.box))
    own = [e for e in episodes if e.type == alert.type and e.token == person.token]
    if any(e.start - 30 <= alert.confirmed <= e.end + 30 for e in own):
        return "late_or_early"
    if alert.type in ("no_helmet", "no_vest"):
        state = person.helmet if alert.type == "no_helmet" else person.vest
        if state == "wearing":
            return "compliant"
        if state == "cant_tell" or not person.judgeable:
            return "unjudgeable"
        return "late_or_early"
    if person.operator:
        return "operator"
    return "compliant"


def load_alerts(path: Path, system: str | None = None) -> list[Alert]:
    """Alerts from a JSONL file written by eval/run_system.py."""
    alerts = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        alerts.append(
            Alert(
                system=system or r["system"],
                clip=r["clip"],
                type=r["type"],
                confirmed=float(r["confirmed_s"]),
                box=Box.from_list(r["box"]),
                first_seen=r.get("first_seen_s"),
                event_id=r.get("event_id", ""),
                kind=r.get("kind", "new"),
            )
        )
    return alerts
