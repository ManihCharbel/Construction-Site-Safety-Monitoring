"""Rules engine: confirmed violations become events (doc 2.6).

The vote keeps confirming a violation for as long as it goes on. The rules engine turns that
stream into alerts:

- a confirmation of a type at a place with no open event there opens a new event (an alert);
- further confirmations at that place are merged into the open event, which follows the
  worker's latest box, so a violation that goes on raises one alert, not one per check;
- an open event that is still being confirmed `escalate_after_seconds` after its alert is
  escalated once;
- an open event not confirmed for `cooldown_seconds` closes; only then can the same type at
  that place alert again.

"Place" is box overlap at the vote's `same_place_iou`, the same notion of place as the vote
(D10), or a box whose centre moved at most `same_place_max_move` of the open event's box height
since its last confirmation, so a worker walking between checks keeps one alert. There is no
worker ID. Times are seconds on the node's clock.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from edge_camera.schema import Box, Confirmation, Event, EventType, Evidence, Severity

EVIDENCE = Evidence("first.jpg", "clearest.jpg", "last.jpg", "clip.mp4")


@dataclass(slots=True)
class OpenEvent:
    event: Event
    box: Box
    first_seen: float
    confirmed_at: float
    last_seen: float
    escalated: bool = False


@dataclass(frozen=True, slots=True)
class RuleOutput:
    """What one confirmation produced: a new event, an escalation of an open one, or a
    merge (neither)."""

    kind: str  # "new", "escalation" or "merge"
    event: Event
    escalated: bool


def moved(before: Box, after: Box) -> float:
    """How far the box centre moved, in heights of the earlier box."""
    dx = (after.x1 + after.x2 - before.x1 - before.x2) / 2
    dy = (after.y1 + after.y2 - before.y1 - before.y2) / 2
    return (dx * dx + dy * dy) ** 0.5 / max(before.height, 1e-6)


class RulesEngine:
    def __init__(self, cfg: dict[str, Any], camera_id: str, clock_start: datetime) -> None:
        rules = cfg["rules"]
        self.cooldown = rules["cooldown_seconds"]
        self.escalate_after = rules["escalate_after_seconds"]
        self.severity = {EventType(k): Severity(v) for k, v in rules["severity"].items()}
        self.same_place_iou = cfg["vote"]["same_place_iou"]
        self.max_move = rules["same_place_max_move"]
        self.camera_id = camera_id
        self.clock_start = clock_start
        self.open: list[OpenEvent] = []
        self.count = 0

    def _time(self, seconds: float) -> datetime:
        return self.clock_start + timedelta(seconds=seconds)

    def expire(self, now: float) -> None:
        """Close events not confirmed within the cooldown."""
        self.open = [o for o in self.open if now - o.last_seen <= self.cooldown]

    def same_place(self, open_box: Box, box: Box) -> bool:
        return open_box.iou(box) >= self.same_place_iou or moved(open_box, box) <= self.max_move

    def add(self, confirmation: Confirmation, zone: str | None = None) -> RuleOutput:
        now = confirmation.confirmed_at
        self.expire(now)
        box = confirmation.box
        same_type = [o for o in self.open if o.event.type == confirmation.event_type]
        place = min(
            (o for o in same_type if self.same_place(o.box, box)),
            key=lambda o: (-o.box.iou(box), moved(o.box, box)),
            default=None,
        )
        if place is None:
            self.count += 1
            event = Event(
                event_id=f"{self.camera_id}-{self._time(now):%Y%m%d-%H%M%S}-{self.count:04d}",
                camera_id=self.camera_id,
                type=confirmation.event_type,
                severity=self.severity[confirmation.event_type],
                first_seen=self._time(confirmation.first_seen),
                confirmed_at=self._time(now),
                last_seen=self._time(now),
                box=confirmation.box,
                evidence=EVIDENCE,
                zone=zone,
            )
            self.open.append(OpenEvent(event, confirmation.box, confirmation.first_seen, now, now))
            return RuleOutput("new", event, False)
        place.box = confirmation.box
        place.last_seen = now
        if not place.escalated and now - place.confirmed_at >= self.escalate_after:
            place.escalated = True
            return RuleOutput("escalation", place.event, True)
        return RuleOutput("merge", place.event, place.escalated)
