"""Shared types passed between pipeline stages, and the event message sent to the hub.

Stages exchange these objects, never raw tuples or dicts. Only `Event` (with its
`Evidence`) leaves the node; its JSON form is specified in docs/event-message.md and
must stay in step with the hub and eval code (AGENTS.md rule 8).

There is no worker ID anywhere in these types, by design (D5, D10).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

import numpy as np

SCHEMA_VERSION = 1

# Camera IDs and file names end up in paths on the hub, so they are kept to a safe alphabet.
_SAFE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SAFE_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class SchemaError(ValueError):
    pass


class PPEState(StrEnum):
    """Tri-state PPE output (D8)."""

    WEARING = "wearing"
    NOT_WEARING = "not_wearing"
    CANT_TELL = "cant_tell"


class ZoneKind(StrEnum):
    RESTRICTED = "restricted"
    MACHINE_DANGER = "machine_danger"


class EventType(StrEnum):
    """The only violations the system reports (D1)."""

    NO_HELMET = "no_helmet"
    NO_VEST = "no_vest"
    IN_RESTRICTED_ZONE = "in_restricted_zone"
    IN_MACHINE_DANGER_ZONE = "in_machine_danger_zone"


class Severity(StrEnum):
    """Tiers sent with an event. The doc's third tier, trend, is computed on the hub
    dashboard from stored events and is never sent by a node."""

    URGENT = "urgent"
    STANDARD = "standard"


@dataclass(frozen=True, slots=True)
class Box:
    """Axis-aligned box in full-resolution frame pixels."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not (self.x2 > self.x1 and self.y2 > self.y1):
            raise SchemaError(f"box must have x2 > x1 and y2 > y1, got {self.as_list()}")
        if min(self.x1, self.y1) < 0:
            raise SchemaError(f"box must not have negative coordinates, got {self.as_list()}")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bottom centre: where a standing person touches the ground (doc 2.5)."""
        return ((self.x1 + self.x2) / 2, self.y2)

    def intersection(self, other: Box) -> Box | None:
        """The overlapping area, or None when the boxes only touch or do not meet."""
        x1, y1 = max(self.x1, other.x1), max(self.y1, other.y1)
        x2, y2 = min(self.x2, other.x2), min(self.y2, other.y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return Box(x1, y1, x2, y2)

    def iou(self, other: Box) -> float:
        overlap = self.intersection(other)
        if overlap is None:
            return 0.0
        return overlap.area / (self.area + other.area - overlap.area)

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @classmethod
    def from_list(cls, values: Any) -> Box:
        if not isinstance(values, list | tuple) or len(values) != 4:
            raise SchemaError(f"box must be a list of 4 numbers, got {values!r}")
        if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in values):
            raise SchemaError(f"box must be a list of 4 numbers, got {values!r}")
        return cls(*(float(v) for v in values))


@dataclass(frozen=True, slots=True)
class Detection:
    """One person or machine found by the detector in one frame."""

    frame_index: int
    label: str
    box: Box
    confidence: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise SchemaError(f"confidence must be in [0, 1], got {self.confidence}")

    @property
    def is_person(self) -> bool:
        return self.label == "person"


class GateReason(StrEnum):
    """Why the quality gate did not send a person to the PPE check this frame (doc 2.2)."""

    LOW_CONFIDENCE = "low_confidence"
    TOO_SMALL = "too_small"
    OCCLUDED = "occluded"
    HEAD_NOT_IN_VIEW = "head_not_in_view"
    # Clear enough to judge, but over the per-frame crop cap; judged in a later frame.
    DEFERRED = "deferred"


@dataclass(frozen=True, slots=True)
class GateResult:
    """The gate's decision on one person. `reason` is None when the person is sent to the
    PPE check. `occlusion` is the share of the box covered by people in front, kept for
    logging and the coverage metric whatever the decision."""

    detection: Detection
    occlusion: float
    reason: GateReason | None = None

    @property
    def passed(self) -> bool:
        return self.reason is None


@dataclass(frozen=True, slots=True, eq=False)
class Crop:
    """A padded person crop cut from the full-resolution frame (D7).

    `image` should be a view into the frame, not a copy, where the padding allows.
    `region` is the padded area in frame pixels, so PPE boxes found in the crop can be
    mapped back to the frame.
    """

    detection: Detection
    region: Box
    image: np.ndarray


@dataclass(frozen=True, slots=True)
class PPEResult:
    detection: Detection
    helmet: PPEState
    vest: PPEState


@dataclass(frozen=True, slots=True)
class ZoneFact:
    """A person is inside a restricted zone or inside the danger zone of an active machine.

    `zone` is the restricted zone's name, or the machine's label for a danger zone.
    `distance_m` is the ground distance to the machine, or None for restricted zones and
    for clips that use the image-space fallback.
    """

    detection: Detection
    kind: ZoneKind
    zone: str
    machine: Detection | None = None
    distance_m: float | None = None


@dataclass(frozen=True, slots=True)
class Check:
    """One judgement fed to the persistence vote (doc 2.4).

    `flagged` is True for a violation (not wearing, or inside a zone) and False for a
    clear result (wearing, or outside). Hidden and can't-tell results are not checks at
    all: they add no vote either way. `time` is in seconds on the node's clock.
    """

    event_type: EventType
    box: Box
    flagged: bool
    time: float


@dataclass(frozen=True, slots=True)
class Confirmation:
    """A violation the vote has confirmed, for the rules engine. No identity, only a place
    (D10). Times are in seconds on the node's clock, like `Check.time`."""

    event_type: EventType
    box: Box
    first_seen: float
    confirmed_at: float

    def __post_init__(self) -> None:
        if self.first_seen > self.confirmed_at:
            raise SchemaError("first_seen must not be after confirmed_at")


@dataclass(frozen=True, slots=True)
class Evidence:
    """File names of the highlighted photos and clip, relative to the event's folder.

    The event message names all four files. Photos are uploaded first and the clip
    follows once encoded (doc 2.7), so the hub must accept an event whose clip has not
    arrived yet.
    """

    first_photo: str
    clearest_photo: str
    last_photo: str
    clip: str

    def __post_init__(self) -> None:
        names = self.as_dict()
        for key, name in names.items():
            if not isinstance(name, str) or not _SAFE_FILE.match(name) or ".." in name:
                raise SchemaError(f"evidence.{key} must be a plain file name, got {name!r}")
        if len(set(names.values())) != len(names):
            raise SchemaError("evidence file names must be distinct")

    def as_dict(self) -> dict[str, str]:
        return {
            "first_photo": self.first_photo,
            "clearest_photo": self.clearest_photo,
            "last_photo": self.last_photo,
            "clip": self.clip,
        }


@dataclass(frozen=True, slots=True)
class Event:
    """One confirmed violation: the message a node sends to the hub."""

    event_id: str
    camera_id: str
    type: EventType
    severity: Severity
    first_seen: datetime
    confirmed_at: datetime
    last_seen: datetime
    box: Box
    evidence: Evidence
    zone: str | None = None
    schema_version: int = field(default=SCHEMA_VERSION)

    def __post_init__(self) -> None:
        if not _SAFE_ID.match(self.camera_id):
            raise SchemaError(f"camera_id must match {_SAFE_ID.pattern}, got {self.camera_id!r}")
        if not _SAFE_FILE.match(self.event_id) or ".." in self.event_id:
            raise SchemaError(f"event_id must be a plain name, got {self.event_id!r}")
        for name in ("first_seen", "confirmed_at", "last_seen"):
            if getattr(self, name).tzinfo is None:
                raise SchemaError(f"{name} must carry a time zone")
        if not self.first_seen <= self.confirmed_at <= self.last_seen:
            raise SchemaError("times must satisfy first_seen <= confirmed_at <= last_seen")
        if self.schema_version != SCHEMA_VERSION:
            raise SchemaError(
                f"schema_version {self.schema_version} not supported (expected {SCHEMA_VERSION})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "camera_id": self.camera_id,
            "type": self.type.value,
            "severity": self.severity.value,
            "zone": self.zone,
            "first_seen": self.first_seen.isoformat(timespec="milliseconds"),
            "confirmed_at": self.confirmed_at.isoformat(timespec="milliseconds"),
            "last_seen": self.last_seen.isoformat(timespec="milliseconds"),
            "box": self.box.as_list(),
            "evidence": self.evidence.as_dict(),
        }

    @classmethod
    def from_dict(cls, data: Any) -> Event:
        if not isinstance(data, dict):
            raise SchemaError("event message must be a JSON object")
        _require_exact_keys(data, _EVENT_KEYS, "event")
        evidence = data["evidence"]
        if not isinstance(evidence, dict):
            raise SchemaError("evidence must be a JSON object")
        _require_exact_keys(evidence, _EVIDENCE_KEYS, "evidence")
        zone = data["zone"]
        if zone is not None and (not isinstance(zone, str) or not zone):
            raise SchemaError(f"zone must be a non-empty string or null, got {zone!r}")
        return cls(
            schema_version=_expect(data, "schema_version", int),
            event_id=_expect(data, "event_id", str),
            camera_id=_expect(data, "camera_id", str),
            type=_enum(EventType, data["type"], "type"),
            severity=_enum(Severity, data["severity"], "severity"),
            zone=zone,
            first_seen=_time(data["first_seen"], "first_seen"),
            confirmed_at=_time(data["confirmed_at"], "confirmed_at"),
            last_seen=_time(data["last_seen"], "last_seen"),
            box=Box.from_list(data["box"]),
            evidence=Evidence(**evidence),
        )


_EVENT_KEYS = frozenset(
    {
        "schema_version",
        "event_id",
        "camera_id",
        "type",
        "severity",
        "zone",
        "first_seen",
        "confirmed_at",
        "last_seen",
        "box",
        "evidence",
    }
)
_EVIDENCE_KEYS = frozenset({"first_photo", "clearest_photo", "last_photo", "clip"})


def _require_exact_keys(data: dict[str, Any], expected: frozenset[str], where: str) -> None:
    missing = sorted(expected - data.keys())
    unknown = sorted(data.keys() - expected)
    if missing:
        raise SchemaError(f"{where}: missing keys {missing}")
    if unknown:
        raise SchemaError(f"{where}: unknown keys {unknown}")


def _expect(data: dict[str, Any], key: str, kind: type) -> Any:
    value = data[key]
    if not isinstance(value, kind) or isinstance(value, bool):
        raise SchemaError(f"{key} must be {kind.__name__}, got {value!r}")
    return value


def _enum(kind: type[StrEnum], value: Any, key: str) -> Any:
    try:
        return kind(value)
    except ValueError:
        allowed = [m.value for m in kind]
        raise SchemaError(f"{key} must be one of {allowed}, got {value!r}") from None


def _time(value: Any, key: str) -> datetime:
    if not isinstance(value, str):
        raise SchemaError(f"{key} must be an ISO 8601 string, got {value!r}")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise SchemaError(f"{key} must be an ISO 8601 string, got {value!r}") from None
    if parsed.tzinfo is None:
        raise SchemaError(f"{key} must carry a time zone, got {value!r}")
    return parsed
