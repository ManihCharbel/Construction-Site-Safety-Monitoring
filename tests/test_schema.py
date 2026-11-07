import copy
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from edge_camera.schema import (
    Box,
    Confirmation,
    Crop,
    Detection,
    Event,
    EventType,
    Evidence,
    PPEResult,
    PPEState,
    SchemaError,
    Severity,
    ZoneFact,
    ZoneKind,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "tests" / "fixtures" / "example_event.json"
MESSAGE_DOC = ROOT / "docs" / "event-message.md"


def example() -> dict:
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_example_event_round_trips_through_json():
    data = example()
    event = Event.from_dict(data)
    assert event.type is EventType.NO_HELMET
    assert event.severity is Severity.URGENT
    again = Event.from_dict(json.loads(json.dumps(event.to_dict())))
    assert again == event
    assert again.to_dict() == data


def test_doc_example_matches_fixture():
    # The JSON block in docs/event-message.md is what the hub and eval authors read.
    blocks = re.findall(r"```json\n(.*?)```", MESSAGE_DOC.read_text(encoding="utf-8"), re.S)
    assert blocks, "docs/event-message.md has no json example"
    assert json.loads(blocks[0]) == example()


@pytest.mark.parametrize(
    "key, value, match",
    [
        ("type", "no_gloves", "type must be one of"),
        ("severity", "trend", "severity must be one of"),
        ("camera_id", "../cam1", "camera_id"),
        ("event_id", "a/b", "event_id"),
        ("first_seen", "2026-10-27T10:42:07", "time zone"),
        ("first_seen", "yesterday", "ISO 8601"),
        ("box", [488.0, 180.0, 412.0, 390.0], "x2 > x1"),
        ("box", [1, 2, 3], "4 numbers"),
        ("schema_version", 2, "schema_version"),
        ("zone", "", "zone"),
    ],
)
def test_bad_values_are_rejected(key, value, match):
    data = example()
    data[key] = value
    with pytest.raises(SchemaError, match=match):
        Event.from_dict(data)


def test_unknown_and_missing_keys_are_rejected():
    data = example()
    data["worker_id"] = 7
    with pytest.raises(SchemaError, match="unknown keys"):
        Event.from_dict(data)
    data = example()
    del data["severity"]
    with pytest.raises(SchemaError, match="missing keys"):
        Event.from_dict(data)


def test_evidence_names_cannot_escape_the_event_folder():
    data = example()
    data["evidence"]["clip"] = "../../etc/passwd"
    with pytest.raises(SchemaError, match="plain file name"):
        Event.from_dict(data)
    data = example()
    data["evidence"]["last_photo"] = "first.jpg"
    with pytest.raises(SchemaError, match="distinct"):
        Event.from_dict(data)


def test_times_must_be_in_order():
    data = example()
    data["confirmed_at"], data["first_seen"] = data["first_seen"], data["confirmed_at"]
    with pytest.raises(SchemaError, match="first_seen <= confirmed_at"):
        Event.from_dict(data)


def test_event_has_no_field_that_identifies_a_worker():
    # D5, D10: the officer identifies the worker from the photos; the message never does.
    keys = set(example()) | set(example()["evidence"])
    assert not any(k in keys for k in ("worker_id", "track_id", "person_id", "face", "name"))


def test_box_foot_point_is_bottom_centre():
    box = Box(100, 50, 140, 250)
    assert box.width == 40
    assert box.height == 200
    assert box.foot_point == (120, 250)


def test_pipeline_types_chain_from_one_detection():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    person = Detection(frame_index=12, label="person", box=Box(412, 180, 488, 390), confidence=0.87)
    machine = Detection(12, "excavator", Box(100, 150, 380, 420), 0.92)
    region = Box(400, 150, 500, 420)
    crop = Crop(person, region, frame[150:420, 400:500])
    assert np.shares_memory(crop.image, frame)
    ppe = PPEResult(person, helmet=PPEState.NOT_WEARING, vest=PPEState.CANT_TELL)
    fact = ZoneFact(person, ZoneKind.MACHINE_DANGER, "excavator", machine=machine, distance_m=4.0)
    assert person.is_person and not machine.is_person
    assert ppe.helmet == "not_wearing"
    assert fact.machine is machine


def test_detection_confidence_must_be_a_probability():
    with pytest.raises(SchemaError, match="confidence"):
        Detection(0, "person", Box(0, 0, 1, 1), 1.5)


def test_event_built_in_code_serialises():
    t0 = datetime(2026, 10, 27, 10, 42, 7, tzinfo=UTC)
    event = Event(
        event_id="cam2-20261027-104207-001",
        camera_id="cam2",
        type=EventType.IN_MACHINE_DANGER_ZONE,
        severity=Severity.URGENT,
        first_seen=t0,
        confirmed_at=t0 + timedelta(seconds=2),
        last_seen=t0 + timedelta(seconds=5),
        box=Box(10, 20, 50, 200),
        evidence=Evidence("first.jpg", "clearest.jpg", "last.jpg", "clip.mp4"),
        zone="excavator",
    )
    data = event.to_dict()
    assert data["type"] == "in_machine_danger_zone"
    assert data["first_seen"] == "2026-10-27T10:42:07.000+00:00"
    assert Event.from_dict(copy.deepcopy(data)) == event


def test_box_area_intersection_and_iou():
    a = Box(0, 0, 10, 10)
    b = Box(5, 5, 15, 15)
    assert a.area == 100
    assert a.intersection(b) == Box(5, 5, 10, 10)
    assert a.iou(b) == pytest.approx(25 / 175)
    assert a.iou(a) == 1.0


def test_boxes_that_only_touch_do_not_intersect():
    a = Box(0, 0, 10, 10)
    assert a.intersection(Box(10, 0, 20, 10)) is None
    assert a.iou(Box(20, 20, 30, 30)) == 0.0


def test_confirmation_times_must_be_in_order():
    Confirmation(EventType.NO_HELMET, Box(0, 0, 10, 10), first_seen=1.0, confirmed_at=1.0)
    with pytest.raises(SchemaError):
        Confirmation(EventType.NO_HELMET, Box(0, 0, 10, 10), first_seen=2.0, confirmed_at=1.0)
