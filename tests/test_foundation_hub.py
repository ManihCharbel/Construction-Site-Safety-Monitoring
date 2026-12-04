import importlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from site_server.app import create_app
from site_server.store import EventStore

ROOT = Path(__file__).resolve().parents[1]
JPEG = b"\xff\xd8\xff\xe0test-jpeg"
MP4 = b"\x00\x00\x00\x18ftypisom0000"


@pytest.fixture
def event_data():
    return json.loads((ROOT / "tests/fixtures/example_event.json").read_text())


def send(client, event, content=JPEG):
    return client.post(
        "/events",
        data={"event": json.dumps(event)},
        files=[
            ("photos", (event["evidence"][key], content, "image/jpeg"))
            for key in ("first_photo", "clearest_photo", "last_photo")
        ],
    )


def test_photos_first_clip_later_and_idempotent_after_restart(tmp_path, event_data):
    event_id = event_data["event_id"]
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        assert send(client, event_data).json()["created"] is True
        assert client.get(f"/events/{event_id}").json()["clip_pending"] is True
        assert "Video pending" in client.get(f"/events/{event_id}/view").text
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        assert send(client, event_data).json()["created"] is False
        response = client.put(
            f"/events/{event_id}/clip", files={"file": ("clip.mp4", MP4, "video/mp4")}
        )
        assert response.status_code == 200
        assert (
            client.put(f"/events/{event_id}/clip", files={"file": ("clip.mp4", MP4)}).status_code
            == 200
        )
        assert client.get(f"/events/{event_id}").json()["clip_pending"] is False
        assert client.get(f"/events/{event_id}/files/clip.mp4").content == MP4
        assert (
            client.get(f"/events/{event_id}/files/first.jpg").headers["content-type"]
            == "image/jpeg"
        )
        assert client.get(f"/events/{event_id}/files/event.json").status_code == 404


def test_conflicting_retries_do_not_change_an_event(tmp_path, event_data):
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        assert send(client, event_data).status_code == 200
        assert send(client, event_data, JPEG + b"changed").status_code == 409
        event_data["severity"] = "standard"
        assert send(client, event_data).status_code == 409


def test_invalid_schema_and_missing_photos_rejected(tmp_path, event_data):
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        event_data["evidence"]["first_photo"] = "../escape.jpg"
        assert send(client, event_data).status_code == 422
        assert (
            client.post(
                "/events", data={"event": "{}"}, files={"photos": ("first.jpg", JPEG)}
            ).status_code
            == 422
        )
        assert client.get("/events/absent").status_code == 404


def test_oversized_and_non_jpeg_uploads_rejected(tmp_path, event_data, monkeypatch):
    monkeypatch.setenv("SITE_SAFETY_MAX_FILE_BYTES", "20")
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        assert send(client, event_data, b"wrong").status_code == 422
        assert send(client, event_data, JPEG * 4).status_code == 413


def test_page_escapes_user_text(tmp_path, event_data):
    event_data["zone"] = '<script>alert("x")</script>'
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        assert send(client, event_data).status_code == 200
        html = client.get(f"/events/{event_data['event_id']}/view").text
        assert "<script>" not in html
        assert "&lt;script&gt;" in html


def test_officer_review_persists_and_history_filters(tmp_path, event_data):
    event_id = event_data["event_id"]
    other = {**event_data, "event_id": "cam2-other", "camera_id": "cam2"}
    path = f"/events/{event_id}"
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        assert send(client, event_data).status_code == 200
        assert send(client, other).status_code == 200
        assert "Awaiting review" in client.get(f"{path}/view").text
        rejected = client.post(
            f"{path}/review",
            data={"decision": "false_alarm"},
            headers={"Origin": "https://example.org"},
        )
        assert rejected.status_code == 403
        assert client.post(f"{path}/review", data={"decision": "invalid"}).status_code == 422
        review = client.post(
            f"{path}/review", data={"decision": "false_alarm"}, follow_redirects=False
        )
        assert review.status_code == 303
        assert review.headers["location"] == f"{path}/view"
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        assert send(client, event_data).json()["created"] is False
        assert "Review status: False alarm" in client.get(f"{path}/view").text
        params = {
            "camera": "cam1",
            "type": "no_helmet",
            "day": "2026-10-27",
            "status": "false_alarm",
        }
        response = client.get("/history", params=params)
        assert response.status_code == 200
        assert event_id in response.text and other["event_id"] not in response.text
        for key, value in (
            ("camera", "cam2"),
            ("type", "no_vest"),
            ("day", "2026-10-28"),
            ("status", "confirmed"),
        ):
            response = client.get("/history", params={**params, key: value})
            assert response.status_code == 200
            assert "No matching events" in response.text
        assert client.post(f"{path}/review", data={"decision": "confirmed"}).status_code == 200
        assert "Review status: Confirmed" in client.get(f"{path}/view").text


def test_only_the_officer_turns_an_alert_into_a_confirmed_violation(tmp_path, event_data):
    """Responsible ML, worst risk: a false alarm must never reach a worker as a confirmed
    violation without the officer's decision."""
    path = f"/events/{event_data['event_id']}"
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        assert send(client, {**event_data, "status": "confirmed"}).status_code == 422
        assert send(client, event_data).status_code == 200
        assert "Awaiting review" in client.get(f"{path}/view").text
        assert client.get(f"{path}/review").status_code == 405  # a link tap cannot review
        assert EventStore(tmp_path).review_status(event_data["event_id"]) == "new"
        assert client.post(f"{path}/review", data={"decision": "false_alarm"}).status_code == 200
        assert send(client, event_data).json()["created"] is False
        assert "Review status: False alarm" in client.get(f"{path}/view").text


def test_dashboard_groups_alerts_and_keeps_demo_out_of_trend(tmp_path, event_data, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 10, 27, 11, tzinfo=UTC)

    monkeypatch.setattr(importlib.import_module("site_server.app"), "datetime", Clock)
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        for event_id, camera, kind, confirmed in (
            ("today-1", "cam1", "no_helmet", "2026-10-27T10:00:00+00:00"),
            ("today-2", "cam1", "no_helmet", "2026-10-27T10:59:00+00:00"),
            ("yesterday", "cam2", "no_vest", "2026-10-26T10:00:00+00:00"),
            ("later-yesterday", "cam3", "no_vest", "2026-10-26T12:00:00+00:00"),
            ("demo-today", "demo-cam1", "no_helmet", "2026-10-27T10:30:00+00:00"),
        ):
            event = {
                **event_data,
                "event_id": event_id,
                "camera_id": camera,
                "type": kind,
                "first_seen": confirmed,
                "confirmed_at": confirmed,
                "last_seen": confirmed,
            }
            assert send(client, event).status_code == 200
        response = client.get("/dashboard")
        assert response.status_code == 200
        assert "Higher. 2 on 2026-10-27 so far and 1 on 2026-10-26" in response.text
        assert "<td>cam1</td><td>No Helmet</td><td>2</td>" in response.text
        assert "<td>cam2</td><td>No Vest</td><td>1</td>" in response.text
        alerts, demo = response.text.split("<h2>Demonstration alerts</h2>")
        assert "demo-cam1" not in alerts and "demo-cam1" in demo
        assert "cam3" not in alerts
        assert "Node status unavailable" in response.text


def test_demo_page_cannot_be_mistaken_for_ppe_inference(tmp_path, event_data):
    event_data["camera_id"] = "demo-cam1"
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        assert send(client, event_data).status_code == 200
        html = client.get(f"/events/{event_data['event_id']}/view").text
        assert "DEMO ONLY" in html and "PPE not evaluated" in html
        assert "URGENT" not in html


def test_existing_hub_protocol_is_accepted(tmp_path, event_data):
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        files = {
            role: (event_data["evidence"][role], JPEG, "image/jpeg")
            for role in ("first_photo", "clearest_photo", "last_photo")
        }
        response = client.post("/events", data={"event": json.dumps(event_data)}, files=files)
        assert response.json()["status"] == "created"
        event_id = event_data["event_id"]
        response = client.post(f"/events/{event_id}/clip", files={"clip": ("clip.mp4", MP4)})
        assert response.status_code == 200
        response = client.get(f"/events/{event_id}", headers={"Accept": "text/html"})
        assert response.headers["content-type"].startswith("text/html")
        assert "<video" in response.text
        assert client.get(f"/events/{event_id}/metadata").json()["clip_pending"] is False


def test_mixed_photo_protocols_are_rejected(tmp_path, event_data):
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        files = [
            ("photos", (name, JPEG))
            for role, name in event_data["evidence"].items()
            if role != "clip"
        ]
        files.append(("first_photo", ("first.jpg", JPEG)))
        assert (
            client.post("/events", data={"event": json.dumps(event_data)}, files=files).status_code
            == 422
        )


@pytest.mark.parametrize("literal", ["Infinity", "1e400"])
def test_non_finite_event_coordinates_cannot_poison_store(tmp_path, event_data, literal):
    raw = json.dumps(event_data).replace("488.0", literal)
    files = [
        ("photos", (event_data["evidence"][role], JPEG))
        for role in ("first_photo", "clearest_photo", "last_photo")
    ]
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        assert client.post("/events", data={"event": raw}, files=files).status_code == 422
        assert client.get(f"/events/{event_data['event_id']}/metadata").status_code == 404
