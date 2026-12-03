import json
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

from edge_camera.heartbeat import Heartbeat
from edge_camera.schema import Event
from site_server.app import create_app
from site_server.store import EventStore

ROOT = Path(__file__).resolve().parents[1]
JPEG = b"\xff\xd8\xff\xe0test-jpeg"


def recent_event(minutes_ago: float = 1) -> Event:
    data = json.loads((ROOT / "tests/fixtures/example_event.json").read_text())
    confirmed = datetime.now(UTC) - timedelta(minutes=minutes_ago)
    data["first_seen"] = (confirmed - timedelta(seconds=2)).isoformat()
    data["confirmed_at"] = confirmed.isoformat()
    data["last_seen"] = (confirmed + timedelta(seconds=2)).isoformat()
    return Event.from_dict(data)


def save(root: Path, event: Event) -> None:
    ev = event.evidence
    EventStore(root).save(
        event, {n: JPEG for n in (ev.first_photo, ev.clearest_photo, ev.last_photo)}
    )


def test_site_page_is_served(tmp_path):
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        r = client.get("/site")
    assert r.status_code == 200
    assert "Site Safety Dashboard" in r.text


def test_site_data_lists_recent_events_with_review_state(tmp_path):
    event = recent_event()
    save(tmp_path, event)
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        data = client.get("/api/site").json()
        assert [e["id"] for e in data["events"]] == [event.event_id]
        item = data["events"][0]
        assert item["status"] == "new"
        assert item["notified"] is False
        assert item["clip_ready"] is False
        assert item["photos"]["first"].endswith(event.evidence.first_photo)
        assert client.get(item["photos"]["clearest"]).status_code == 200

        client.post(f"/events/{event.event_id}/review", data={"decision": "false_alarm"})
        assert client.get("/api/site").json()["events"][0]["status"] == "false_alarm"


def test_site_data_leaves_out_events_older_than_the_window(tmp_path):
    save(tmp_path, recent_event(minutes_ago=60 * 24 * 10))
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        assert client.get("/api/site?days=7").json()["events"] == []


def test_heartbeat_marks_camera_online_then_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("SITE_SAFETY_CAMERA_OFFLINE_SECONDS", "60")
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        r = client.post("/api/cameras/cam1/heartbeat", json={"fps": 4.9, "temp_c": 57.5})
        assert r.status_code == 200
        cam = client.get("/api/site").json()["cameras"][0]
        assert cam["id"] == "cam1" and cam["online"] is True and cam["fps"] == 4.9

        old = datetime.now(UTC) - timedelta(minutes=5)
        EventStore(tmp_path).heartbeat("cam1", old, 4.9, 57.5, "video")
        assert client.get("/api/site").json()["cameras"][0]["online"] is False


def test_heartbeat_rejects_unsafe_camera_ids(tmp_path):
    with TestClient(create_app(tmp_path, notifications=False)) as client:
        assert client.post("/api/cameras/Bad%20Id/heartbeat", json={}).status_code == 422


def test_node_heartbeat_reports_frame_rate_to_the_hub():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, json.loads(body)))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        progress = {"frames": 0}
        beat = Heartbeat(
            f"http://127.0.0.1:{server.server_port}", "cam1", "video", 0.2, progress
        ).start()
        progress["frames"] = 10
        deadline = datetime.now() + timedelta(seconds=3)
        while len(received) < 2 and datetime.now() < deadline:
            threading.Event().wait(0.05)
        beat.close()
    finally:
        server.shutdown()
    assert received[0][0] == "/api/cameras/cam1/heartbeat"
    assert received[0][1]["source"] == "video"
    assert any(body["fps"] and body["fps"] > 0 for _, body in received[1:])


def test_hub_down_does_not_stop_the_heartbeat():
    beat = Heartbeat("http://127.0.0.1:9", "cam1", "video", 0.05, {"frames": 0}).start()
    threading.Event().wait(0.2)
    beat.close()
    assert not beat._thread.is_alive()
