import copy
import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event as ThreadEvent
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest
import uvicorn
from fastapi.testclient import TestClient

from edge_camera.config import load_config
from edge_camera.delivery import DeliveryWorker
from edge_camera.event_evidence import EventEvidence, Sample, clip_samples
from edge_camera.node import main, run_source
from edge_camera.pipeline import NodePipeline
from edge_camera.schema import Box, Detection, Event, PPEResult, PPEState
from edge_camera.uploader import UploadQueue, multipart
from site_server.app import create_app
from site_server.notify import publish_pending
from site_server.store import EventStore

START = datetime(2026, 1, 1, tzinfo=UTC)
WORKER = Box(40, 20, 110, 170)


class Capture:
    def __init__(self, count=25, failure=None):
        self.count, self.index, self.released = count, 0, False
        self.failure = failure

    def read(self):
        if self.index == self.count:
            if self.failure:
                raise self.failure
            return False, None
        self.index += 1
        return True, np.full((200, 200, 3), self.index, dtype=np.uint8)

    def release(self):
        self.released = True


class Detector:
    def detect(self, frame, index):
        return [Detection(index, "person", WORKER, 0.95)]


class Judge:
    def __init__(self, helmet=PPEState.NOT_WEARING, vest=PPEState.WEARING):
        self.helmet, self.vest = helmet, vest

    def judge(self, frame, people):
        return [PPEResult(p, self.helmet, self.vest) for p in people]


@pytest.fixture
def cfg():
    return copy.deepcopy(load_config("configs/default.yaml"))


def pipeline(cfg, judge=None):
    return NodePipeline(cfg, Detector(), judge or Judge(), None, "cam1", START)


def test_profile_reports_capture_cadence_and_final_encoder_state(tmp_path, cfg):
    summary = run_source(Capture(), pipeline(cfg), cfg, tmp_path, source_fps=10, profile=True)
    samples = [json.loads(row) for row in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert samples[0]["phase"] == "capture" and samples[0]["interval_fps"] > 0
    assert samples[-1]["phase"] == "drained"
    assert samples[-1]["queued_clips"] == 0
    assert samples[-1]["processed_frames"] == summary["processed_frames"]
    assert "cgroup_peak_mb" in samples[-1]


def test_slow_encoder_backpressures_completed_jobs_without_dropping_evidence(
    tmp_path, cfg, monkeypatch
):
    cfg["node"]["max_queued_clips"] = 2
    evidence = EventEvidence(cfg, START, tmp_path)
    release, waiting = ThreadEvent(), ThreadEvent()

    def encode(pending):
        if pending == "first":
            assert release.wait(5)
        return pending

    monkeypatch.setattr(evidence, "_write", encode)
    monkeypatch.setattr("edge_camera.event_evidence.log.warning", lambda *_: waiting.set())
    try:
        with ThreadPoolExecutor(max_workers=1) as capture:
            evidence._submit("first")
            evidence._submit("second")
            next_clip = capture.submit(evidence._submit, "third")
            try:
                assert waiting.wait(4)
                assert len(evidence.jobs) == 2 and not next_clip.done()
            finally:
                release.set()
            next_clip.result(timeout=4)
    finally:
        release.set()
        evidence.close()
    assert evidence.encoder_waits == 1
    assert evidence.written == ["first", "second", "third"]


def test_confirmed_ppe_creates_evidence_and_survives_offline_hub(tmp_path, cfg, monkeypatch):
    queue = UploadQueue(tmp_path / "queue", "http://offline.invalid")
    monkeypatch.setattr(queue, "_send", lambda *_a: (_ for _ in ()).throw(OSError("offline")))
    delivery = DeliveryWorker(queue, 0.01)
    capture = Capture()
    out = tmp_path / "run"
    summary = run_source(capture, pipeline(cfg), cfg, out, source_fps=10, delivery=delivery)
    assert capture.released
    assert summary["ppe_evaluated"] is True
    assert len(summary["events"]) == summary["uploads_pending"] == 1
    [folder] = [p for p in out.iterdir() if p.is_dir()]
    event = Event.from_dict(json.loads((folder / "event.json").read_text()))
    assert event.type.value == "no_helmet"
    assert event.last_seen > event.confirmed_at
    assert all((folder / name).stat().st_size > 0 for name in event.evidence.as_dict().values())
    records = [json.loads(line) for line in (out / "judgements.jsonl").read_text().splitlines()]
    assert records[0]["people"][0]["helmet"] == "not_wearing"

    # Restart only the uploader, reconnect to the real hub API, and deliver immutable evidence.
    restored = UploadQueue(queue.root, "http://pi.test:8000")
    with TestClient(create_app(tmp_path / "hub", notifications=False)) as client:

        def send(method, path, fields, files):
            body, kind = multipart(fields, files)
            response = client.request(method, path, content=body, headers={"Content-Type": kind})
            if response.status_code >= 400:
                raise HTTPError(path, response.status_code, response.text, {}, None)

        monkeypatch.setattr(restored, "_send", send)
        assert restored.drain() == []
        assert not list(queue.root.glob("*.json"))
        metadata = client.get(f"/events/{event.event_id}").json()
        assert metadata["clip_pending"] is False
        page = client.get(f"/events/{event.event_id}/view")
        assert page.status_code == 200 and "<video" in page.text
        assert page.text.count("<img") == 3
        clip = client.get(f"/events/{event.event_id}/files/clip.mp4")
        assert clip.status_code == 200 and clip.headers["content-type"] == "video/mp4"

        messages = []

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                pass

            def read(self):
                return b"ok"

        def notify(request, timeout):
            messages.append(json.loads(request.data))
            return Response()

        monkeypatch.setattr("site_server.notify.urlopen", notify)
        store = EventStore(tmp_path / "hub")
        publish_pending(store, "http://ntfy.test", "site-alerts", "http://pi.test:8000")
        publish_pending(store, "http://ntfy.test", "site-alerts", "http://pi.test:8000")
        assert len(messages) == 1
        assert messages[0]["click"] == f"http://pi.test:8000/events/{event.event_id}/view"
        assert messages[0]["attach"].endswith("/files/first.jpg")
        assert messages[0]["priority"] == 5


@pytest.mark.parametrize("state", [PPEState.WEARING, PPEState.CANT_TELL])
def test_compliant_or_unknown_workers_never_alert(tmp_path, cfg, state):
    result = run_source(Capture(), pipeline(cfg, Judge(state, state)), cfg, tmp_path, source_fps=10)
    assert result["events"] == []
    assert list(tmp_path.glob("*/event.json")) == []


def test_vest_has_standard_severity_and_no_duplicate_event(tmp_path, cfg):
    result = run_source(
        Capture(50),
        pipeline(cfg, Judge(PPEState.WEARING, PPEState.NOT_WEARING)),
        cfg,
        tmp_path,
        source_fps=10,
    )
    assert len(result["events"]) == 1
    [path] = tmp_path.glob("*/event.json")
    event = json.loads(path.read_text())
    assert (event["type"], event["severity"]) == ("no_vest", "standard")


def test_live_camera_disconnect_is_not_reported_as_a_safe_eof(tmp_path, cfg):
    capture = Capture(1)
    with pytest.raises(OSError, match="camera stopped"):
        run_source(capture, pipeline(cfg), cfg, tmp_path, live=True)
    assert capture.released


def test_ctrl_c_finishes_confirmed_evidence_before_stopping(tmp_path, cfg):
    capture = Capture(10, KeyboardInterrupt())
    result = run_source(capture, pipeline(cfg), cfg, tmp_path, source_fps=10)
    assert result["interrupted"] and capture.released and len(result["events"]) == 1


def test_failed_preflight_releases_camera(tmp_path, cfg, monkeypatch):
    capture = Capture()

    def missing():
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr("edge_camera.node.ffmpeg_binary", missing)
    with pytest.raises(FileNotFoundError):
        run_source(capture, pipeline(cfg), cfg, tmp_path, source_fps=10)
    assert capture.released


def test_camera_cleanup_error_still_finishes_evidence(tmp_path, cfg):
    class FailedCleanup(Capture):
        def release(self):
            raise OSError("device disconnected during cleanup")

    with pytest.raises(OSError, match="cleanup"):
        run_source(FailedCleanup(), pipeline(cfg), cfg, tmp_path, source_fps=10)
    [path] = tmp_path.glob("*/event.json")
    assert (path.parent / "clip.mp4").stat().st_size > 0


def test_timed_evidence_preserves_slow_capture_duration():
    a = np.zeros((10, 10, 3), np.uint8)
    b = np.ones_like(a)
    frames, boxes = clip_samples([Sample(0, a), Sample(1, b, WORKER)], 5)
    assert len(frames) == 6
    assert frames[0] is a and frames[-1] is b
    assert boxes[0] is None and boxes[-1] == WORKER


@pytest.mark.parametrize("start", [[], ["--start-at", ""]])
def test_recorded_upload_requires_actual_capture_timestamp(tmp_path, capsys, start):
    with pytest.raises(SystemExit):
        main(["--video", "test.mp4", "--output", str(tmp_path), "--hub-url", "http://hub", *start])
    assert "recorded uploads require --start-at" in capsys.readouterr().err


def test_pending_evidence_is_bounded_without_stopping_the_node(tmp_path, cfg):
    cfg["node"]["max_pending_events"] = 1
    capture = Capture()
    summary = run_source(
        capture,
        pipeline(cfg, Judge(PPEState.NOT_WEARING, PPEState.NOT_WEARING)),
        cfg,
        tmp_path,
        source_fps=10,
    )
    assert capture.index == capture.count  # the node kept reading to the end of the source
    assert len(summary["events"]) == len(summary["evidence_dropped"]) == 1
    assert len(list(tmp_path.glob("*/event.json"))) == 1


def test_failed_encode_still_writes_every_pending_event_on_close(tmp_path, cfg, monkeypatch):
    evidence = EventEvidence(cfg, START, tmp_path)

    def fail(pending):
        raise OSError("disk full")

    monkeypatch.setattr(evidence, "_write", fail)
    evidence._submit("broken")
    evidence.jobs[0].exception(timeout=5)
    written = []
    monkeypatch.setattr(evidence, "_write", lambda pending: written.append(pending) or pending)
    evidence.pending = {"a": "first", "b": "second"}
    with pytest.raises(OSError, match="disk full"):
        evidence.close()
    assert written == ["first", "second"]
    assert evidence.written == ["first", "second"]


def test_close_does_not_resubmit_an_event_interrupted_after_submission(tmp_path, cfg, monkeypatch):
    evidence = EventEvidence(cfg, START, tmp_path)
    written = []
    monkeypatch.setattr(evidence, "_write", lambda pending: written.append(pending) or pending)
    pending = ["already submitted"]
    evidence._submit(pending)  # SIGTERM arrives here, before step() removes the entry.
    evidence.pending = {"a": pending}
    evidence.close()
    assert written == [pending]


def test_real_http_node_to_hub_and_local_notification(tmp_path, cfg):
    """Real sockets and multipart HTTP; the notification receiver stays on loopback."""
    messages = []

    class Notification(BaseHTTPRequestHandler):
        def do_POST(self):
            messages.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_args):
            pass

    notify = ThreadingHTTPServer(("127.0.0.1", 0), Notification)
    notify_thread = Thread(target=notify.serve_forever, daemon=True)
    notify_thread.start()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    hub_dir = tmp_path / "hub"
    server = uvicorn.Server(
        uvicorn.Config(create_app(hub_dir, notifications=False), log_level="error")
    )
    hub_thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    hub_thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.started
        queue = UploadQueue(tmp_path / "queue", base)
        summary = run_source(
            Capture(),
            pipeline(cfg),
            cfg,
            tmp_path / "node",
            source_fps=10,
            delivery=DeliveryWorker(queue, 0.01),
        )
        assert summary["uploads_pending"] == 0
        [event_id] = summary["events"]
        with urlopen(f"{base}/events/{event_id}") as response:
            assert json.load(response)["clip_pending"] is False
        publish_pending(
            EventStore(hub_dir), f"http://127.0.0.1:{notify.server_port}", "site-alerts", base
        )
        assert len(messages) == 1
        with urlopen(messages[0]["click"]) as response:
            assert b"<video" in response.read()
        with urlopen(messages[0]["attach"]) as response:
            assert response.read().startswith(b"\xff\xd8")
        with urlopen(f"{base}/events/{event_id}/files/clip.mp4") as response:
            assert len(response.read()) > 0
    finally:
        server.should_exit = True
        hub_thread.join(timeout=10)
        sock.close()
        notify.shutdown()
        notify.server_close()
        notify_thread.join(timeout=10)
