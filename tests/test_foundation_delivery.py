import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from threading import Event as ThreadEvent
from urllib.error import HTTPError, URLError

import pytest
from fastapi.testclient import TestClient

from edge_camera.schema import Event
from edge_camera.uploader import UPLOAD_CHUNK_BYTES, UploadQueue
from site_server.app import create_app
from site_server.notify import publish_pending
from site_server.store import EventStore

ROOT = Path(__file__).resolve().parents[1]
JPEG = b"\xff\xd8\xff\xe0test-jpeg"
MP4 = b"\x00\x00\x00\x18ftypisom0000"


def prepare(tmp_path):
    event = Event.from_dict(json.loads((ROOT / "tests/fixtures/example_event.json").read_text()))
    folder = tmp_path / "evidence" / event.event_id
    folder.mkdir(parents=True)
    (folder / "event.json").write_text(json.dumps(event.to_dict()))
    for name in (
        event.evidence.first_photo,
        event.evidence.clearest_photo,
        event.evidence.last_photo,
    ):
        (folder / name).write_bytes(JPEG)
    return event, folder


def test_upload_queue_survives_disconnect_and_restart_without_duplicates(tmp_path, monkeypatch):
    event, folder = prepare(tmp_path)
    root = tmp_path / "queue"
    queue = UploadQueue(root, "http://hub.invalid")
    queue.enqueue(folder)
    monkeypatch.setattr(queue, "_send", lambda *args: (_ for _ in ()).throw(OSError("offline")))
    assert "offline" in queue.drain()[0]
    assert len(list(root.glob("*.json"))) == 1
    with TestClient(create_app(tmp_path / "hub", notifications=False)) as client:
        queue = UploadQueue(root, "http://hub.invalid")
        from edge_camera.uploader import multipart

        def send(method, path, fields, files):
            body, content_type = multipart(fields, files)
            response = client.request(
                method, path, content=body, headers={"Content-Type": content_type}
            )
            if response.status_code >= 400:
                raise HTTPError(path, response.status_code, response.text, {}, None)

        monkeypatch.setattr(queue, "_send", send)
        assert not queue.drain()
        assert client.get(f"/events/{event.event_id}").json()["clip_pending"] is True
        assert len(list(root.glob("*.json"))) == 1
        (folder / event.evidence.clip).write_bytes(MP4)
        # A crash before persisting the acknowledgement can cause a repeat POST.
        state_path = next(root.glob("*.json"))
        state = json.loads(state_path.read_text())
        state["photos_sent"] = False
        state_path.write_text(json.dumps(state))
        assert not queue.drain()
        assert not list(root.glob("*.json"))
        assert client.get(f"/events/{event.event_id}").json()["clip_pending"] is False
        store = EventStore(tmp_path / "hub")
        assert len(store.pending_notifications()) == 1


def test_queue_keeps_conflicting_event_for_inspection(tmp_path, monkeypatch):
    _, folder = prepare(tmp_path)
    queue = UploadQueue(tmp_path / "queue", "http://hub.invalid")
    queue.enqueue(folder)

    def conflict(*args):
        raise HTTPError("http://hub.invalid", 409, "conflict", {}, None)

    monkeypatch.setattr(queue, "_send", conflict)
    assert "409" in queue.drain()[0]
    assert list(queue.root.glob("*.json"))


def test_clip_upload_streams_through_the_hub_with_a_content_length(tmp_path, monkeypatch):
    event, folder = prepare(tmp_path)
    clip = folder / event.evidence.clip
    original_clip = MP4 + b"x" * (2 * UPLOAD_CHUNK_BYTES)
    clip.write_bytes(original_clip)
    monkeypatch.setenv("SITE_SAFETY_MAX_FILE_BYTES", str(len(original_clip)))
    queue = UploadQueue(tmp_path / "queue", "http://hub.invalid")
    queue.enqueue(folder)

    with TestClient(create_app(tmp_path / "hub", notifications=False)) as client:

        def send(request, timeout):
            chunks = list(request.data)
            assert all(
                isinstance(chunk, bytes) and len(chunk) <= UPLOAD_CHUNK_BYTES for chunk in chunks
            )
            assert int(request.get_header("Content-length")) == sum(map(len, chunks))
            response = client.request(
                request.method,
                request.selector,
                headers=dict(request.header_items()),
                content=iter(chunks),
            )
            response.raise_for_status()
            return nullcontext(response)

        monkeypatch.setattr("edge_camera.uploader.urlopen", send)
        assert queue.drain() == []
        assert client.get(f"/events/{event.event_id}/files/{clip.name}").content == original_clip
        endpoint = f"/events/{event.event_id}/clip"
        for content, status in [
            (original_clip, 200),
            (original_clip[:-1] + b"!", 409),
            (original_clip + b"!", 413),
        ]:
            response = client.put(endpoint, files={"file": (clip.name, content, "video/mp4")})
            assert response.status_code == status
        assert client.get(f"/events/{event.event_id}/files/{clip.name}").content == original_clip


def test_ntfy_failure_retries_and_success_clears_outbox(tmp_path, monkeypatch):
    event, folder = prepare(tmp_path)
    store = EventStore(tmp_path / "hub")
    store.save(event, {p.name: p.read_bytes() for p in folder.glob("*.jpg")})
    import site_server.notify as notify

    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(notify, "urlopen", offline)
    publish_pending(store, "http://local-ntfy", "site-alerts", "http://hub.local:8000")
    assert len(store.pending_notifications()) == 1
    messages = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b"ok"

    def accept(request, timeout):
        messages.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr(notify, "urlopen", accept)
    publish_pending(store, "http://local-ntfy", "site-alerts", "http://hub.local:8000")
    publish_pending(store, "http://local-ntfy", "site-alerts", "http://hub.local:8000")
    assert not store.pending_notifications()
    assert len(messages) == 1
    assert messages[0]["attach"].endswith("/first.jpg")
    assert messages[0]["click"].endswith("/view")


def test_corrupt_queue_entry_does_not_stop_later_events(tmp_path, monkeypatch):
    _, folder = prepare(tmp_path)
    (folder / "clip.mp4").write_bytes(MP4)
    queue = UploadQueue(tmp_path / "queue", "http://hub.invalid")
    queue.enqueue(folder)
    (queue.root / "000-corrupt.json").write_text("null")
    sent = []
    monkeypatch.setattr(queue, "_send", lambda *args: sent.append(args[0]))
    errors = queue.drain()
    assert len(errors) == 1 and "000-corrupt" in errors[0]
    assert sent == ["POST", "POST"]
    assert len(list(queue.root.glob("*.json"))) == 1


def queue_two_events(tmp_path):
    event, folder = prepare(tmp_path)
    (folder / event.evidence.clip).write_bytes(MP4)
    later = tmp_path / "evidence" / "cam1-20261027-104300-001"
    shutil.copytree(folder, later)
    data = event.to_dict() | {"event_id": later.name}
    (later / "event.json").write_text(json.dumps(data))
    queue = UploadQueue(tmp_path / "queue", "http://hub.invalid")
    queue.enqueue(folder)
    queue.enqueue(later)
    return queue, folder, later


def test_missing_evidence_file_does_not_block_later_events(tmp_path, monkeypatch):
    queue, folder, later = queue_two_events(tmp_path)
    (folder / "first.jpg").unlink()
    sent = []

    def accept(request, timeout):
        b"".join(request.data)  # read every evidence file like the real upload
        sent.append(request.selector)
        return nullcontext(BytesIO(b"ok"))

    monkeypatch.setattr("edge_camera.uploader.urlopen", accept)
    errors = queue.drain()
    assert len(errors) == 1 and folder.name in errors[0]
    assert sent == ["/events", f"/events/{later.name}/clip"]
    assert [p.stem for p in queue.root.glob("*.json")] == [folder.name]


def test_unreachable_hub_stops_the_pass_after_one_attempt(tmp_path, monkeypatch):
    queue, *_ = queue_two_events(tmp_path)
    attempts = []

    def offline(*args):
        attempts.append(args[1])
        raise URLError(ConnectionRefusedError("refused"))

    monkeypatch.setattr(queue, "_send", offline)
    assert len(queue.drain()) == 1
    assert len(attempts) == 1


def test_queue_lock_prevents_two_uploaders(tmp_path):
    first = UploadQueue(tmp_path / "queue", "http://hub.invalid")
    second = UploadQueue(first.root, "http://hub.invalid")
    with first._lock():
        assert "busy" in second.drain()[0]
    assert second.drain() == []


def test_queue_rejects_event_id_collision_between_runs(tmp_path):
    _, folder = prepare(tmp_path)
    other = tmp_path / "another-run"
    shutil.copytree(folder, other)
    queue = UploadQueue(tmp_path / "queue", "http://hub.invalid")
    queue.enqueue(folder)
    with pytest.raises(ValueError, match="another folder"):
        queue.enqueue(other)


def test_queue_serializes_colliding_producers_without_waiting_for_drain(tmp_path, monkeypatch):
    event, folder = prepare(tmp_path)
    other = tmp_path / "another-run"
    shutil.copytree(folder, other)
    first = UploadQueue(tmp_path / "queue", "http://hub.invalid")
    second = UploadQueue(first.root, first.hub_url)
    writing = ThreadEvent()
    release = ThreadEvent()
    other_started = ThreadEvent()
    write = first._write

    def delayed_write(path, data):
        writing.set()
        assert release.wait(5)
        write(path, data)

    def enqueue_other():
        other_started.set()
        second.enqueue(other)

    monkeypatch.setattr(first, "_write", delayed_write)
    with first._lock(), ThreadPoolExecutor(max_workers=2) as pool:
        initial = pool.submit(first.enqueue, folder)
        try:
            assert writing.wait(5)
            competing = pool.submit(enqueue_other)
            assert other_started.wait(5)
            with pytest.raises(TimeoutError):
                competing.result(timeout=0.1)
        finally:
            release.set()
        initial.result(timeout=5)
        with pytest.raises(ValueError, match="another folder"):
            competing.result(timeout=5)
    state = json.loads((first.root / f"{event.event_id}.json").read_text())
    assert state == {"folder": str(folder.resolve()), "photos_sent": False}


def test_wrong_queue_filename_cannot_deliver_an_event(tmp_path, monkeypatch):
    event, folder = prepare(tmp_path)
    queue = UploadQueue(tmp_path / "queue", "http://hub.invalid")
    queue.enqueue(folder)
    invalid = queue.root / "wrong-id.json"
    (queue.root / f"{event.event_id}.json").rename(invalid)

    def unexpected_upload(*args):
        pytest.fail("a mismatched queue entry must not upload")

    monkeypatch.setattr(queue, "_send", unexpected_upload)
    assert "does not match the event ID" in queue.drain()[0]
    assert invalid.is_file()


def test_retry_command_does_not_report_success_for_pending_clip(tmp_path, monkeypatch, capsys):
    import yaml

    from scripts.retry_uploads import main

    _, folder = prepare(tmp_path)
    queue = UploadQueue(tmp_path / "queue", "http://hub.invalid")
    queue.enqueue(folder)
    monkeypatch.setattr(UploadQueue, "_send", lambda *args: None)
    config = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    config["delivery"]["queue_dir"] = str(queue.root)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    assert main(["--config", str(config_path)]) == 1
    assert json.loads(capsys.readouterr().out)["pending_events"] == 1
