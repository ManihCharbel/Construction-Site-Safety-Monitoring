import copy
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from demo import app as demo
from edge_camera.config import load_config
from edge_camera.schema import Box, Detection, GateReason, GateResult, PPEResult, PPEState

WORKER = Box(40, 20, 110, 170)
TRUCK = Box(120, 100, 190, 190)


class Detector:
    def detect(self, frame, index):
        return [
            Detection(index, "person", WORKER, 0.95),
            Detection(index, "dump_truck", TRUCK, 0.9),
        ]


class Judge:
    def judge(self, frame, people):
        return [PPEResult(p, PPEState.NOT_WEARING, PPEState.WEARING) for p in people]


@pytest.fixture
def cfg():
    cfg = copy.deepcopy(load_config("configs/default.yaml"))
    cfg["quality_gate"]["min_box_height_px"] = 20
    return cfg


def write_video(path, frames=30, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (200, 200))
    for i in range(frames):
        writer.write(np.full((200, 200, 3), (40 + i) % 256, dtype=np.uint8))
    writer.release()


def parts(body: bytes) -> list[bytes]:
    return [p for p in body.split(b"--" + demo.BOUNDARY.encode()) if b"image/jpeg" in p]


def test_a_video_streams_with_detections_and_a_confirmed_alert(tmp_path, cfg, monkeypatch):
    if not demo.shutil.which("ffmpeg"):
        ffmpeg = pytest.importorskip("imageio_ffmpeg")
        monkeypatch.setenv("FFMPEG_BINARY", ffmpeg.get_ffmpeg_exe())
    video = tmp_path / "clip.avi"
    write_video(video)
    with TestClient(
        demo.create_app(cfg, Detector(), Judge(), tmp_path / "work", realtime=False)
    ) as client:
        assert "Safety officer dashboard" in client.get("/").text
        key = client.post("/videos", files={"file": ("clip.avi", video.read_bytes())}).json()["id"]
        frames = parts(client.get(f"/videos/{key}/stream").content)
        status = client.get(f"/videos/{key}/status").json()
        # 30 frames at 10 fps, sampled at the node's 5 fps
        assert len(frames) == status["frames"] == 15
        assert status["done"] and status["error"] is None
        assert [a["type"] for a in status["alerts"]] == ["no_helmet"]
        # the event the hub would receive: three photos and a clip, like the node's
        folder = tmp_path / "work" / "events" / status["alerts"][0]["event_id"]
        assert len(list(folder.glob("*.jpg"))) == 3 and list(folder.glob("*.mp4"))
        image = client.get(f"/videos/{key}/alerts/0.jpg")
        assert image.headers["content-type"] == "image/jpeg" and image.content[:2] == b"\xff\xd8"
        assert client.get(f"/videos/{key}/alerts/1.jpg").status_code == 404


def test_events_are_written_even_when_nobody_watches(tmp_path, cfg, monkeypatch):
    if not demo.shutil.which("ffmpeg"):
        ffmpeg = pytest.importorskip("imageio_ffmpeg")
        monkeypatch.setenv("FFMPEG_BINARY", ffmpeg.get_ffmpeg_exe())
    video = tmp_path / "clip.avi"
    write_video(video)
    app = demo.create_app(cfg, Detector(), Judge(), tmp_path / "work", realtime=False)
    with TestClient(app) as client:
        key = client.post("/videos", files={"file": ("clip.avi", video.read_bytes())}).json()["id"]
        deadline = time.monotonic() + 30
        while not (status := client.get(f"/videos/{key}/status").json())["done"]:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        event_id = status["alerts"][0]["event_id"]
        assert list((tmp_path / "work" / "events" / event_id).glob("*.mp4"))


def test_stop_ends_the_video_early(tmp_path, cfg):
    video = tmp_path / "clip.avi"
    write_video(video, frames=300)
    with TestClient(demo.create_app(cfg, Detector(), Judge(), tmp_path / "work")) as client:
        key = client.post("/videos", files={"file": ("clip.avi", video.read_bytes())}).json()["id"]
        assert client.post(f"/videos/{key}/stop").json() == {"stopping": True}
        deadline = time.monotonic() + 10
        while not (status := client.get(f"/videos/{key}/status").json())["done"]:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        # real-time pacing: 300 frames are 30 s of video, so stopping ended it well before
        assert status["stopped"] and status["video_seconds"] < 29


def test_a_file_that_is_not_a_video_is_refused(tmp_path, cfg):
    with TestClient(demo.create_app(cfg, Detector(), Judge(), tmp_path / "work")) as client:
        r = client.post("/videos", files={"file": ("notes.mp4", b"not a video")})
        assert r.status_code == 400
        assert list((tmp_path / "work").iterdir()) == []
        assert client.get("/videos/unknown/status").status_code == 404


def test_a_photo_gets_each_workers_items_but_no_alert(tmp_path, cfg):
    ok, photo = cv2.imencode(".png", np.full((200, 200, 3), 90, dtype=np.uint8))
    with TestClient(demo.create_app(cfg, Detector(), Judge(), tmp_path / "work")) as client:
        r = client.post("/detect", files={"file": ("site.png", photo.tobytes())})
        answer = r.json()
        assert r.status_code == 200 and "image" not in answer
        assert answer["workers"] == [
            {
                "box": WORKER.as_list(),
                "confidence": 0.95,
                "checked": True,
                "not_checked_because": None,
                "helmet": "not_wearing",
                "vest": "wearing",
            }
        ]
        assert answer["machines"] == [
            {"label": "dump_truck", "box": TRUCK.as_list(), "confidence": 0.9}
        ]
        assert answer["counts"]["no_helmet"] == 1 and answer["counts"]["no_vest"] == 0
        assert "never raises an alert" in answer["note"]
        drawn = client.post(
            "/detect", params={"annotated": True}, files={"file": ("site.png", photo.tobytes())}
        ).json()
        assert drawn["image"].startswith("data:image/jpeg;base64,")
        refused = client.post("/detect", files={"file": ("site.png", b"not a photo")})
        assert refused.status_code == 400


def test_one_address_serves_the_hub_the_demo_and_one_api_page(tmp_path, cfg):
    from site_server.app import create_app as create_hub

    hub = create_hub(tmp_path / "hub", notifications=False)
    hub.include_router(
        demo.create_app(cfg, Detector(), Judge(), tmp_path / "work").router, prefix="/demo"
    )
    with TestClient(hub) as client:
        paths = client.get("/openapi.json").json()["paths"]
        assert {"/events", "/demo/detect", "/demo/videos"} <= set(paths)
        assert "/demo/" not in paths
        assert client.get("/demo/settings").json() == {"hub": None}


def test_only_the_latest_videos_are_kept(tmp_path, cfg):
    work = tmp_path / "work"
    work.mkdir()
    d = demo.Demo(cfg, Detector(), Judge(), work)
    paths = []
    for i in range(demo.KEEP_SESSIONS + 1):
        path = work / f"{i}.avi"
        path.write_bytes(b"x")
        paths.append(path)
        d.add(path)
    assert len(d.sessions) == demo.KEEP_SESSIONS
    assert not paths[0].exists() and paths[-1].exists()


def test_people_are_coloured_by_their_worst_item():
    person = Detection(0, "person", WORKER, 0.9)
    worn = PPEResult(person, PPEState.WEARING, PPEState.WEARING)
    unclear = PPEResult(person, PPEState.WEARING, PPEState.CANT_TELL)
    missing = PPEResult(person, PPEState.CANT_TELL, PPEState.NOT_WEARING)
    assert demo.person_colour(worn) == (demo.GREEN, "helmet ok  vest ok")
    assert demo.person_colour(unclear)[0] == demo.AMBER
    assert demo.person_colour(missing) == (demo.RED, "helmet ?  vest NO")


def test_draw_marks_unjudged_people_and_machines(cfg):
    person = Detection(0, "person", WORKER, 0.9)
    result = demo.FrameResult(
        t=0.0,
        detections=[person, Detection(0, "excavator", TRUCK, 0.9)],
        gate=[GateResult(person, 0.0, GateReason.TOO_SMALL)],
        ppe=[],
        active=[],
        facts=[],
        checks=[],
        confirmations=[],
        outputs=[],
    )
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    img = demo.draw(frame, result)
    assert frame.sum() == 0 and img.sum() > 0
    assert tuple(img[100, int(WORKER.x1)]) == demo.GREY
    assert tuple(img[150, int(TRUCK.x1)]) == demo.BLUE
