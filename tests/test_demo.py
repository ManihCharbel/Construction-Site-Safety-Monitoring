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


LOWER_HALF = [[0, 100], [199, 100], [199, 199], [0, 199]]


def wait_done(client, key):
    deadline = time.monotonic() + 30
    while not (status := client.get(f"/videos/{key}/status").json())["done"]:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    return status


def test_a_video_can_wait_for_zones_and_then_alert_on_a_restricted_zone(tmp_path, cfg, monkeypatch):
    if not demo.shutil.which("ffmpeg"):
        ffmpeg = pytest.importorskip("imageio_ffmpeg")
        monkeypatch.setenv("FFMPEG_BINARY", ffmpeg.get_ffmpeg_exe())
    video = tmp_path / "clip.avi"
    write_video(video)
    app = demo.create_app(cfg, Detector(), Judge(), tmp_path / "work", realtime=False)
    with TestClient(app) as client:
        r = client.post("/videos?wait=true", files={"file": ("clip.avi", video.read_bytes())})
        upload = r.json()
        assert (upload["width"], upload["height"]) == (200, 200)
        key = upload["id"]
        first = client.get(f"/videos/{key}/first.jpg")
        assert first.headers["content-type"] == "image/jpeg"
        time.sleep(0.2)
        assert client.get(f"/videos/{key}/status").json()["frames"] == 0  # paused until start

        r = client.post(f"/videos/{key}/start", json={"zones": {"pit": LOWER_HALF}})
        assert r.json() == {"started": True, "zones": ["pit"], "measured": False}
        status = wait_done(client, key)
        assert status["zones"] == ["pit"] and status["error"] is None
        # the worker's feet (75, 170) stand inside the lower half
        assert "in_restricted_zone" in [a["type"] for a in status["alerts"]]
        assert client.post(f"/videos/{key}/start", json={}).status_code == 422


def test_a_crossed_zone_is_refused_before_the_video_starts(tmp_path, cfg):
    video = tmp_path / "clip.avi"
    write_video(video)
    with TestClient(demo.create_app(cfg, Detector(), Judge(), tmp_path / "work")) as client:
        r = client.post("/videos?wait=true", files={"file": ("clip.avi", video.read_bytes())})
        key = r.json()["id"]
        bow_tie = [[0, 0], [199, 199], [199, 0], [0, 199]]
        assert (
            client.post(f"/videos/{key}/start", json={"zones": {"x": bow_tie}}).status_code == 422
        )
        assert client.get(f"/videos/{key}/status").json()["frames"] == 0


def test_draw_shades_the_restricted_zone(cfg):
    frame = np.full((200, 200, 3), 128, dtype=np.uint8)
    result = demo.FrameResult(0.0, [], [], [], [], [], [], [], [])
    plain = demo.draw(frame, result)
    zoned = demo.draw(frame, result, zones={"pit": LOWER_HALF})
    assert np.array_equal(plain[10, 10], zoned[10, 10])  # outside the zone: unchanged
    assert not np.array_equal(plain[150, 100], zoned[150, 100])  # inside: tinted red


# the lower half of the 200 x 200 picture is a 10 m x 10 m patch of ground
MEASURED = {"pixels": LOWER_HALF, "ground_m": [[0, 10], [10, 10], [10, 0], [0, 0]]}


def test_a_measured_ground_raises_a_danger_zone_alert_near_a_moving_machine(
    tmp_path, cfg, monkeypatch
):
    if not demo.shutil.which("ffmpeg"):
        ffmpeg = pytest.importorskip("imageio_ffmpeg")
        monkeypatch.setenv("FFMPEG_BINARY", ffmpeg.get_ffmpeg_exe())
    video = tmp_path / "clip.avi"
    write_video(video)  # the picture brightens every frame, so the truck's box keeps changing
    app = demo.create_app(cfg, Detector(), Judge(), tmp_path / "work", realtime=False)
    with TestClient(app) as client:
        r = client.post("/videos?wait=true", files={"file": ("clip.avi", video.read_bytes())})
        key = r.json()["id"]
        r = client.post(f"/videos/{key}/start", json={"measurement": MEASURED})
        assert r.json() == {"started": True, "zones": [], "measured": True}
        status = wait_done(client, key)
        assert status["measured"] and status["error"] is None
        # the worker's feet are about 4.5 m from the dump truck, inside its 5 m zone
        assert "in_machine_danger_zone" in [a["type"] for a in status["alerts"]]


def test_a_measurement_with_points_in_a_row_is_refused(tmp_path, cfg):
    video = tmp_path / "clip.avi"
    write_video(video)
    with TestClient(demo.create_app(cfg, Detector(), Judge(), tmp_path / "work")) as client:
        key = client.post(
            "/videos?wait=true", files={"file": ("clip.avi", video.read_bytes())}
        ).json()["id"]
        in_a_row = {
            "pixels": [[0, 100], [50, 100], [100, 100], [150, 100]],
            "ground_m": [[0, 0], [1, 0], [2, 0], [3, 0]],
        }
        r = client.post(f"/videos/{key}/start", json={"measurement": in_a_row})
        assert r.status_code == 422


def test_danger_zone_is_drawn_as_a_ground_circle(cfg):
    from edge_camera.geometry import CameraGeometry

    camera = CameraGeometry.from_config(
        {
            "image_size": [200, 200],
            "reference_pixels": MEASURED["pixels"],
            "reference_ground_m": MEASURED["ground_m"],
        },
        min_spread=cfg["geometry"]["calibration_min_spread"],
    )
    outline = demo.ground_circle(camera, camera.position(Detector().detect(None, 0)[1]), 5.0)
    assert len(outline) > 30
    xs, ys = outline[:, 0], outline[:, 1]
    assert xs.min() < 155 < xs.max() and ys.min() < 190 < ys.max()  # around the truck's foot
