import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from edge_camera.config import load_config
from edge_camera.evidence import ffmpeg_binary, write_clip
from edge_camera.geometry import CameraGeometry
from edge_camera.run import main, run_video
from edge_camera.schema import Box, Detection, Event

ROOT = Path(__file__).resolve().parents[1]


class StaticDetector:
    def detect(self, frame, frame_index):
        return [Detection(frame_index, "person", Box(5, 5, 80, 110), 0.9)]


def make_video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    assert writer.isOpened()
    for i in range(30):
        image = np.full((120, 160, 3), 30 + i, np.uint8)
        writer.write(image)
    writer.release()


def test_detection_mode_never_claims_a_ppe_violation(tmp_path):
    video = tmp_path / "input.avi"
    make_video(video)
    cfg = load_config(ROOT / "configs/default.yaml")
    summary = run_video(video, tmp_path / "out", "cam1", cfg, StaticDetector())
    assert summary["event_id"] is None
    assert summary["ppe_evaluated"] is False
    assert summary["processed_frames"] == 15
    assert not list((tmp_path / "out").glob("*/event.json"))


def test_confirmed_zone_event_keeps_evidence_when_the_loop_fails(tmp_path):
    class CrashAfterConfirmation:
        def detect(self, frame, frame_index):
            if frame_index == 12:
                raise RuntimeError("detector crashed")
            x = 10 + frame_index if frame_index >= 4 else 100
            return [Detection(frame_index, "person", Box(x, 5, x + 25, 80), 0.9)]

    cfg = load_config(ROOT / "configs/default.yaml")
    cfg["rules"].update(clip_before_seconds=0.4, clip_after_seconds=0.8)
    camera = CameraGeometry.from_config(
        {
            "image_size": [160, 120],
            "restricted_zones": {"work area": [[5, 60], [50, 60], [50, 90], [5, 90]]},
        },
        image_space=True,
        min_spread=cfg["geometry"]["calibration_min_spread"],
    )
    video = tmp_path / "input.avi"
    make_video(video)
    with pytest.raises(RuntimeError, match="detector crashed"):
        run_video(
            video,
            tmp_path / "out",
            "cam1",
            cfg,
            CrashAfterConfirmation(),
            camera_geometry=camera,
            geometry_events=True,
            start=datetime(2026, 1, 1, tzinfo=UTC),
        )
    (folder,) = [path.parent for path in (tmp_path / "out").glob("*/event.json")]
    assert len(list(folder.glob("*.jpg"))) == 3
    assert (folder / "clip.mp4").stat().st_size > 0


def test_geometry_alert_produces_one_playable_evidence_package(tmp_path):
    class Crossing:
        def detect(self, frame, frame_index):
            x = 10 + frame_index if 4 <= frame_index <= 14 else 100
            return [Detection(frame_index, "person", Box(x, 5, x + 25, 80), 0.9)]

    class Queue:
        def __init__(self):
            self.folder = None
            self.clip_available = []

        def enqueue(self, folder):
            self.folder = folder
            assert len(list(folder.glob("*.jpg"))) == 3

        def drain(self):
            self.clip_available.append((self.folder / "clip.mp4").exists())
            return []

    cfg = load_config(ROOT / "configs/default.yaml")
    cfg["rules"].update(clip_before_seconds=0.4, clip_after_seconds=0.8)
    camera = CameraGeometry.from_config(
        {
            "image_size": [160, 120],
            "restricted_zones": {"work area": [[5, 60], [50, 60], [50, 90], [5, 90]]},
        },
        image_space=True,
        min_spread=cfg["geometry"]["calibration_min_spread"],
    )
    video = tmp_path / "input.avi"
    make_video(video)
    out = tmp_path / "out"
    queue = Queue()
    summary = run_video(
        video,
        out,
        "cam1",
        cfg,
        Crossing(),
        camera_geometry=camera,
        geometry_events=True,
        start=datetime(2026, 1, 1, tzinfo=UTC),
        queue=queue,
    )
    assert summary["processed_frames"] == 15
    assert summary["ppe_evaluated"] is False
    (result,) = summary["geometry_events"]
    assert result["clip_encode_ms"] > 0
    (folder,) = [path.parent for path in out.glob("*/event.json")]
    assert folder.name == result["event_id"]
    event = Event.from_dict(json.loads((folder / "event.json").read_text()))
    assert event.type.value == "in_restricted_zone" and event.zone == "work area"
    assert event.first_seen.microsecond == 400_000
    assert event.confirmed_at.microsecond == 0 and event.confirmed_at.second == 1
    assert event.last_seen.microsecond == 400_000 and event.last_seen.second == 1
    assert queue.clip_available == [False, True]
    clip = cv2.VideoCapture(str(folder / "clip.mp4"))
    try:
        assert clip.isOpened() and clip.get(cv2.CAP_PROP_FRAME_COUNT) == 7
        assert clip.read()[0]
    finally:
        clip.release()


def test_geometry_alert_requires_camera(tmp_path, capsys):
    cfg = load_config(ROOT / "configs/default.yaml")
    with pytest.raises(ValueError, match="geometry events need camera geometry"):
        run_video(
            tmp_path / "none", tmp_path / "out", "cam1", cfg, StaticDetector(), geometry_events=True
        )
    with pytest.raises(SystemExit):
        main(
            [
                "--video",
                "video.mp4",
                "--camera-geometry",
                "camera.yaml",
                "--geometry-events",
                "--upload",
            ]
        )
    assert "requires --start-at" in capsys.readouterr().err


def test_demo_writes_schema_compatible_three_photos_and_playable_clip(tmp_path):
    video = tmp_path / "input.avi"
    make_video(video)
    cfg = load_config(ROOT / "configs/default.yaml")
    cfg["rules"]["clip_before_seconds"] = 0.4
    cfg["rules"]["clip_after_seconds"] = 0.4
    out = tmp_path / "out"
    summary = run_video(
        video,
        out,
        "cam1",
        cfg,
        StaticDetector(),
        demo_event=True,
        demo_at=0.4,
        start=datetime(2026, 1, 1, tzinfo=UTC),
    )
    folder = out / summary["event_id"]
    event = Event.from_dict(json.loads((folder / "event.json").read_text()))
    assert event.camera_id.startswith("demo-")
    assert event.first_seen <= event.confirmed_at <= event.last_seen
    assert len(list(folder.glob("*.jpg"))) == 3
    assert cv2.imread(str(folder / "first.jpg")).shape == (120, 160, 3)
    clip = cv2.VideoCapture(str(folder / "clip.mp4"))
    ok, frame = clip.read()
    clip.release()
    assert ok and frame.shape == (120, 160, 3)
    assert summary["clip_encode_ms"] >= 0
    probe = subprocess.run(
        [ffmpeg_binary(), "-hide_banner", "-i", str(folder / "clip.mp4"), "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0 and "Video: h264" in probe.stderr
    with pytest.raises(FileExistsError):
        run_video(video, out, "cam1", cfg, StaticDetector())


def test_demo_does_not_invent_a_person(tmp_path):
    class Empty:
        def detect(self, frame, frame_index):
            return []

    video = tmp_path / "input.avi"
    make_video(video)
    with pytest.raises(ValueError, match="no person"):
        run_video(
            video,
            tmp_path / "out",
            "cam1",
            load_config(ROOT / "configs/default.yaml"),
            Empty(),
            demo_event=True,
            demo_at=0,
        )


def test_h264_encoder_pads_odd_frames_and_refuses_overwrite(tmp_path):
    event = Event.from_dict(json.loads((ROOT / "tests/fixtures/example_event.json").read_text()))
    cfg = load_config(ROOT / "configs/default.yaml")
    frames = [np.zeros((121, 161, 3), np.uint8)] * 3
    write_clip(tmp_path, event, frames, 5, "DEMO ONLY", cfg["rules"])
    cap = cv2.VideoCapture(str(tmp_path / event.evidence.clip))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape == (122, 162, 3)
    with pytest.raises(FileExistsError):
        write_clip(tmp_path, event, frames, 5, "DEMO ONLY", cfg["rules"])


def test_encoder_failure_does_not_publish_partial_clip(tmp_path):
    event = Event.from_dict(json.loads((ROOT / "tests/fixtures/example_event.json").read_text()))
    cfg = load_config(ROOT / "configs/default.yaml")
    cfg["rules"]["clip_preset"] = "invalid-preset"
    with pytest.raises(OSError):
        write_clip(tmp_path, event, [np.zeros((120, 160, 3), np.uint8)], 5, "DEMO", cfg["rules"])
    assert not (tmp_path / event.evidence.clip).exists()
    assert not list(tmp_path.glob(".encoding-*"))


def test_missing_encoder_fails_before_creating_evidence(tmp_path, monkeypatch):
    import edge_camera.evidence as evidence

    monkeypatch.delenv("FFMPEG_BINARY", raising=False)
    monkeypatch.setattr(evidence.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="FFmpeg"):
        run_video(
            tmp_path / "input.avi",
            tmp_path / "out",
            "cam1",
            load_config(ROOT / "configs/default.yaml"),
            StaticDetector(),
            demo_event=True,
        )
    assert not (tmp_path / "out").exists()
