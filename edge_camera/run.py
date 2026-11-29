"""Recorded-video foundation. Detection alone never creates a safety violation.

--demo-event explicitly requests the S0-4a no_helmet stand-in. It is NOT PPE
inference. All demo media is visibly watermarked; no worker history is kept.
--geometry-events enables confirmed zone alerts when camera geometry is supplied.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import cv2

from edge_camera.config import load_config
from edge_camera.detector import Detector, ExportedDetector
from edge_camera.evidence import ffmpeg_binary, write_clip, write_photos
from edge_camera.geometry import CameraGeometry, GeometryMonitor
from edge_camera.recorded_alerts import RecordedZoneAlerts
from edge_camera.schema import Event, EventType, Evidence, Severity

if TYPE_CHECKING:
    from edge_camera.uploader import UploadQueue

log = logging.getLogger(__name__)


def run_video(
    video: Path,
    output: Path,
    camera_id: str,
    cfg: dict,
    detector: Detector,
    *,
    demo_event: bool = False,
    demo_at: float = 3.0,
    start: datetime | None = None,
    queue: UploadQueue | None = None,
    camera_geometry: CameraGeometry | None = None,
    geometry_events: bool = False,
) -> dict:
    if not math.isfinite(demo_at) or demo_at < 0:
        raise ValueError("demo time must be non-negative")
    if geometry_events and (camera_geometry is None or demo_event):
        raise ValueError("geometry events need camera geometry and cannot run in demo mode")
    if geometry_events and queue is not None and start is None:
        raise ValueError("uploading recorded geometry events requires the video capture start time")
    if geometry_events or demo_event:
        ffmpeg_binary()  # Fail before producing partial evidence if the encoder is missing.
    if demo_event:
        camera_id = "demo-" + camera_id
    start = start or datetime.now(UTC)
    if start.tzinfo is None:
        raise ValueError("start time needs a timezone")
    monitor = GeometryMonitor(camera_geometry, cfg) if camera_geometry else None
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {video}")
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(source_fps) or source_fps <= 0:
        cap.release()
        raise ValueError("video has no valid frame rate")
    fps = min(source_fps, cfg["node"]["target_fps"])
    if fps <= 0:
        cap.release()
        raise ValueError("node.target_fps must be positive")
    zone_alerts = (
        RecordedZoneAlerts(camera_geometry, cfg, camera_id, start, output, fps, queue)
        if geometry_events and camera_geometry is not None
        else None
    )
    before, after = cfg["rules"]["clip_before_seconds"], cfg["rules"]["clip_after_seconds"]
    output.mkdir(parents=True, exist_ok=True)
    # A run owns its log; refusing overwrite also prevents accidental demo evidence reuse.
    log_path = output / "detections.jsonl"
    ring = deque(maxlen=math.ceil(before * fps) + 1)
    clip_frames = []
    selected = None
    selected_at = None
    last_at = None
    first_frame = last_frame = clearest = None
    clearest_score = -1.0
    processed = 0
    index = 0
    next_time = 0.0
    elapsed_start = time.monotonic()
    try:
        with log_path.open("x", encoding="utf-8") as stream:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                seconds = index / source_fps
                current_index = index
                index += 1
                if seconds + 1e-9 < next_time:
                    continue
                next_time += 1 / fps
                detections = detector.detect(frame, current_index)
                processed += 1
                record = {
                    "frame_index": current_index,
                    "seconds": seconds,
                    "detections": [
                        {"label": d.label, "box": d.box.as_list(), "confidence": d.confidence}
                        for d in detections
                    ],
                }
                if monitor is not None:
                    result = monitor.evaluate(frame, seconds, detections)
                    record.update(result.to_record(image_space=monitor.camera.image_space))
                    if zone_alerts is not None:
                        zone_alerts.step(seconds, frame, detections, result)
                stream.write(json.dumps(record) + "\n")
                if demo_event:
                    ring.append(frame)
                if selected is None and demo_event and seconds >= demo_at:
                    people = [d for d in detections if d.is_person]
                    if people:
                        selected = max(people, key=lambda d: d.confidence)
                        selected_at = seconds
                        last_at = seconds
                        clip_frames = list(ring)
                        first_frame = last_frame = clearest = frame
                        clearest_score = cv2.Laplacian(frame, cv2.CV_64F).var()
                elif selected is not None:
                    clip_frames.append(frame)
                    last_frame = frame
                    last_at = seconds
                    sharpness = cv2.Laplacian(frame, cv2.CV_64F).var()
                    if sharpness > clearest_score:
                        clearest, clearest_score = frame, sharpness
                if selected_at is not None and seconds >= selected_at + after:
                    break
    finally:
        try:
            cap.release()
        finally:
            # Confirmed zone events keep their evidence even when the loop fails or is stopped.
            if zone_alerts is not None:
                zone_alerts.flush()
    event = None
    encode_ms = None
    if not processed:
        raise ValueError("video contains no readable frames")
    if selected is not None:
        confirmed = start + timedelta(seconds=selected_at)
        last_seen = start + timedelta(seconds=last_at)
        event = Event(
            event_id=f"{camera_id}-{confirmed:%Y%m%d-%H%M%S}-001",
            camera_id=camera_id,
            type=EventType.NO_HELMET,
            severity=Severity(cfg["rules"]["severity"]["no_helmet"]),
            first_seen=confirmed,
            confirmed_at=confirmed,
            last_seen=last_seen,
            box=selected.box,
            evidence=Evidence("first.jpg", "clearest.jpg", "last.jpg", "clip.mp4"),
        )
        label = "DEMO ONLY: No helmet (not evaluated)"
        folder = write_photos(output, event, [first_frame, clearest, last_frame], label)
        if queue:
            queue.enqueue(folder)
            for error in queue.drain():
                log.warning("upload pending: %s", error)
        begin = time.monotonic()
        write_clip(folder, event, clip_frames, fps, label, cfg["rules"])
        encode_ms = (time.monotonic() - begin) * 1000
        if queue:
            for error in queue.drain():
                log.warning("upload pending: %s", error)
    summary = {
        "processed_frames": processed,
        "elapsed_seconds": time.monotonic() - elapsed_start,
        "event_id": event.event_id if event else None,
        "demo_event": demo_event,
        "clip_encode_ms": encode_ms,
        "ppe_evaluated": False,
    }
    if zone_alerts is not None:
        summary["geometry_events"] = zone_alerts.written
    (output / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if demo_event and event is None:
        raise ValueError("no person found at or after demo time; no stand-in event created")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--camera-id", default="cam1")
    parser.add_argument("--start-at", type=datetime.fromisoformat, help="Capture time and zone")
    parser.add_argument("--camera-geometry", type=Path, help="Evaluate zones using camera YAML")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo-event", action="store_true")
    modes.add_argument("--geometry-events", action="store_true")
    parser.add_argument("--demo-at", type=float, default=3.0)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args(argv)
    if args.geometry_events and args.camera_geometry is None:
        parser.error("--geometry-events requires --camera-geometry")
    if args.start_at is not None and args.start_at.tzinfo is None:
        parser.error("--start-at needs an explicit time zone")
    if args.geometry_events and args.upload and args.start_at is None:
        parser.error("--upload with --geometry-events requires --start-at")
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config)
    camera = (
        CameraGeometry.load(
            args.camera_geometry,
            min_spread=cfg["geometry"]["calibration_min_spread"],
            image_space=cfg["geometry"]["use_image_space_zones"],
        )
        if args.camera_geometry
        else None
    )
    detector = ExportedDetector(args.model or cfg["detector"]["model"], cfg["detector"])
    queue = None
    if args.upload:
        from edge_camera.uploader import UploadQueue

        queue = UploadQueue(Path(cfg["delivery"]["queue_dir"]), cfg["delivery"]["hub_url"])
    result = run_video(
        args.video,
        args.output or Path(cfg["node"]["evidence_dir"]),
        args.camera_id,
        cfg,
        detector,
        demo_event=args.demo_event,
        demo_at=args.demo_at,
        start=args.start_at,
        queue=queue,
        camera_geometry=camera,
        geometry_events=args.geometry_events,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
