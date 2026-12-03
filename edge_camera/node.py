"""Full PPE/geometry node: recorded video, USB camera, or native Pi CSI camera.

Uses the shared exported detector, PPE model, quality gate, vote and rules.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import signal
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import cv2

from edge_camera.config import load_config
from edge_camera.delivery import DeliveryWorker
from edge_camera.detector import ExportedDetector
from edge_camera.event_evidence import EventEvidence
from edge_camera.evidence import ffmpeg_binary
from edge_camera.geometry import CameraGeometry
from edge_camera.heartbeat import Heartbeat
from edge_camera.metrics import linux_metrics
from edge_camera.pipeline import ModelJudge, NodePipeline
from edge_camera.ppe_model import PPEModel
from edge_camera.uploader import UploadQueue


def run_source(
    capture,
    pipeline: NodePipeline,
    cfg: dict,
    output: Path,
    *,
    live: bool = False,
    source_fps: float | None = None,
    seconds: float | None = None,
    delivery: DeliveryWorker | None = None,
    profile: bool = False,
    progress: dict | None = None,
) -> dict:
    """Capture owns fresh BGR arrays; all evidence shares those frames, without copying crops."""
    if not live and (source_fps is None or not math.isfinite(source_fps) or source_fps <= 0):
        capture.release()
        raise ValueError("recorded video must have a valid frame rate")
    streams = ExitStack()
    try:
        ffmpeg_binary()
        output.mkdir(parents=True, exist_ok=True)
        stream = streams.enter_context((output / "judgements.jsonl").open("x", encoding="utf-8"))
        metrics = (
            streams.enter_context((output / "metrics.jsonl").open("x", encoding="utf-8"))
            if profile
            else None
        )
    except BaseException:
        try:
            streams.close()
        finally:
            capture.release()
        raise
    evidence = EventEvidence(cfg, pipeline.alerts.clock_start, output, delivery)
    processed, index, next_time = 0, 0, 0.0
    began = time.perf_counter()
    sampled_at, sampled_frames = began, 0
    interrupted = False
    delivery_started = False

    def sample(now: float, phase: str) -> None:
        nonlocal sampled_at, sampled_frames
        if metrics is None:
            return
        metrics.write(
            json.dumps(
                {
                    "phase": phase,
                    "seconds": now - began,
                    "processed_frames": processed,
                    "interval_fps": (
                        (processed - sampled_frames) / (now - sampled_at)
                        if phase == "capture" and now > sampled_at
                        else None
                    ),
                    "collecting_events": len(evidence.pending),
                    "queued_clips": len(evidence.jobs),
                    "encoder_waits": evidence.encoder_waits,
                    "evidence_dropped": len(evidence.dropped),
                    **linux_metrics(),
                }
            )
            + "\n"
        )
        metrics.flush()
        sampled_at, sampled_frames = now, processed

    try:
        if delivery:
            delivery.start()
            delivery_started = True
        while True:
            elapsed = time.perf_counter() - began
            if seconds is not None and (elapsed if live else index / source_fps) >= seconds:
                break
            if live and elapsed < next_time:
                time.sleep(min(next_time - elapsed, 1 / cfg["node"]["target_fps"]))
                continue
            ok, frame = capture.read()
            if not ok:
                if live:
                    raise OSError("camera stopped returning frames")
                break
            t = time.perf_counter() - began if live else index / source_fps
            current = index
            index += 1
            if not live and t + 1e-9 < next_time:
                continue
            next_time = t + 1 / cfg["node"]["target_fps"]
            result = pipeline.process(frame, t, current)
            evidence.step(result, frame)
            stream.write(
                json.dumps(
                    {
                        "frame": current,
                        "seconds": t,
                        "people": result.judgements(),
                        "events": [o.event.event_id for o in result.outputs if o.kind == "new"],
                    }
                )
                + "\n"
            )
            stream.flush()
            processed += 1
            if progress is not None:
                progress["frames"] = processed
            if metrics is not None and (now := time.perf_counter()) >= sampled_at + 1:
                sample(now, "capture")
    except KeyboardInterrupt:
        interrupted = True
    finally:
        try:
            try:
                capture.release()
            finally:
                try:
                    try:
                        if processed != sampled_frames:
                            sample(time.perf_counter(), "capture")
                    finally:
                        evidence.close()
                    sample(time.perf_counter(), "drained")
                finally:
                    streams.close()
        finally:
            if delivery_started:
                delivery.close()
    if not processed:
        raise ValueError("source contained no processable frames")
    elapsed = time.perf_counter() - began
    summary = {
        "processed_frames": processed,
        "elapsed_seconds": elapsed,
        "processed_fps": processed / elapsed if elapsed > 0 else None,
        "live": live,
        "ppe_evaluated": True,
        "interrupted": interrupted,
        "events": evidence.written,
        "evidence_dropped": evidence.dropped,
        "encoder_waits": evidence.encoder_waits,
        "uploads_pending": len(list(delivery.queue.root.glob("*.json"))) if delivery else 0,
    }
    (output / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class CSICapture:
    def __init__(self, size: list[int]):
        from picamera2 import Picamera2

        self.camera = Picamera2()
        try:
            self.camera.configure(
                self.camera.create_video_configuration(
                    main={"size": tuple(size), "format": "RGB888"}
                )
            )  # Picamera2 RGB888 arrays are BGR.
            self.camera.start()
        except BaseException:
            self.camera.close()
            raise

    def read(self):
        return True, self.camera.capture_array("main")

    def release(self):
        self.camera.stop()
        self.camera.close()


def capture_time(value: str) -> datetime | None:
    # Compose passes an unset CAPTURE_START as "", which must reach the missing-time check.
    return datetime.fromisoformat(value) if value else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--camera", type=int, help="USB/OpenCV camera index")
    source.add_argument("--csi", action="store_true", help="native Picamera2 camera")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--ppe-model", type=Path)
    parser.add_argument("--camera-geometry", type=Path)
    parser.add_argument("--camera-id", default="cam1")
    parser.add_argument("--output", type=Path, required=True, help="fresh run directory")
    parser.add_argument(
        "--new-run", action="store_true", help="create a unique child run directory"
    )
    parser.add_argument("--seconds", type=float, help="optional run duration")
    parser.add_argument(
        "--profile", action="store_true", help="sample resource use in metrics.jsonl"
    )
    parser.add_argument(
        "--start-at",
        type=capture_time,
        help="recorded video's capture time, including timezone",
    )
    parser.add_argument("--hub-url", help="enable durable uploads to this local hub URL")
    parser.add_argument("--queue-dir", type=Path, help="override delivery.queue_dir")
    args = parser.parse_args(argv)
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be positive and finite")
    if args.start_at is not None and args.start_at.tzinfo is None:
        parser.error("--start-at requires a timezone")
    if args.video and args.hub_url and args.start_at is None:
        parser.error("recorded uploads require --start-at to preserve capture times")
    cfg = load_config(args.config)
    geometry = (
        CameraGeometry.load(
            args.camera_geometry,
            min_spread=cfg["geometry"]["calibration_min_spread"],
            image_space=cfg["geometry"]["use_image_space_zones"],
        )
        if args.camera_geometry
        else None
    )
    detector = ExportedDetector(args.model or cfg["detector"]["model"], cfg["detector"])
    judge = ModelJudge(
        PPEModel(args.ppe_model or cfg["ppe"]["model"], threads=cfg["detector"]["threads"]), cfg
    )
    delivery = (
        DeliveryWorker(
            UploadQueue(args.queue_dir or Path(cfg["delivery"]["queue_dir"]), args.hub_url),
            cfg["delivery"]["retry_seconds"],
        )
        if args.hub_url
        else None
    )
    if args.csi:
        capture = CSICapture(cfg["node"]["camera_size"])
    else:
        capture = cv2.VideoCapture(str(args.video) if args.video else args.camera)
        if not capture.isOpened():
            capture.release()
            raise OSError("cannot open camera/video source")
        if not args.video:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["node"]["camera_size"][0])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["node"]["camera_size"][1])
    logging.basicConfig(level=logging.INFO)
    start = args.start_at or datetime.now(UTC)
    pipeline = NodePipeline(cfg, detector, judge, geometry, args.camera_id, start)
    output = (
        args.output / f"{start:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}" if args.new_run else args.output
    )

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    progress: dict = {"frames": 0}
    heartbeat = (
        Heartbeat(
            args.hub_url,
            args.camera_id,
            "video" if args.video else "csi" if args.csi else "usb",
            cfg["delivery"]["heartbeat_seconds"],
            progress,
        ).start()
        if args.hub_url
        else None
    )
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        result = run_source(
            capture,
            pipeline,
            cfg,
            output,
            live=not bool(args.video),
            source_fps=capture.get(cv2.CAP_PROP_FPS) if args.video else None,
            seconds=args.seconds,
            delivery=delivery,
            profile=args.profile,
            progress=progress,
        )
    finally:
        signal.signal(signal.SIGTERM, previous)
        if heartbeat:
            heartbeat.close()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
