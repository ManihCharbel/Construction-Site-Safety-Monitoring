"""Evidence I/O for already-confirmed events; this module makes no safety decisions."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from edge_camera.schema import Box, Event


def highlight(frame: np.ndarray, box: Box, label: str) -> np.ndarray:
    image = frame.copy()
    cv2.rectangle(
        image, (round(box.x1), round(box.y1)), (round(box.x2), round(box.y2)), (0, 0, 255), 2
    )
    cv2.putText(
        image,
        label,
        (round(box.x1), max(20, round(box.y1) - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2,
    )
    return image


def write_photos(
    root: Path,
    event: Event,
    frames: list[np.ndarray],
    label: str,
    *,
    boxes: list[Box] | None = None,
) -> Path:
    """Caller selects first-confirmed, clearest and last-seen frames in that order."""
    if len(frames) != 3:
        raise ValueError("evidence requires three selected frames")
    if boxes is None:
        boxes = [event.box] * len(frames)
    if len(boxes) != len(frames):
        raise ValueError("each evidence photo needs one box")
    folder = root / event.event_id
    folder.mkdir(parents=True, exist_ok=False)
    for name, frame, box in zip(
        (event.evidence.first_photo, event.evidence.clearest_photo, event.evidence.last_photo),
        frames,
        boxes,
        strict=True,
    ):
        if not cv2.imwrite(str(folder / name), highlight(frame, box, label)):
            raise OSError(f"could not encode photo: {name}")
    temporary = folder / "event.json.tmp"
    temporary.write_text(json.dumps(event.to_dict(), indent=2), encoding="utf-8")
    temporary.replace(folder / "event.json")
    return folder


def write_clip(
    folder: Path,
    event: Event,
    frames: list[np.ndarray],
    fps: float,
    label: str,
    rules: dict,
    *,
    boxes: list[Box | None] | None = None,
) -> None:
    if not frames or fps <= 0:
        raise ValueError("clip needs frames and positive fps")
    if boxes is None:
        boxes = [event.box] * len(frames)
    if len(boxes) != len(frames):
        raise ValueError("clip boxes must match the number of frames")
    h, w = frames[0].shape[:2]
    destination = folder / event.evidence.clip
    if destination.exists():
        raise FileExistsError(destination)
    descriptor, name = tempfile.mkstemp(prefix=".encoding-", suffix=".mp4", dir=folder)
    os.close(descriptor)
    temporary = Path(name)
    try:
        # MPEG-4 Part 2 (OpenCV mp4v) is not a dependable phone-browser codec.
        # Software H.264/yuv420p needs no Pi hardware encoder; faststart serves over HTTP.
        threads = rules.get("clip_threads")
        command = [
            ffmpeg_binary(),
            "-hide_banner",
            "-loglevel",
            "error",
            *(["-filter_threads", str(threads)] if threads is not None else []),
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            f"{w}x{h}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            *(["-threads", str(threads)] if threads is not None else []),
            "-preset",
            rules["clip_preset"],
            "-crf",
            str(rules["clip_crf"]),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temporary),
        ]
        with tempfile.TemporaryFile() as errors:
            with subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors
            ) as process:
                try:
                    for frame, box in zip(frames, boxes, strict=True):
                        if frame.shape[:2] != (h, w):
                            raise ValueError("clip dimensions changed")
                        image = highlight(frame, box, label) if box is not None else frame
                        process.stdin.write(memoryview(np.ascontiguousarray(image)).cast("B"))
                finally:
                    process.stdin.close()
                status = process.wait()
            if status:
                errors.seek(0)
                raise OSError(f"H.264 encoding failed: {errors.read().decode(errors='replace')}")
        if not temporary.is_file() or not temporary.stat().st_size:
            raise OSError("clip encoding produced no file")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def ffmpeg_binary() -> str:
    binary = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not binary or not Path(binary).is_file():
        raise FileNotFoundError(
            "Install FFmpeg with libx264, or set FFMPEG_BINARY to its executable"
        )
    return str(Path(binary).resolve())
