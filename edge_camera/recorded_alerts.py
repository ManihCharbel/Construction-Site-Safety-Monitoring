"""Collect and publish evidence for confirmed geometry alerts in recorded video."""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from math import ceil, floor
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from edge_camera.evidence import write_clip, write_photos
from edge_camera.geometry import CameraGeometry, GeometryFrame
from edge_camera.pipeline import AlertStage, checks_for
from edge_camera.schema import Box, Detection, Event, EventType

if TYPE_CHECKING:
    from edge_camera.uploader import UploadQueue

logger = logging.getLogger(__name__)
ZONE_TYPES = {EventType.IN_RESTRICTED_ZONE, EventType.IN_MACHINE_DANGER_ZONE}
Photo = tuple[np.ndarray, Box]


@dataclass
class PendingEvidence:
    event: Event
    deadline: float
    frames: list[np.ndarray]
    boxes: list[Box | None]
    first: Photo
    clearest: Photo
    last: Photo
    score: float = -1.0


class RecordedZoneAlerts:
    def __init__(
        self,
        camera: CameraGeometry,
        cfg: dict,
        camera_id: str,
        start: datetime,
        output: Path,
        fps: float,
        queue: UploadQueue | None,
    ) -> None:
        self.alerts = AlertStage(cfg, camera_id, start)
        self.camera = camera
        self.start = start
        self.cfg = cfg
        self.output = output
        self.fps = fps
        self.queue = queue
        self.rules = cfg["rules"]
        self.ring: deque[tuple[float, np.ndarray]] = deque()
        self.pending: dict[str, PendingEvidence] = {}
        self.written: list[dict] = []

    def step(
        self,
        t: float,
        frame: np.ndarray,
        detections: list[Detection],
        geometry: GeometryFrame,
    ) -> None:
        self.flush(t)
        window_start = t - self.rules["clip_before_seconds"]
        while self.ring and self.ring[0][0] + 1e-9 < window_start:
            self.ring.popleft()
        checks = checks_for(
            t,
            [],
            detections,
            geometry.zone_facts,
            self.camera,
            self.cfg["geometry"],
            ZONE_TYPES,
        )
        confirmations, outputs = self.alerts.step(t, checks, geometry.zone_facts)
        highlights = {}
        for confirmation, output in zip(confirmations, outputs, strict=True):
            event = output.event
            box = confirmation.box
            photo = (frame, box)
            if output.kind == "new":
                self.pending[event.event_id] = PendingEvidence(
                    event,
                    t + self.rules["clip_after_seconds"],
                    [image for _, image in self.ring],
                    [None] * len(self.ring),
                    photo,
                    photo,
                    photo,
                )
            pending = self.pending.get(event.event_id)
            if pending is None:
                continue
            highlights[event.event_id] = box
            pending.last = photo
            pending.event = replace(pending.event, last_seen=self.start + timedelta(seconds=t))
            crop = frame[floor(box.y1) : ceil(box.y2), floor(box.x1) : ceil(box.x2)]
            if crop.size:
                score = cv2.Laplacian(crop, cv2.CV_64F).var()
                if score > pending.score:
                    pending.score = score
                    pending.clearest = photo
        for event_id, pending in self.pending.items():
            pending.frames.append(frame)
            pending.boxes.append(highlights.get(event_id))
        self.ring.append((t, frame))

    def flush(self, before: float = float("inf")) -> None:
        for event_id, pending in tuple(self.pending.items()):
            if pending.deadline + 1e-9 < before:
                self._write(pending)
                del self.pending[event_id]

    def _write(self, pending: PendingEvidence) -> None:
        event = pending.event
        label = event.type.value.replace("_", " ").capitalize()
        photos, boxes = zip(pending.first, pending.clearest, pending.last, strict=True)
        folder = write_photos(self.output, event, list(photos), label, boxes=list(boxes))
        if self.queue:
            self.queue.enqueue(folder)
            self._drain()
        begin = time.monotonic()
        write_clip(folder, event, pending.frames, self.fps, label, self.rules, boxes=pending.boxes)
        self.written.append(
            {"event_id": event.event_id, "clip_encode_ms": (time.monotonic() - begin) * 1000}
        )
        if self.queue:
            self._drain()

    def _drain(self) -> None:
        assert self.queue is not None
        for error in self.queue.drain():
            logger.warning("upload pending: %s", error)
