"""Bounded evidence collection for the existing NodePipeline, without worker IDs."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from logging import getLogger
from pathlib import Path

import cv2
import numpy as np

from edge_camera.delivery import DeliveryWorker
from edge_camera.evidence import write_clip, write_photos
from edge_camera.pipeline import FrameResult
from edge_camera.schema import Box, Event

log = getLogger(__name__)


@dataclass
class Sample:
    time: float
    image: np.ndarray
    box: Box | None = None


@dataclass
class Pending:
    event: Event
    deadline: float
    samples: list[Sample]
    first: Sample
    clearest: Sample
    last: Sample
    sharpness: float = -1.0


def clip_samples(samples: list[Sample], fps: float) -> tuple[list[np.ndarray], list[Box | None]]:
    """Preserve elapsed capture time even when inference processes fewer than target FPS."""
    images, boxes = [], []
    index = 0
    count = round((samples[-1].time - samples[0].time) * fps) + 1
    for tick in range(max(1, count)):
        t = samples[0].time + tick / fps
        while index + 1 < len(samples) and samples[index + 1].time <= t + 1e-9:
            index += 1
        images.append(samples[index].image)
        boxes.append(samples[index].box)
    return images, boxes


@dataclass
class EventEvidence:
    cfg: dict
    start: datetime
    root: Path
    delivery: DeliveryWorker | None = None
    ring: deque[Sample] = field(default_factory=deque, init=False)
    pending: dict[str, Pending] = field(default_factory=dict, init=False)
    jobs: list[Future] = field(default_factory=list, init=False)
    written: list[str] = field(default_factory=list, init=False)
    encoder_waits: int = field(default=0, init=False)
    dropped: list[str] = field(default_factory=list, init=False)
    failures: list[Exception] = field(default_factory=list, init=False)
    submitted: set[int] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evidence")
        settings = self.cfg["node"]
        self.max_queued_clips = settings.get("max_queued_clips", settings["max_pending_events"])

    def _check_jobs(self, *, strict: bool = True) -> None:
        for job in tuple(self.jobs):
            if job.done():
                self.jobs.remove(job)
                try:
                    self.written.append(job.result())
                except Exception as exc:
                    self.failures.append(exc)
        if strict and self.failures:
            raise self.failures[0]  # Encoding failures must never be silent.

    def _submit(self, pending: Pending, *, strict: bool = True) -> None:
        self._check_jobs(strict=strict)
        if len(self.jobs) >= self.max_queued_clips:
            # Buffers for still-collecting events overlap in time. Completed jobs can
            # pin disjoint histories, so bound that queue separately from event count.
            self.encoder_waits += 1
            log.warning("evidence encoder backlog reached %d clips; waiting", self.max_queued_clips)
            wait([self.jobs[0]])
            self._check_jobs(strict=strict)
        self.jobs.append(self.writer.submit(self._write, pending))
        # SIGTERM can interrupt step() before the pending entry is removed; close() must
        # not write the same event folder twice.
        self.submitted.add(id(pending))

    def step(self, result: FrameResult, frame: np.ndarray) -> None:
        self._check_jobs()
        t = result.t
        for key, pending in tuple(self.pending.items()):
            if pending.deadline < t - 1e-9:
                self._submit(pending)
                del self.pending[key]
        before = self.cfg["rules"]["clip_before_seconds"]
        while self.ring and self.ring[0].time < t - before - 1e-9:
            self.ring.popleft()
        highlights = {}
        for confirmation, output in zip(result.confirmations, result.outputs, strict=True):
            event = output.event
            sample = Sample(t, frame, confirmation.box)
            if output.kind == "new":
                if len(self.pending) + len(self.jobs) >= self.cfg["node"]["max_pending_events"]:
                    # Stopping the node would also stop detecting every later violation.
                    log.error(
                        "evidence capacity reached; no evidence for %s. "
                        "Increase node.max_pending_events",
                        event.event_id,
                    )
                    self.dropped.append(event.event_id)
                    continue
                self.pending[event.event_id] = Pending(
                    event,
                    t + self.cfg["rules"]["clip_after_seconds"],
                    list(self.ring),
                    sample,
                    sample,
                    sample,
                )
            pending = self.pending.get(event.event_id)
            if pending is None:
                continue  # Later merges do not rewrite already-delivered evidence.
            highlights[event.event_id] = confirmation.box
            pending.last = sample
            pending.event = replace(pending.event, last_seen=self.start + timedelta(seconds=t))
            b = confirmation.box
            crop = frame[int(b.y1) : int(np.ceil(b.y2)), int(b.x1) : int(np.ceil(b.x2))]
            score = float(cv2.Laplacian(crop, cv2.CV_64F).var()) if crop.size else -1
            if score > pending.sharpness:
                pending.clearest, pending.sharpness = sample, score
        for key, pending in self.pending.items():
            pending.samples.append(Sample(t, frame, highlights.get(key)))
        self.ring.append(Sample(t, frame))

    def _write(self, pending: Pending) -> str:
        event = pending.event
        photos = [pending.first, pending.clearest, pending.last]
        label = event.type.value.replace("_", " ").capitalize()
        folder = write_photos(
            self.root, event, [s.image for s in photos], label, boxes=[s.box for s in photos]
        )
        if self.delivery:
            self.delivery.queue.enqueue(folder)
            self.delivery.wake()  # Photos are deliverable before clip encoding starts.
        images, boxes = clip_samples(pending.samples, self.cfg["node"]["target_fps"])
        write_clip(
            folder,
            event,
            images,
            self.cfg["node"]["target_fps"],
            label,
            self.cfg["rules"],
            boxes=boxes,
        )
        if self.delivery:
            self.delivery.wake()
        return event.event_id

    def close(self) -> None:
        try:
            # Write every confirmed event before reporting an earlier job's failure.
            for pending in self.pending.values():
                if id(pending) not in self.submitted:
                    self._submit(pending, strict=False)
            self.pending.clear()
            self.writer.shutdown(wait=True)
            self._check_jobs()
        finally:
            self.writer.shutdown(wait=True)
