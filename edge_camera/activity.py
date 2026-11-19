"""Fixed-location frame differencing inside each current machine box."""

from collections import deque
from math import ceil, floor, isfinite

import cv2
import numpy as np

from edge_camera.schema import Detection


class MachineActivity:
    def __init__(self, window_seconds: float, minimum_change: float, sample_fps: float) -> None:
        if not isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("activity_window_seconds must be positive and finite")
        if not isfinite(minimum_change) or not 0 < minimum_change <= 1:
            raise ValueError("activity_min_change must be in (0, 1]")
        if not isfinite(sample_fps) or sample_fps <= 0:
            raise ValueError("sample frame rate must be positive and finite")
        self.window = window_seconds
        self.minimum = minimum_change
        self.history: deque[tuple[float, np.ndarray]] = deque(
            maxlen=ceil(window_seconds * sample_fps)
        )
        self.previous_time = None

    def update(
        self, frame: np.ndarray, seconds: float, detections: list[Detection]
    ) -> list[Detection]:
        if (
            not isfinite(seconds)
            or seconds < 0
            or (self.previous_time is not None and seconds <= self.previous_time)
        ):
            raise ValueError("frame times must be finite, nonnegative and strictly increasing")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.history and self.history[-1][1].shape != gray.shape:
            raise ValueError("camera changed frame dimensions")
        self.previous_time = seconds
        while self.history and seconds - self.history[0][0] > self.window:
            self.history.popleft()
        height, width = gray.shape
        active = []
        for machine in (d for d in detections if not d.is_person):
            box = machine.box
            x1, y1 = floor(box.x1), floor(box.y1)
            x2, y2 = min(width, ceil(box.x2)), min(height, ceil(box.y2))
            if x1 >= x2 or y1 >= y2:
                continue
            current = gray[y1:y2, x1:x2]
            for _, reference in self.history:
                difference = cv2.absdiff(current, reference[y1:y2, x1:x2])
                if cv2.mean(difference)[0] / 255 >= self.minimum:
                    active.append(machine)
                    break
        self.history.append((seconds, gray))
        return active
