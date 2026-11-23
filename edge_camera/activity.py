"""Fixed-location frame differencing inside each current machine box."""

from collections import deque
from math import ceil, floor, isfinite

import cv2
import numpy as np

from edge_camera.schema import Box, Detection

Region = tuple[int, int, int, int]


def visible_mask(region: Region, people: list[Box]) -> np.ndarray:
    """255 where the machine region is not covered by a person box, 0 where it is."""
    x1, y1, x2, y2 = region
    mask = np.full((y2 - y1, x2 - x1), 255, np.uint8)
    for box in people:
        left, top = max(x1, floor(box.x1)), max(y1, floor(box.y1))
        right, bottom = min(x2, ceil(box.x2)), min(y2, ceil(box.y2))
        if left < right and top < bottom:
            mask[top - y1 : bottom - y1, left - x1 : right - x1] = 0
    return mask


class MachineActivity:
    def __init__(
        self, window_seconds: float, minimum_change: float, minimum_visible: float
    ) -> None:
        if not isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("activity_window_seconds must be positive and finite")
        if not isfinite(minimum_change) or not 0 < minimum_change <= 1:
            raise ValueError("activity_min_change must be in (0, 1]")
        if not isfinite(minimum_visible) or not 0 < minimum_visible <= 1:
            raise ValueError("activity_min_visible_fraction must be in (0, 1]")
        self.window = window_seconds
        self.minimum = minimum_change
        self.minimum_visible = minimum_visible
        # Trimmed by time only: a cap by frame count would shorten the window whenever
        # frames arrive faster than the node's target rate (replays, other configs).
        self.history: deque[tuple[float, np.ndarray, list[Box]]] = deque()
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
        people = [d.box for d in detections if d.is_person]
        active = []
        for machine in (d for d in detections if not d.is_person):
            box = machine.box
            region = (
                floor(box.x1),
                floor(box.y1),
                min(width, ceil(box.x2)),
                min(height, ceil(box.y2)),
            )
            x1, y1, x2, y2 = region
            if x1 >= x2 or y1 >= y2:
                continue
            current = gray[y1:y2, x1:x2]
            visible_now = visible_mask(region, people)
            for _, reference, earlier_people in self.history:
                # A worker walking through the box changes its pixels too; only pixels free
                # of people in both frames can show that the machine itself moved.
                mask = cv2.bitwise_and(visible_now, visible_mask(region, earlier_people))
                if cv2.countNonZero(mask) < self.minimum_visible * mask.size:
                    continue
                difference = cv2.absdiff(current, reference[y1:y2, x1:x2])
                if cv2.mean(difference, mask=mask)[0] / 255 >= self.minimum:
                    active.append(machine)
                    break
        self.history.append((seconds, gray, people))
        return active
