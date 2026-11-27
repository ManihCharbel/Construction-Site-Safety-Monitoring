"""Fixed-location frame differencing inside each current machine box."""

from collections import deque
from math import ceil, floor, isfinite

import cv2
import numpy as np

from edge_camera.schema import Box, Detection

Region = tuple[int, int, int, int]


def _pixel_bounds(box: Box, width: int, height: int) -> Region:
    return (
        floor(box.x1),
        floor(box.y1),
        ceil(min(width, box.x2)),
        ceil(min(height, box.y2)),
    )


def _visible_mask(region: Region, people: list[Region]) -> np.ndarray | None:
    """Mask covered pixels. An uncovered region needs no mask."""
    x1, y1, x2, y2 = region
    mask = None
    for person_left, person_top, person_right, person_bottom in people:
        left, top = max(x1, person_left), max(y1, person_top)
        right, bottom = min(x2, person_right), min(y2, person_bottom)
        if left < right and top < bottom:
            if mask is None:
                mask = np.full((y2 - y1, x2 - x1), 255, np.uint8)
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
        self.history: deque[tuple[float, np.ndarray, list[Region]]] = deque()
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
        people = [_pixel_bounds(d.box, width, height) for d in detections if d.is_person]
        active = []
        for machine in (d for d in detections if not d.is_person):
            region = _pixel_bounds(machine.box, width, height)
            x1, y1, x2, y2 = region
            if not self.history or x1 >= x2 or y1 >= y2:
                continue
            current = gray[y1:y2, x1:x2]
            visible_now = _visible_mask(region, people)
            minimum_visible = self.minimum_visible * current.size
            if visible_now is not None and cv2.countNonZero(visible_now) < minimum_visible:
                continue
            difference = np.empty_like(current)
            for _, reference, earlier_people in self.history:
                # A worker walking through the box changes its pixels too; only pixels free
                # of people in both frames can show that the machine itself moved.
                visible_then = _visible_mask(region, earlier_people)
                mask = visible_now
                if visible_then is not None:
                    mask = (
                        visible_then
                        if visible_now is None
                        else cv2.bitwise_and(visible_now, visible_then)
                    )
                    if cv2.countNonZero(mask) < minimum_visible:
                        continue
                cv2.absdiff(current, reference[y1:y2, x1:x2], dst=difference)
                if cv2.mean(difference, mask=mask)[0] / 255 >= self.minimum:
                    active.append(machine)
                    break
        self.history.append((seconds, gray, people))
        return active
