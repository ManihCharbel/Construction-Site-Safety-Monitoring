"""Persistence vote: confirms a violation seen at the same place in most recent checks
(doc 2.4, D10).

There is no tracker, so nobody has an ID. A check joins the place whose most recent box it
overlaps, per event type; comparing with the most recent box lets a place follow a worker
who walks slowly. A violation is confirmed when a place holds `required_flags` flags among
its last `window_checks` checks, none older than `max_window_seconds`. Checks are counted,
not frames, because the crop cap means a worker is not judged in every frame.

Nothing outlives the window: once a place's checks are all too old it is forgotten. A
violation that goes on keeps confirming; merging those and the cooldown belong to the rules
engine (doc 2.6).
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from edge_camera.schema import Box, Check, Confirmation, EventType


class PersistenceVote:
    def __init__(self, cfg: dict[str, Any]) -> None:
        vote = cfg["vote"]
        self.window = vote["window_checks"]
        self.required = vote["required_flags"]
        self.max_age = vote["max_window_seconds"]
        self.same_place_iou = vote["same_place_iou"]
        self._places: dict[EventType, list[deque[Check]]] = defaultdict(list)

    def add(self, check: Check) -> Confirmation | None:
        """Record one check; checks must arrive in time order. Returns a confirmation when
        this check is a flag that brings its place to `required_flags`."""
        self.expire(check.time)
        places = self._places[check.event_type]
        place = self._match(places, check.box)
        if place is None:
            place = deque(maxlen=self.window)
            places.append(place)
        if place and place[-1].time == check.time:
            # Two overlapping boxes in one frame are one place (doc 2.4: flags that
            # overlap count as one violation), so the frame gives that place one check:
            # a flag, with the flagged worker's box, if either box was flagged.
            last = place.pop()
            if last.flagged and not check.flagged:
                check = last
        place.append(check)
        if not check.flagged:
            return None
        flags = [c for c in place if c.flagged]
        if len(flags) < self.required:
            return None
        return Confirmation(check.event_type, check.box, flags[0].time, check.time)

    def expire(self, now: float) -> None:
        """Forget checks older than the window, and places left empty. Called by `add`;
        call it on frames with no checks too, so nothing is kept longer than needed."""
        for event_type, places in self._places.items():
            for place in places:
                while place and now - place[0].time > self.max_age:
                    place.popleft()
            self._places[event_type] = [p for p in places if p]

    def _match(self, places: list[deque[Check]], box: Box) -> deque[Check] | None:
        best, best_iou = None, self.same_place_iou
        for place in places:
            iou = place[-1].box.iou(box)
            if iou >= best_iou:
                best, best_iou = place, iou
        return best
