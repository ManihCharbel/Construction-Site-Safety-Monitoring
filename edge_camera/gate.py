"""Quality gate: picks the people clear enough to judge for PPE in this frame (doc 2.2, D6).

Each person is judged on their own, never the frame as a whole: on a busy site some pair of
workers almost always overlaps, so a frame-level rule would discard nearly every frame. A
person who fails is simply judged again in a later frame.

Who stands in front is told by the bottom edge of the boxes: with a camera above head
height, the worker whose box ends lower in the image is closer. Only the worker behind is
penalised for an overlap.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from edge_camera.schema import Box, Detection, GateReason, GateResult


def covered_fraction(region: Box, blockers: list[Box]) -> float:
    """Share of `region` covered by the union of `blockers`.

    A union, not a sum, so two blockers over the same spot are not counted twice. The
    overlaps are cut into a grid on their own edges; each cell is either covered or not.
    """
    parts = [p for b in blockers if (p := region.intersection(b)) is not None]
    if not parts:
        return 0.0
    xs = sorted({v for p in parts for v in (p.x1, p.x2)})
    ys = sorted({v for p in parts for v in (p.y1, p.y2)})
    covered = 0.0
    for x1, x2 in zip(xs, xs[1:], strict=False):
        for y1, y2 in zip(ys, ys[1:], strict=False):
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if any(p.x1 <= cx < p.x2 and p.y1 <= cy < p.y2 for p in parts):
                covered += (x2 - x1) * (y2 - y1)
    return covered / region.area


class QualityGate:
    """Holds only the rotation position for the crop cap; no per-worker state (D5)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        gate = cfg["quality_gate"]
        self.max_occlusion = gate["max_occlusion_fraction"]
        self.min_height = gate["min_box_height_px"]
        self.min_confidence = gate["min_confidence"]
        self.require_head = gate["require_head_in_view"]
        self.max_crops = gate["max_crops_per_frame"]
        self._next = 0

    def judge(self, detections: list[Detection]) -> list[GateResult]:
        """One result per person in the frame, in input order. Machines are ignored."""
        people = [d for d in detections if d.is_person]
        results = [self._check(d, people) for d in people]
        return self._cap(results)

    def _check(self, person: Detection, people: list[Detection]) -> GateResult:
        box = person.box
        in_front = [p.box for p in people if p is not person and p.box.y2 > box.y2]
        occlusion = covered_fraction(box, in_front)
        if person.confidence < self.min_confidence:
            reason = GateReason.LOW_CONFIDENCE
        elif box.height < self.min_height:
            reason = GateReason.TOO_SMALL
        elif occlusion > self.max_occlusion:
            reason = GateReason.OCCLUDED
        elif self.require_head and box.y1 <= 0:
            # Cut by the top of the image: the head may be outside the frame. A head hidden
            # by someone in front needs no check of its own: a box in front ends below this
            # one's feet, so it never covers more of the head band than of the whole box,
            # and the occlusion rule has already caught it.
            reason = GateReason.HEAD_NOT_IN_VIEW
        else:
            reason = None
        return GateResult(person, occlusion, reason)

    def _cap(self, results: list[GateResult]) -> list[GateResult]:
        """Keep at most `max_crops` passing people, in rotating order.

        Passing people are ordered left to right and a window of `max_crops` moves along
        that order each frame, so in a crowd everyone gets a turn within a few frames
        without anyone being tracked.
        """
        passing = [i for i, r in enumerate(results) if r.passed]
        if len(passing) <= self.max_crops:
            return results
        passing.sort(key=lambda i: (results[i].detection.box.x1, results[i].detection.box.y1))
        start = self._next % len(passing)
        chosen = {passing[(start + k) % len(passing)] for k in range(self.max_crops)}
        self._next = start + self.max_crops
        return [
            r if i in chosen or not r.passed else replace(r, reason=GateReason.DEFERRED)
            for i, r in enumerate(results)
        ]
