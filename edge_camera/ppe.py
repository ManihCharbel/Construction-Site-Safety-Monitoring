"""PPE decision for one worker crop (doc 2.3, D7, D8).

Pure logic: no model and no image. The candidate scoring (eval/ppe_candidates.py) uses the same
crop and rule, so the node runs what was measured. S2-3 adds the batched model pass.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from edge_camera.schema import Box, PPEState

# What a PPE model's class can mean to the rule. Models name these differently, and some lack
# one: SH17 has no "no helmet" class but a "head" class, and no "no vest" class at all.
ITEMS = ("helmet", "no_helmet", "head", "vest", "no_vest", "person")


@dataclass(frozen=True, slots=True)
class PPEBox:
    """One box from the PPE model, in crop pixels, with its class mapped to an item."""

    item: str
    box: Box
    confidence: float


def item_names(names: Sequence[str], classes: Mapping[str, Sequence[str]]) -> dict[int, str]:
    """Model class index to item, from a map such as {"helmet": ["Hardhat"]}. Unmapped classes
    (gloves, masks, cones) are dropped."""
    unknown = sorted(set(classes) - set(ITEMS))
    if unknown:
        raise ValueError(f"unknown PPE items {unknown}; allowed {list(ITEMS)}")
    by_name = {name: item for item, listed in classes.items() for name in listed}
    missing = sorted(set(by_name) - set(names))
    if missing:
        raise ValueError(f"PPE model has no classes {missing}")
    return {i: by_name[name] for i, name in enumerate(names) if name in by_name}


def crop_region(box: Box, padding: float, width: int, height: int) -> Box:
    """The worker's box grown by `padding` of its width and height in all, half on each side,
    clipped to the frame, so helmet tops and vest edges are not cut off."""
    dx, dy = box.width * padding / 2, box.height * padding / 2
    return Box(
        max(0.0, box.x1 - dx),
        max(0.0, box.y1 - dy),
        min(float(width), box.x2 + dx),
        min(float(height), box.y2 + dy),
    )


def _state(wearing: bool, not_wearing: bool) -> PPEState:
    if wearing == not_wearing:
        return PPEState.CANT_TELL
    return PPEState.WEARING if wearing else PPEState.NOT_WEARING


def decide(
    boxes: Sequence[PPEBox], worker: Box, ppe: Mapping[str, Any]
) -> tuple[PPEState, PPEState]:
    """Helmet and vest state of one worker; `ppe` is the config section.

    `worker` is the detector's box in the same crop pixels as `boxes`. A PPE box counts only if
    it is confident and its centre lies inside the worker's own box: in the head region for
    helmets, in the torso band for vests. A neighbour's helmet in the padding, or a helmet held
    in the hand or clipped to a belt, does not count (doc 2.3, worn not present). Evidence both
    ways, or none, is can't tell, and the vote waits for a better view.

    An alarm that rests on something missing (a bare head, a missing vest) is blocked by even a
    weak helmet or vest box (ppe.weak_box_confidence), which then gives can't tell: SH17 boxes
    helmeted heads as heads too and often finds the helmet only weakly.
    """
    top, h = worker.y1, worker.height
    head = (top, top + ppe["head_region_fraction"] * h)
    torso = (top + ppe["torso_region"][0] * h, top + ppe["torso_region"][1] * h)
    whole = (top, worker.y2)

    def seen(item: str, band: tuple[float, float], confidence: float | None = None) -> bool:
        floor = ppe["min_box_confidence"] if confidence is None else confidence
        for b in boxes:
            cx, cy = (b.box.x1 + b.box.x2) / 2, (b.box.y1 + b.box.y2) / 2
            if (
                b.item == item
                and b.confidence >= floor
                and worker.x1 <= cx <= worker.x2
                and band[0] <= cy <= band[1]
            ):
                return True
        return False

    weak = ppe["weak_box_confidence"]
    bare_head = seen("head", head) and not seen("helmet", head, weak)
    helmet_state = _state(seen("helmet", head), seen("no_helmet", head) or bare_head)
    vest = seen("vest", torso)
    no_vest = seen("no_vest", torso)
    if ppe["missing_vest_means_not_wearing"] and not no_vest and not seen("vest", torso, weak):
        # For models with no "no vest" class: the PPE model sees this person but finds no vest.
        no_vest = seen("person", whole)
    return helmet_state, _state(vest, no_vest)
