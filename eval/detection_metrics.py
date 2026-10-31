"""Detector metrics on boxes: precision, recall, F1, AP and mAP, recall by object size, and a
confusion matrix. Pure numpy, no model, so the fine-tuned detector, the teacher and the
zero-shot baseline are all scored by the same rules.

Matching follows COCO: within one image and class, predictions are taken in descending
confidence and each one claims the unmatched ground-truth box it overlaps most, if that
overlap is at least the IoU threshold. Ground-truth boxes marked `ignore` (classes the model
cannot know, such as skid steers) absorb predictions without counting them as false alarms
and are never counted as misses.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from math import sqrt

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)
# COCO's size groups, applied at the detector's input size: what the model actually sees.
SMALL_AREA, MEDIUM_AREA = 32**2, 96**2
BACKGROUND = "background"


@dataclass(frozen=True, slots=True)
class Box:
    cls: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0
    ignore: bool = False

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass(slots=True)
class ImageBoxes:
    """One image: ground truth and predictions in pixels of the original image, plus the
    scale from original pixels to the detector input (input size / longest side)."""

    gt: list[Box]
    pred: list[Box]
    scale: float = 1.0


def iou_matrix(a: list[Box], b: list[Box]) -> np.ndarray:
    if not a or not b:
        return np.zeros((len(a), len(b)))
    A = np.array([[x.x1, x.y1, x.x2, x.y2] for x in a])
    B = np.array([[x.x1, x.y1, x.x2, x.y2] for x in b])
    iw = np.clip(
        np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None
    )
    ih = np.clip(
        np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None
    )
    inter = iw * ih
    area_a = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    area_b = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-12)


def size_group(box: Box, scale: float) -> str:
    area = box.area * scale * scale
    return "small" if area < SMALL_AREA else "medium" if area < MEDIUM_AREA else "large"


def match(gt: list[Box], pred: list[Box], iou_thr: float) -> tuple[list[int | None], list[bool]]:
    """Match one image's predictions of one class to its ground truth of that class.
    Returns, per prediction, the index of the matched ground-truth box (or None), and per
    prediction whether it landed on an ignored box (neither a hit nor a false alarm)."""
    matched: list[int | None] = [None] * len(pred)
    on_ignore = [False] * len(pred)
    if not pred or not gt:
        return matched, on_ignore
    ious = iou_matrix(pred, gt)
    ignore = np.array([g.ignore for g in gt])
    free = ~ignore
    for i in sorted(range(len(pred)), key=lambda i: -pred[i].conf):
        row = np.where(free, ious[i], -1.0)
        j = int(row.argmax())
        if row[j] >= iou_thr:
            free[j] = False
            matched[i] = j
        elif ignore.any() and ious[i][ignore].max() >= iou_thr:
            on_ignore[i] = True
    return matched, on_ignore


def average_precision(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> float:
    """COCO 101-point interpolated AP from per-prediction hit flags and confidences."""
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    order = np.argsort(-conf, kind="stable")
    tp = tp[order].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, points, side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(slots=True)
class ClassResult:
    gt: int = 0
    tp: int = 0
    fp: int = 0
    ap50: float = float("nan")
    ap50_95: float = float("nan")
    gt_by_size: dict[str, int] = field(
        default_factory=lambda: {"small": 0, "medium": 0, "large": 0}
    )
    tp_by_size: dict[str, int] = field(
        default_factory=lambda: {"small": 0, "medium": 0, "large": 0}
    )

    @property
    def fn(self) -> int:
        return self.gt - self.tp

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / self.gt if self.gt else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r > 0 else 0.0


def evaluate(images: list[ImageBoxes], classes: list[str], conf_thr: float) -> dict:
    """All metrics. AP uses every prediction; precision, recall, F1, size recall and the
    confusion matrix use only predictions at or above `conf_thr` (the operating point)."""
    res = {c: ClassResult() for c in classes}
    hits: dict[tuple[str, float], list[tuple[float, bool]]] = defaultdict(list)
    confusion: dict[tuple[str, str], int] = defaultdict(int)
    for im in images:
        for c in classes:
            gt = [g for g in im.gt if g.cls == c or g.ignore]
            pred = [p for p in im.pred if p.cls == c]
            real = [g for g in gt if not g.ignore and g.cls == c]
            res[c].gt += len(real)
            for g in real:
                res[c].gt_by_size[size_group(g, im.scale)] += 1
            gt_c = [
                g if g.cls == c else Box(g.cls, g.x1, g.y1, g.x2, g.y2, ignore=True) for g in gt
            ]
            for t in IOU_THRESHOLDS:
                matched, on_ignore = match(gt_c, pred, float(t))
                for p, m, ig in zip(pred, matched, on_ignore, strict=True):
                    if not ig:
                        hits[(c, float(t))].append((p.conf, m is not None))
            op = [p for p in pred if p.conf >= conf_thr]
            matched, on_ignore = match(gt_c, op, 0.5)
            for m, ig in zip(matched, on_ignore, strict=True):
                if m is not None:
                    res[c].tp += 1
                    res[c].tp_by_size[size_group(gt_c[m], im.scale)] += 1
                elif not ig:
                    res[c].fp += 1
        _confusion(im, conf_thr, confusion)
    for c in classes:
        aps = []
        for t in IOU_THRESHOLDS:
            h = hits[(c, float(t))]
            tp = np.array([x[1] for x in h], dtype=bool)
            conf = np.array([x[0] for x in h])
            aps.append(average_precision(tp, conf, res[c].gt))
        res[c].ap50, res[c].ap50_95 = aps[0], float(np.mean(aps))
    return _summary(res, confusion, conf_thr)


def _confusion(im: ImageBoxes, conf_thr: float, out: dict) -> None:
    """Class-agnostic matching at IoU 0.5: which predicted class each real box got."""
    gt = [g for g in im.gt if not g.ignore]
    ign = [g for g in im.gt if g.ignore]
    pred = sorted((p for p in im.pred if p.conf >= conf_thr), key=lambda p: -p.conf)
    ious = iou_matrix(pred, gt)
    ious_ign = iou_matrix(pred, ign)
    taken = [False] * len(gt)
    for i, p in enumerate(pred):
        j = max(
            (j for j in range(len(gt)) if not taken[j] and ious[i, j] >= 0.5),
            key=lambda j: ious[i, j],
            default=None,
        )
        if j is not None:
            taken[j] = True
            out[(gt[j].cls, p.cls)] += 1
        elif not (len(ign) and ious_ign[i].max() >= 0.5):
            out[(BACKGROUND, p.cls)] += 1
    for j, g in enumerate(gt):
        if not taken[j]:
            out[(g.cls, BACKGROUND)] += 1


def _summary(res: dict[str, ClassResult], confusion: dict, conf_thr: float) -> dict:
    present = [c for c, r in res.items() if r.gt > 0]
    tp = sum(r.tp for r in res.values())
    fp = sum(r.fp for r in res.values())
    gt = sum(r.gt for r in res.values())
    by_size = {
        s: [sum(r.tp_by_size[s] for r in res.values()), sum(r.gt_by_size[s] for r in res.values())]
        for s in ("small", "medium", "large")
    }
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / gt if gt else float("nan")

    def rnd(x):
        return None if x != x else round(float(x), 4)

    return {
        "operating_confidence": conf_thr,
        "overall": {
            "gt_boxes": gt,
            "tp": tp,
            "fp": fp,
            "fn": gt - tp,
            "precision": rnd(p),
            "recall": rnd(r),
            "recall_95ci": [rnd(x) for x in wilson(tp, gt)],
            "f1": rnd(2 * p * r / (p + r)) if tp else 0.0,
            "map50": rnd(np.nanmean([res[c].ap50 for c in present])) if present else None,
            "map50_95": rnd(np.nanmean([res[c].ap50_95 for c in present])) if present else None,
            "recall_by_size": {
                s: {
                    "recall": rnd(k / n) if n else None,
                    "gt": n,
                    "recall_95ci": [rnd(x) for x in wilson(k, n)],
                }
                for s, (k, n) in by_size.items()
            },
        },
        "per_class": {
            c: {
                "gt": x.gt,
                "tp": x.tp,
                "fp": x.fp,
                "fn": x.fn,
                "precision": rnd(x.precision),
                "recall": rnd(x.recall),
                "f1": rnd(x.f1),
                "ap50": rnd(x.ap50),
                "ap50_95": rnd(x.ap50_95),
                "recall_by_size": {
                    s: (rnd(x.tp_by_size[s] / x.gt_by_size[s]) if x.gt_by_size[s] else None)
                    for s in ("small", "medium", "large")
                },
                "gt_by_size": x.gt_by_size,
            }
            for c, x in res.items()
        },
        "confusion": {f"{g} -> {p}": n for (g, p), n in sorted(confusion.items())},
    }
