"""Batched PPE model pass on padded worker crops (doc 2.3, D7). ONNX Runtime only.

The model is an off-the-shelf PPE detector exported to ONNX with a JSON manifest next to it:
`names` (model classes in order), `classes` (rule item -> model class names, as in
eval/ppe_candidates.yaml), `input_size`, `input_name`, `output_name`, `output_layout` (`raw`,
the Ultralytics (4 + classes) x anchors head, or `raw+mask32` with a segmentation head's mask
coefficients after the classes, which are ignored) and `sha256`. Crops are letterboxed to the
input size, run in one batch, and the boxes come back in crop pixels for edge_camera/ppe.py's
rule.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from edge_camera.detector import letterbox, suppress
from edge_camera.ppe import PPEBox, item_names
from edge_camera.schema import Box

# Boxes below this never reach the rule's weakest threshold (ppe.weak_box_confidence).
FLOOR = 0.05


class PPEModel:
    def __init__(self, model: str | Path, threads: int = 4, nms_iou: float = 0.6) -> None:
        import onnxruntime as ort

        self.path = Path(model)
        self.meta = json.loads(self.path.with_suffix(".json").read_text(encoding="utf-8"))
        expected = self.meta.get("sha256")
        if expected:
            with self.path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"PPE model checksum mismatch: {self.path.name}")
        self.names = self.meta["names"]
        self.items = item_names(self.names, self.meta["classes"])
        self.size = self.meta["input_size"]
        self.nms_iou = nms_iou
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(self.path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        shape = self.session.get_inputs()[0].shape
        self.fixed_batch = shape[0] if isinstance(shape[0], int) else None

    def detect(self, images: list[np.ndarray], size: int | None = None) -> list[list[PPEBox]]:
        """PPE boxes per image, in that image's pixels, at confidence FLOOR and above."""
        if not images:
            return []
        size = size or self.size
        results = []
        step = self.fixed_batch or len(images)
        tensors = np.empty((step, 3, size, size), dtype=np.float32)
        for start in range(0, len(images), step):
            chunk = images[start : start + step]
            placements = []
            for i, img in enumerate(chunk):
                tensors[i], scale, left, top = letterbox(img, size)
                placements.append((scale, left, top))
            if len(chunk) < step:
                tensors[len(chunk) :] = 0
            out = self.session.run([self.meta["output_name"]], {self.meta["input_name"]: tensors})[
                0
            ]
            for row, placement, img in zip(out[: len(chunk)], placements, chunk, strict=True):
                results.append(self._boxes(row, placement, img.shape[:2]))
        return results

    def _boxes(
        self, out: np.ndarray, placement: tuple[float, int, int], shape: tuple[int, int]
    ) -> list[PPEBox]:
        scale, left, top = placement
        # Only the model's own class scores: a segmentation head's 32 mask coefficients follow.
        anchors = out.T[:, : 4 + len(self.names)]
        cls = anchors[:, 4:].argmax(axis=1)
        score = anchors[np.arange(len(anchors)), cls + 4]
        keep = score >= FLOOR
        xywh = anchors[keep, :4]
        rows = np.column_stack(
            (
                xywh[:, :2] - xywh[:, 2:] / 2,
                xywh[:, :2] + xywh[:, 2:] / 2,
                score[keep],
                cls[keep],
            )
        )
        rows = suppress(rows, self.nms_iou, 100, agnostic=False) if len(rows) else rows
        h, w = shape
        boxes = []
        for x1, y1, x2, y2, s, c in rows:
            item = self.items.get(int(c))
            if item is None:
                continue
            bx1, bx2 = np.clip((np.array([x1, x2]) - left) / scale, 0, w)
            by1, by2 = np.clip((np.array([y1, y2]) - top) / scale, 0, h)
            if bx2 > bx1 and by2 > by1:
                boxes.append(
                    PPEBox(item, Box(float(bx1), float(by1), float(bx2), float(by2)), float(s))
                )
        return boxes
