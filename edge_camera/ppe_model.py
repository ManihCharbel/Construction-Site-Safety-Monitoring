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
        if expected and hashlib.sha256(self.path.read_bytes()).hexdigest() != expected:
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
        prepared = [letterbox(img, size) for img in images]
        tensors = np.stack([p[0] for p in prepared])
        outputs = []
        step = self.fixed_batch or len(tensors)
        for start in range(0, len(tensors), step):
            chunk = tensors[start : start + step]
            pad = step - len(chunk) if self.fixed_batch else 0
            if pad:
                chunk = np.concatenate([chunk, np.zeros((pad, *chunk.shape[1:]), chunk.dtype)])
            out = self.session.run([self.meta["output_name"]], {self.meta["input_name"]: chunk})[0]
            outputs.extend(out[: len(chunk) - pad])
        results = []
        for out, (_, scale, left, top), img in zip(outputs, prepared, images, strict=True):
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
            h, w = img.shape[:2]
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
            results.append(boxes)
        return results
