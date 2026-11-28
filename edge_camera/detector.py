"""CPU-only exported detector. No training library or downloads on the node.

The export manifest preserves the training class order, including classes the
node does not act on. configs/default.yaml is an allow-list, not a class map.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from edge_camera.schema import Box, Detection


class Detector(Protocol):
    def detect(self, frame: np.ndarray, frame_index: int) -> list[Detection]: ...


def letterbox(frame: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Ultralytics square letterbox, BGR HWC to RGB float32 CHW."""
    h, w = frame.shape[:2]
    scale = size / max(h, w)
    nw, nh = round(w * scale), round(h * scale)
    left, top = round((size - nw) / 2 - 0.1), round((size - nh) / 2 - 0.1)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        resized,
        top,
        size - nh - top,
        left,
        size - nw - left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
    tensor /= 255
    return tensor, scale, left, top


def suppress(rows: np.ndarray, threshold: float, limit: int, agnostic: bool) -> np.ndarray:
    """NMS for raw one-to-many exports only. Agnostic NMS also suppresses across classes,
    so one machine scored as two types keeps only its best box."""
    order = np.argsort(-rows[:, 4], kind="stable")
    keep = []
    while len(order) and len(keep) < limit:
        i, rest = order[0], order[1:]
        keep.append(i)
        lo = np.maximum(rows[i, :2], rows[rest, :2])
        hi = np.minimum(rows[i, 2:4], rows[rest, 2:4])
        inter = np.maximum(hi - lo, 0).prod(axis=1)
        area = np.maximum(rows[:, 2:4] - rows[:, :2], 0).prod(axis=1)
        overlap = inter / np.maximum(area[i] + area[rest] - inter, 1e-12)
        keep_rest = overlap <= threshold
        if not agnostic:
            keep_rest |= rows[rest, 5] != rows[i, 5]
        order = rest[keep_rest]
    return rows[keep]


def decode(
    output: np.ndarray,
    names: list[str],
    layout: str,
    confidence: float,
    nms_iou: float,
    max_detections: int,
    nms_agnostic: bool,
) -> np.ndarray:
    output = np.asarray(output)
    if output.ndim == 3 and output.shape[0] == 1:
        output = output[0]
    if output.ndim != 2 or not np.isfinite(output).all():
        raise ValueError("detector output must be a finite 2D array")
    if layout == "end2end":
        if output.shape[1] != 6:
            raise ValueError("end2end export must return Nx6 xyxy, score, class")
        rows = output[output[:, 4] >= confidence].copy()
    elif layout == "raw":
        if output.shape[0] != 4 + len(names):
            raise ValueError("raw export must return (4 + class count) x anchors")
        anchors = output.T
        cls = anchors[:, 4:].argmax(axis=1)
        score = anchors[np.arange(len(anchors)), cls + 4]
        selected = score >= confidence
        xywh = anchors[selected, :4]
        rows = np.column_stack(
            (
                xywh[:, :2] - xywh[:, 2:] / 2,
                xywh[:, :2] + xywh[:, 2:] / 2,
                score[selected],
                cls[selected],
            )
        )
        rows = suppress(rows, nms_iou, max_detections, nms_agnostic)
    else:
        raise ValueError(f"unsupported export layout: {layout}")
    if len(rows):
        classes = rows[:, 5]
        if ((classes != np.floor(classes)) | (classes < 0) | (classes >= len(names))).any():
            raise ValueError("export returned an invalid class index")
        if ((rows[:, 4] < 0) | (rows[:, 4] > 1)).any():
            raise ValueError("export returned an invalid confidence")
    return rows[np.argsort(-rows[:, 4], kind="stable")[:max_detections]]


class ExportedDetector:
    def __init__(self, model: str | Path, config: dict) -> None:
        self.path = Path(model)
        if not self.path.is_file():
            raise FileNotFoundError(f"local detector model not found: {self.path}")
        manifest = self.path.with_suffix(".json")
        self.meta = json.loads(manifest.read_text(encoding="utf-8"))
        for file in (
            [self.path, self.path.with_suffix(".bin")]
            if self.path.suffix == ".param"
            else [self.path]
        ):
            expected = self.meta.get("sha256", {}).get(file.name)
            if not expected:
                raise ValueError(f"model checksum missing or mismatched: {file.name}")
            with file.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"model checksum missing or mismatched: {file.name}")
        self.names = self.meta["names"]
        if (
            not isinstance(self.names, list)
            or not self.names
            or not all(isinstance(n, str) and n for n in self.names)
            or len(set(self.names)) != len(self.names)
        ):
            raise ValueError("manifest names must be the ordered training labels")
        self.config = config
        if self.meta["input_size"] != config["input_size"]:
            raise ValueError("manifest input size differs from detector.input_size")
        if "person" not in self.names:
            raise ValueError("export has no person class")
        if self.path.suffix == ".onnx":
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = config["threads"]
            self.session = ort.InferenceSession(
                str(self.path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        elif self.path.suffix == ".param":
            import ncnn

            self.net = ncnn.Net()
            self.net.opt.use_vulkan_compute = False
            self.net.opt.num_threads = config["threads"]
            if self.net.load_param(str(self.path)) or self.net.load_model(
                str(self.path.with_suffix(".bin"))
            ):
                raise ValueError("could not load NCNN model")
        else:
            raise ValueError("node accepts .onnx or .param exports, never .pt")

    def detect(self, frame: np.ndarray, frame_index: int) -> list[Detection]:
        tensor, scale, left, top = letterbox(frame, self.config["input_size"])
        if self.path.suffix == ".onnx":
            output = self.session.run(
                [self.meta["output_name"]], {self.meta["input_name"]: tensor[None]}
            )[0]
        else:
            import ncnn

            with self.net.create_extractor() as extractor:
                if extractor.input(self.meta["input_name"], ncnn.Mat(tensor).clone()):
                    raise RuntimeError("NCNN input failed")
                code, mat = extractor.extract(self.meta["output_name"])
                if code:
                    raise RuntimeError("NCNN inference failed")
                output = np.array(mat)
        rows = decode(
            output,
            self.names,
            self.meta["output_layout"],
            self.config["confidence"],
            self.config["nms_iou"],
            self.config["max_detections"],
            self.config["nms_agnostic"],
        )
        h, w = frame.shape[:2]
        detections = []
        for x1, y1, x2, y2, score, cls in rows:
            label = self.names[int(cls)]
            if label not in self.config["classes"]:
                continue
            x1, x2 = np.clip((np.array([x1, x2]) - left) / scale, 0, w)
            y1, y2 = np.clip((np.array([y1, y2]) - top) / scale, 0, h)
            if x2 > x1 and y2 > y1:
                # NumPy float32 values cannot cross the shared JSON event boundary.
                box = Box(*map(float, (x1, y1, x2, y2)))
                detections.append(Detection(frame_index, label, box, float(score)))
        return detections
