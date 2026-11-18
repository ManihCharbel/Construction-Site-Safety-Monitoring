"""Compare a CPU export with PyTorch on a fixed set of 20 development images.

Does not train, quantize, tune or open held-out footage. A failed comparison is
reported as a failure, including missing and extra detections.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from edge_camera.config import load_config
from edge_camera.detector import ExportedDetector
from edge_camera.schema import Box, Detection


def iou(a: Box, b: Box) -> float:
    inter = max(0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union else 0.0


def compare(reference: list[Detection], actual: list[Detection], threshold: float) -> dict:
    """One-to-one matching by class; no export box can explain two reference boxes."""
    free = set(range(len(actual)))
    matched = 0
    for ref in sorted(reference, key=lambda d: -d.confidence):
        candidates = [
            (iou(ref.box, actual[i].box), i) for i in free if actual[i].label == ref.label
        ]
        if candidates:
            overlap, index = max(candidates)
            if overlap >= threshold:
                matched += 1
                free.remove(index)
    return {
        "reference": len(reference),
        "exported": len(actual),
        "matched": matched,
        "missing": len(reference) - matched,
        "extra": len(free),
        "passed": matched == len(reference) and not free,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--exported", type=Path, required=True)
    parser.add_argument(
        "--images", type=Path, required=True, help="text file: exactly 20 image paths"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iou", type=float, default=0.9)
    args = parser.parse_args(argv)
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    if not 0 < args.iou <= 1:
        raise ValueError("IoU must be in (0, 1]")
    paths = [
        Path(line.strip())
        for line in args.images.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(paths) != 20 or len(set(paths)) != 20:
        raise ValueError("supply exactly 20 distinct development images, never held-out footage")
    cfg = load_config(args.config)["detector"]
    exported = ExportedDetector(args.exported, cfg)
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT

    model = YOLO(str(args.weights))
    end2end = exported.meta["output_layout"] == "end2end"
    head = (
        {"end2end": end2end}
        if "end2end" in DEFAULT_CFG_DICT
        else {"nms": False if end2end else None}
    )
    rows = []
    for index, path in enumerate(paths):
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"cannot read image: {path}")
        # NCNN may use the one-to-many head. Compare the same head, not two different models.
        result = model.predict(
            frame,
            imgsz=cfg["input_size"],
            conf=cfg["confidence"],
            iou=cfg["nms_iou"],
            # YOLOE.predict defaults to agnostic NMS; pin both sides to the node's setting.
            agnostic_nms=cfg["nms_agnostic"],
            max_det=cfg["max_detections"],
            rect=False,
            device="cpu",
            verbose=False,
            **head,
        )[0]
        reference = [
            Detection(index, model.names[int(cls)], Box(*map(float, xyxy)), float(conf))
            for xyxy, conf, cls in zip(
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
                strict=True,
            )
            if model.names[int(cls)] in cfg["classes"]
        ]
        rows.append(
            {"image": path.name, **compare(reference, exported.detect(frame, index), args.iou)}
        )
    summary = {
        "passed": all(row["passed"] for row in rows) and sum(row["reference"] for row in rows) > 0,
        "iou": args.iou,
        "images": rows,
        "note": "Export parity only; not a detector accuracy or Pi speed measurement.",
    }
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(summary, out, indent=2)
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
