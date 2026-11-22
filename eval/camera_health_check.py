"""Camera-health fault injection (eval/docs/PROTOCOL.md, Section 8.3), on a dev clip only.

Faults are injected into the middle of the clip for `--seconds`: lens covered (black frames),
frame frozen, camera shifted by 10% of the width, brightness at 10%. The node pipeline runs on
the faulted video. The doc's rule is that a fault must raise a fault event within 30 s
(plan S3-5). The branch has no camera-health module, so the check records what the node does
instead: whether anything tells the officer the camera stopped seeing, and which alerts it
raises during the fault.

    python -m eval.camera_health_check --clip korea_1-2 --out health.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1] if ROOT.parent.name == ".worktrees" else ROOT
DATA = REPO / "data" / "system_eval"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAULTS = ("covered", "frozen", "shifted", "dark")


def apply(fault: str, frame: np.ndarray, frozen: np.ndarray) -> np.ndarray:
    if fault == "covered":
        return np.zeros_like(frame)
    if fault == "frozen":
        return frozen
    if fault == "shifted":
        dx = frame.shape[1] // 10
        return np.roll(frame, dx, axis=1)
    return (frame.astype(np.float32) * 0.1).astype(np.uint8)


def run(video: Path, start: float, seconds: float, fault: str | None, ppe_name: str) -> dict:
    from edge_camera.config import load_config
    from edge_camera.detector import ExportedDetector
    from edge_camera.pipeline import ModelJudge, NodePipeline
    from edge_camera.ppe_model import PPEModel

    cfg = load_config(ROOT / "configs" / "default.yaml")
    detector = ExportedDetector(
        REPO / "weights/detector/export/yoloe26n_v2.onnx", dict(cfg["detector"])
    )
    judge = ModelJudge(PPEModel(DATA / "models" / f"{ppe_name}.onnx"), cfg)
    pipe = NodePipeline(cfg, detector, judge, None, "health", datetime(2026, 1, 1, tzinfo=UTC))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, start - 10) * 1000)
    step = max(1, round(fps / cfg["node"]["target_fps"]))
    frozen = None
    events, people_seen, frames = [], 0, 0
    index = 0
    t0 = max(0.0, start - 10)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = t0 + index / fps
        index += 1
        if t > start + seconds + 10:
            break
        if (index - 1) % step:
            continue
        in_fault = fault is not None and start <= t <= start + seconds
        if in_fault:
            if frozen is None:
                frozen = frame.copy()
            frame = apply(fault, frame, frozen)
        out = pipe.process(frame, t, index)
        if in_fault:
            frames += 1
            people_seen += sum(d.is_person for d in out.detections)
            events += [{"t": t, "type": o.event.type.value} for o in out.outputs if o.kind == "new"]
    cap.release()
    return {
        "fault": fault,
        "fault_frames": frames,
        "people_detected_during_fault": people_seen,
        "alerts_during_fault": events,
        "fault_event_raised": False,  # no camera-health module exists on the branch
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--ppe", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    results = [run(args.video, args.start, args.seconds, f, args.ppe) for f in FAULTS]
    report = {
        "video": str(args.video),
        "start": args.start,
        "seconds": args.seconds,
        "health_module": "absent (plan S3-5 not built)",
        "target": "a fault event within 30 s",
        "results": results,
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
