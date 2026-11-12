"""Measure an exported detector on development footage, CPU-only and without PPE."""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

import cv2

from edge_camera.config import load_config
from edge_camera.detector import ExportedDetector


def linux_metrics() -> dict:
    result = {"rss_mb": None, "temperature_c": None}
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                result["rss_mb"] = int(line.split()[1]) / 1024
    temperature = Path("/sys/class/thermal/thermal_zone0/temp")
    if temperature.exists():
        result["temperature_c"] = float(temperature.read_text()) / 1000
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        raise ValueError("benchmark duration must be positive and finite")
    if args.output.exists():
        raise FileExistsError(args.output)
    config = load_config(args.config)
    detector = ExportedDetector(args.model, config["detector"])
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise OSError(f"cannot open {args.video}")
    times, samples = [], []
    start = time.monotonic()
    next_sample = start
    try:
        while time.monotonic() - start < args.seconds:
            ok, frame = capture.read()
            if not ok:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = capture.read()
                if not ok:
                    raise OSError("video contains no readable frames")
            begin = time.monotonic()
            detector.detect(frame, len(times))
            times.append((time.monotonic() - begin) * 1000)
            if time.monotonic() >= next_sample:
                samples.append({"seconds": time.monotonic() - start, **linux_metrics()})
                next_sample = time.monotonic() + 1
    finally:
        capture.release()
    result = {
        "machine": platform.platform(),
        "processor": platform.machine(),
        "model": args.model.name,
        "input_size": config["detector"]["input_size"],
        "threads": config["detector"]["threads"],
        "frames": len(times),
        "duration_s": time.monotonic() - start,
        "median_inference_ms": statistics.median(times),
        "p95_inference_ms": sorted(times)[min(len(times) - 1, int(0.95 * len(times)))],
        "samples": samples,
        "note": "Detector-only throughput. Not full-pipeline FPS or a PPE benchmark.",
    }
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
