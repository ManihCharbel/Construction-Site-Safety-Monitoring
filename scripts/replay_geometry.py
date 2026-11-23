"""Evaluate geometry on recorded detections and their original video."""

import argparse
import json
from pathlib import Path

import cv2

from edge_camera.config import load_config
from edge_camera.geometry import CameraGeometry, GeometryMonitor
from edge_camera.schema import Box, Detection


def replay(video: Path, log: Path, camera: CameraGeometry, cfg: dict, output: Path) -> None:
    monitor = GeometryMonitor(camera, cfg)
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {video}")
        index = -1
        with log.open(encoding="utf-8") as records, output.open("x", encoding="utf-8") as out:
            for line in records:
                row = json.loads(line)
                wanted = row["frame_index"]
                if type(wanted) is not int or wanted <= index:
                    raise ValueError("detection frame indices must be increasing integers")
                while index + 1 < wanted:
                    if not capture.grab():
                        raise ValueError("detection log extends beyond the video")
                    index += 1
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"cannot read source frame {wanted}")
                index = wanted
                detections = [
                    Detection(index, item["label"], Box.from_list(item["box"]), item["confidence"])
                    for item in row["detections"]
                ]
                result = monitor.evaluate(frame, row["seconds"], detections)
                record = {
                    "frame_index": index,
                    "seconds": row["seconds"],
                    **result.to_record(image_space=camera.image_space),
                }
                out.write(json.dumps(record) + "\n")
            if index < 0:
                raise ValueError("detection log is empty")
    finally:
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    camera = CameraGeometry.load(
        args.camera,
        min_spread=config["geometry"]["calibration_min_spread"],
        image_space=config["geometry"]["use_image_space_zones"],
    )
    replay(args.video, args.detections, camera, config, args.output)


if __name__ == "__main__":
    main()
