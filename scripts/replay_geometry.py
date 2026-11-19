"""Evaluate geometry on recorded detections and their original video."""

import argparse
import json
from pathlib import Path

import cv2

from edge_camera.activity import MachineActivity
from edge_camera.config import load_config
from edge_camera.geometry import CameraGeometry
from edge_camera.schema import Box, Detection


def replay(video: Path, log: Path, camera: CameraGeometry, cfg: dict, output: Path) -> None:
    settings = cfg["geometry"]
    activity = MachineActivity(
        settings["activity_window_seconds"],
        settings["activity_min_change"],
        cfg["node"]["target_fps"],
    )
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
                if frame.shape[:2][::-1] != camera.image_size:
                    raise ValueError("video dimensions differ from camera geometry")
                detections = [
                    Detection(index, item["label"], Box.from_list(item["box"]), item["confidence"])
                    for item in row["detections"]
                ]
                active = activity.update(frame, row["seconds"], detections)
                facts = camera.evaluate(detections, active, settings)
                out.write(
                    json.dumps(
                        {
                            "frame_index": index,
                            "seconds": row["seconds"],
                            "coordinate_space": "image" if camera.image_space else "ground_m",
                            "active_machines": [
                                {"label": d.label, "box": d.box.as_list()} for d in active
                            ],
                            "zone_facts": [
                                {
                                    "kind": f.kind.value,
                                    "zone": f.zone,
                                    "person_box": f.detection.box.as_list(),
                                    "machine_box": f.machine.box.as_list() if f.machine else None,
                                    "distance_m": f.distance_m,
                                }
                                for f in facts
                            ],
                        }
                    )
                    + "\n"
                )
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
        args.camera, image_space=config["geometry"]["use_image_space_zones"]
    )
    replay(args.video, args.detections, camera, config, args.output)


if __name__ == "__main__":
    main()
