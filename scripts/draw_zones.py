"""Draw a restricted polygon on a fixed reference image or video frame."""

import argparse
from pathlib import Path

import yaml

from edge_camera.config import load_config
from edge_camera.geometry import CameraGeometry
from scripts.geometry_frame import click_points, read_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="New camera YAML")
    parser.add_argument("--camera", type=Path, help="Existing calibration or zone YAML to copy")
    parser.add_argument("--name", required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--image-space", action="store_true")
    parser.add_argument("--vertices", type=Path, help="Read a YAML list of pixel vertices")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()
    min_spread = load_config(args.config)["geometry"]["calibration_min_spread"]
    frame = read_frame(args.source, args.frame)
    height, width = frame.shape[:2]
    if args.camera is None and not args.image_space:
        parser.error("provide --camera with a calibration or explicitly use --image-space")
    cfg = (
        yaml.safe_load(args.camera.read_text(encoding="utf-8"))
        if args.camera
        else {"image_size": [width, height]}
    )
    if cfg["image_size"] != [width, height]:
        raise ValueError("reference frame dimensions differ from camera configuration")
    zones = cfg.setdefault("restricted_zones", {})
    if args.name in zones:
        raise ValueError("zone name already exists")
    zones[args.name] = (
        yaml.safe_load(args.vertices.read_text(encoding="utf-8"))
        if args.vertices
        else click_points(frame, 3, "Draw restricted polygon")
    )
    CameraGeometry.from_config(cfg, args.image_space, min_spread=min_spread)
    with args.output.open("x", encoding="utf-8") as output:
        yaml.safe_dump(cfg, output, sort_keys=False)


if __name__ == "__main__":
    main()
