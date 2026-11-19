"""Create a fixed-camera calibration by clicking matching ground references."""

import argparse
from math import dist
from pathlib import Path

import yaml

from edge_camera.geometry import CameraGeometry, image_points
from scripts.geometry_frame import click_points, read_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Reference image or video")
    parser.add_argument("output", type=Path, help="New camera YAML")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--references", type=Path, help="Use YAML reference pairs without UI")
    parser.add_argument("--checks", type=Path, help="Separate YAML list of independent checks")
    args = parser.parse_args()
    frame = read_frame(args.source, args.frame)
    height, width = frame.shape[:2]
    cfg = {"image_size": [width, height]}
    reference = {}
    if args.references:
        reference = yaml.safe_load(args.references.read_text(encoding="utf-8"))
        cfg["reference_pixels"] = reference["reference_pixels"]
        cfg["reference_ground_m"] = reference["reference_ground_m"]
    else:
        pixels = click_points(frame, 4, "Click ground reference points in order")
        print("Enter measured ground coordinates in metres for each numbered point.")
        cfg["reference_pixels"] = pixels
        cfg["reference_ground_m"] = [
            list(map(float, input(f"Point {i} (x y): ").split())) for i in range(1, len(pixels) + 1)
        ]
    calibration = CameraGeometry.from_config(cfg).calibration
    assert calibration is not None
    print(f"Fit RMSE: {calibration.image_rmse_px:.3f} px, {calibration.ground_rmse_m:.3f} m")
    checks = reference.get("distance_checks", [])
    if args.checks:
        checks = [*checks, *yaml.safe_load(args.checks.read_text(encoding="utf-8"))]
    for check in checks:
        pixels = image_points(check["pixels"], "distance check", 2, (width, height))
        expected = check["metres"]
        if (
            len(pixels) != 2
            or type(expected) not in (int, float)
            or not 0 < expected < float("inf")
        ):
            raise ValueError("each distance check needs two points and a positive distance")
        measured = dist(*(calibration.ground(tuple(p)) for p in pixels))
        print(
            f"Independent check: {measured:.3f} m vs {expected:.3f} m "
            f"(absolute error {abs(measured - expected):.3f} m)"
        )
    with args.output.open("x", encoding="utf-8") as output:
        yaml.safe_dump(cfg, output, sort_keys=False)


if __name__ == "__main__":
    main()
