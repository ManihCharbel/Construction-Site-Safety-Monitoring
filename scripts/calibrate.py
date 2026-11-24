"""Create a fixed-camera calibration by clicking matching ground references."""

import argparse
from math import dist
from pathlib import Path

import yaml

from edge_camera.config import load_config
from edge_camera.geometry import CameraGeometry, image_points, leave_one_out_m, points
from scripts.geometry_frame import click_points, read_frame


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Reference image or video")
    parser.add_argument("output", type=Path, help="New camera YAML")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--references", type=Path, help="Use YAML reference pairs without UI")
    parser.add_argument("--checks", type=Path, help="Separate YAML list of independent checks")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args(argv)
    settings = load_config(args.config)["geometry"]
    min_spread = settings["calibration_min_spread"]
    defaults = Path(__file__).resolve().parents[1] / "configs/default.yaml"
    limit = settings.get("calibration_max_distance_error_m")
    if limit is None:
        limit = load_config(defaults)["geometry"]["calibration_max_distance_error_m"]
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
    calibration = CameraGeometry.from_config(cfg, min_spread=min_spread).calibration
    assert calibration is not None
    checks = reference.get("distance_checks", [])
    if args.checks:
        checks = [*checks, *yaml.safe_load(args.checks.read_text(encoding="utf-8"))]
    count = len(cfg["reference_pixels"])
    print(f"Fit RMSE: {calibration.image_rmse_px:.3f} px, {calibration.ground_rmse_m:.3f} m")
    if count == 4:
        # Four points always fit exactly, so the RMSE above says nothing about the rest of
        # the picture; only a distance measured elsewhere does.
        print("With 4 references the fit always matches them exactly; the RMSE proves nothing.")
        if not checks:
            raise SystemExit(
                "Add at least one independent distance check (--checks, or distance_checks "
                "in --references), or click 5 or more references."
            )
    else:
        errors = leave_one_out_m(
            image_points(cfg["reference_pixels"], "reference_pixels", 4, (width, height)),
            points(cfg["reference_ground_m"], "reference_ground_m", 4),
            min_spread,
        )
        for i, error in enumerate(errors, 1):
            if error is None:
                print(f"Point {i} left out: cannot check, the others are nearly in a row")
            else:
                print(f"Point {i} left out: lands {error:.3f} m from its measured position")
    reference_pixels = {tuple(point) for point in cfg["reference_pixels"]}
    failed = False
    for check in checks:
        pixels = image_points(check["pixels"], "distance check", 2, (width, height))
        expected = check["metres"]
        if (
            len(pixels) != 2
            or type(expected) not in (int, float)
            or not 0 < expected < float("inf")
        ):
            raise ValueError("each distance check needs two points and a positive distance")
        a, b = map(tuple, pixels)
        if a in reference_pixels and b in reference_pixels:
            parser.error("an independent distance check must use at least one unused point")
        measured = dist(calibration.ground(a), calibration.ground(b))
        error = abs(measured - expected)
        failed |= error > limit
        print(
            f"Independent check: {measured:.3f} m vs {expected:.3f} m "
            f"(absolute error {error:.3f} m)"
        )
    if failed:
        parser.error(
            f"distance error exceeds {limit:g} m; recheck the references "
            "or draw restricted zones with --image-space"
        )
    with args.output.open("x", encoding="utf-8") as output:
        yaml.safe_dump(cfg, output, sort_keys=False)


if __name__ == "__main__":
    main()
