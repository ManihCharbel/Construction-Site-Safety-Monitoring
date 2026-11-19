"""Ground-plane geometry for a fixed camera (architecture 2.5)."""

from dataclasses import dataclass
from math import dist, isfinite
from pathlib import Path

import cv2
import numpy as np
import yaml

from edge_camera.activity import MachineActivity
from edge_camera.schema import Detection, ZoneFact, ZoneKind

Point = tuple[float, float]


def points(rows: object, name: str, minimum: int) -> np.ndarray:
    if not isinstance(rows, list) or len(rows) < minimum:
        raise ValueError(f"{name} needs at least {minimum} coordinate pairs")
    if any(
        not isinstance(row, list | tuple)
        or len(row) != 2
        or any(type(value) not in (int, float) for value in row)
        for row in rows
    ):
        raise ValueError(f"{name} must contain numeric coordinate pairs")
    result = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(result).all() or len(np.unique(result, axis=0)) != len(result):
        raise ValueError(f"{name} must contain finite, distinct points")
    return result


def image_points(rows: object, name: str, minimum: int, size: tuple[int, int]) -> np.ndarray:
    result = points(rows, name, minimum)
    if np.any(result < 0) or np.any(result >= size):
        raise ValueError(f"{name} falls outside the reference frame")
    return result


@dataclass(frozen=True)
class Calibration:
    matrix: np.ndarray
    ground_rmse_m: float
    image_rmse_px: float

    @classmethod
    def fit(cls, pixels: np.ndarray, ground: np.ndarray) -> "Calibration":
        if len(pixels) != len(ground):
            raise ValueError("image and ground reference counts must match")
        for coordinates in (pixels, ground):
            if np.linalg.matrix_rank(coordinates - coordinates.mean(axis=0)) != 2:
                raise ValueError("reference points must span the ground plane")
        matrix, _ = cv2.findHomography(pixels, ground, method=0)
        if matrix is None or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
            raise ValueError("reference points do not determine an invertible homography")
        denominators = np.column_stack((pixels, np.ones(len(pixels)))) @ matrix[2]
        if np.any(denominators == 0) or np.any(np.sign(denominators) != np.sign(denominators[0])):
            raise ValueError("calibration references cross the projective horizon")
        matrix = matrix / denominators[0]
        inverse = np.linalg.inv(matrix)
        mapped = np.array([project(matrix, tuple(p)) for p in pixels])
        restored = np.array([project(inverse, tuple(p), positive=False) for p in ground])

        def rmse(actual: np.ndarray, expected: np.ndarray) -> float:
            return float(np.sqrt(np.mean(np.sum((actual - expected) ** 2, axis=1))))

        return cls(matrix, rmse(mapped, ground), rmse(restored, pixels))

    def ground(self, pixel: Point) -> Point:
        return project(self.matrix, pixel)


def project(matrix: np.ndarray, point: Point, *, positive: bool = True) -> Point:
    position = np.array((*point, 1.0))
    x, y, scale = matrix @ position
    tolerance = np.finfo(float).eps * np.dot(np.abs(matrix[2]), np.abs(position))
    if abs(scale) <= tolerance or (positive and scale < 0):
        raise ValueError("point is on or beyond the calibrated ground horizon")
    result = float(x / scale), float(y / scale)
    if not all(map(isfinite, result)):
        raise ValueError("ground projection is not finite")
    return result


def validate_polygon(vertices: np.ndarray) -> None:
    contour = vertices.astype(np.float32)
    if cv2.contourArea(contour) == 0:
        raise ValueError("polygon must enclose a nonzero area")
    edges = list(zip(vertices, np.roll(vertices, -1, axis=0), strict=True))

    def side(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    for i, (a, b) in enumerate(edges):
        for j in range(i + 2, len(edges)):
            if i == 0 and j == len(edges) - 1:
                continue
            c, d = edges[j]
            if (
                np.all(np.maximum(a, b) >= np.minimum(c, d))
                and np.all(np.maximum(c, d) >= np.minimum(a, b))
                and side(a, b, c) * side(a, b, d) <= 0
                and side(c, d, a) * side(c, d, b) <= 0
            ):
                raise ValueError("polygon edges must not intersect")


@dataclass(frozen=True)
class CameraGeometry:
    image_size: tuple[int, int]
    calibration: Calibration | None
    zones: dict[str, np.ndarray]
    image_space: bool

    @classmethod
    def load(cls, path: Path, *, image_space: bool = False) -> "CameraGeometry":
        return cls.from_config(yaml.safe_load(path.read_text(encoding="utf-8")), image_space)

    @classmethod
    def from_config(cls, cfg: dict, image_space: bool = False) -> "CameraGeometry":
        if not isinstance(cfg, dict) or cfg.keys() - {
            "image_size",
            "reference_pixels",
            "reference_ground_m",
            "restricted_zones",
        }:
            raise ValueError("invalid camera geometry keys")
        size = cfg.get("image_size")
        if (
            not isinstance(size, list)
            or len(size) != 2
            or any(type(value) is not int or value <= 0 for value in size)
        ):
            raise ValueError("image_size must be [width, height] in positive pixels")
        image_size = tuple(size)
        calibration = None
        if not image_space:
            pixels = image_points(cfg.get("reference_pixels"), "reference_pixels", 4, image_size)
            ground = points(cfg.get("reference_ground_m"), "reference_ground_m", 4)
            calibration = Calibration.fit(pixels, ground)

        polygons = cfg.get("restricted_zones", {})
        if not isinstance(polygons, dict):
            raise ValueError("restricted_zones must map names to pixel polygons")
        zones = {}
        for name, rows in polygons.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("restricted zone names must be nonempty")
            vertices = image_points(rows, name, 3, image_size)
            validate_polygon(vertices)
            if calibration:
                vertices = np.array([calibration.ground(tuple(p)) for p in vertices])
            zones[name] = vertices.astype(np.float32)
        return cls(image_size, calibration, zones, image_space)

    def position(self, detection: Detection) -> Point | None:
        pixel = detection.box.foot_point
        width, height = self.image_size
        # A box clipped at the bottom lacks a visible ground contact point.
        if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
            return None
        if self.calibration:
            try:
                return self.calibration.ground(pixel)
            except ValueError:
                return None
        return pixel

    def evaluate(
        self, detections: list[Detection], active: list[Detection], settings: dict
    ) -> list[ZoneFact]:
        """Evaluate one frame using the shared detection schema. Boundaries count as inside."""
        fraction = settings["operator_inside_fraction"]
        radii = settings["danger_radius_m"]
        if not isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("operator_inside_fraction must be in (0, 1]")
        if any(not isfinite(radius) or radius <= 0 for radius in radii.values()):
            raise ValueError("machine danger radii must be positive and finite")
        machines = [d for d in detections if not d.is_person]
        if any(d.is_person or d not in machines for d in active):
            raise ValueError("active machines must come from the current detections")
        positions = [(d, self.position(d)) for d in active if d.label in radii]
        facts = []
        for person in (d for d in detections if d.is_person):
            if any(
                (overlap := person.box.intersection(machine.box)) is not None
                and overlap.area / person.box.area >= fraction
                for machine in machines
            ):
                continue
            position = self.position(person)
            if position is None:
                continue
            for name, polygon in self.zones.items():
                if cv2.pointPolygonTest(polygon, position, False) >= 0:
                    facts.append(ZoneFact(person, ZoneKind.RESTRICTED, name))
            if self.calibration:
                for machine, centre in positions:
                    if centre is None:
                        continue
                    distance = dist(position, centre)
                    if distance <= radii[machine.label]:
                        facts.append(
                            ZoneFact(
                                person,
                                ZoneKind.MACHINE_DANGER,
                                machine.label,
                                machine=machine,
                                distance_m=distance,
                            )
                        )
        return facts


@dataclass(frozen=True)
class GeometryFrame:
    active_machines: list[Detection]
    zone_facts: list[ZoneFact]

    def to_record(self, *, image_space: bool) -> dict:
        """Represent a frame in a diagnostic log without creating alert events."""
        return {
            "coordinate_space": "image" if image_space else "ground_m",
            "active_machines": [
                {"label": machine.label, "box": machine.box.as_list()}
                for machine in self.active_machines
            ],
            "zone_facts": [
                {
                    "kind": fact.kind.value,
                    "zone": fact.zone,
                    "person_box": fact.detection.box.as_list(),
                    "machine_box": fact.machine.box.as_list() if fact.machine else None,
                    "distance_m": fact.distance_m,
                }
                for fact in self.zone_facts
            ],
        }


class GeometryMonitor:
    """Evaluate the same fixed camera across consecutive detector frames."""

    def __init__(self, camera: CameraGeometry, cfg: dict) -> None:
        self.camera = camera
        self.settings = cfg["geometry"]
        self.activity = MachineActivity(
            self.settings["activity_window_seconds"],
            self.settings["activity_min_change"],
            cfg["node"]["target_fps"],
        )

    def evaluate(
        self, frame: np.ndarray, seconds: float, detections: list[Detection]
    ) -> GeometryFrame:
        if frame.shape[:2][::-1] != self.camera.image_size:
            raise ValueError("video dimensions differ from camera geometry")
        active = self.activity.update(frame, seconds, detections)
        return GeometryFrame(active, self.camera.evaluate(detections, active, self.settings))
