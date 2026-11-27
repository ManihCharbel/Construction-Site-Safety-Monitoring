from datetime import UTC, datetime

import numpy as np

from edge_camera.config import load_config
from edge_camera.geometry import CameraGeometry
from edge_camera.pipeline import NodePipeline, checks_for, crops_for, rule_results
from edge_camera.ppe import PPEBox
from edge_camera.schema import Box, Detection, EventType, PPEResult, PPEState

CFG = load_config("configs/default.yaml")
CFG["vote"]["required_flags"] = 3  # fixed thresholds, whatever the node default
CFG["ppe"]["min_box_confidence"] = 0.5
CFG["ppe"]["missing_vest_means_not_wearing"] = False
CFG["quality_gate"]["min_box_height_px"] = 80
START = datetime(2026, 1, 1, tzinfo=UTC)
WORKER = Box(400, 300, 480, 500)


class FixedDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, frame, index):
        return [Detection(index, label, box, 0.9) for label, box in self.boxes]


class FixedJudge:
    def __init__(self, helmet, vest=PPEState.CANT_TELL):
        self.helmet, self.vest = helmet, vest

    def judge(self, frame, people):
        return [PPEResult(p, self.helmet, self.vest) for p in people]


def run(pipeline, seconds, fps=5):
    frame = np.zeros((720, 1280, 3), np.uint8)
    news = []
    for k in range(int(seconds * fps)):
        out = pipeline.process(frame, k / fps, k)
        news += [o.event for o in out.outputs if o.kind == "new"]
    return news


def test_a_worker_without_a_helmet_raises_one_event():
    pipe = NodePipeline(
        CFG,
        FixedDetector([("person", WORKER)]),
        FixedJudge(PPEState.NOT_WEARING),
        None,
        "cam1",
        START,
    )
    events = run(pipe, 20)
    assert [e.type for e in events] == [EventType.NO_HELMET]
    # 3 flags of 5 at 5 fps: confirmed on the third processed frame
    assert (events[0].confirmed_at - START).total_seconds() == 0.4


def test_wearing_and_cant_tell_raise_nothing():
    for helmet in (PPEState.WEARING, PPEState.CANT_TELL):
        pipe = NodePipeline(
            CFG, FixedDetector([("person", WORKER)]), FixedJudge(helmet), None, "cam1", START
        )
        assert run(pipe, 10) == []


def test_restricted_zone_checks_and_event_name():
    camera = CameraGeometry.from_config(
        {
            "image_size": [1280, 720],
            "restricted_zones": {"pit": [[300, 450], [600, 450], [600, 600], [300, 600]]},
        },
        image_space=True,
        min_spread=CFG["geometry"]["calibration_min_spread"],
    )
    pipe = NodePipeline(
        CFG,
        FixedDetector([("person", WORKER)]),
        FixedJudge(PPEState.WEARING, PPEState.WEARING),
        camera,
        "cam1",
        START,
    )
    events = run(pipe, 5)
    assert [(e.type, e.zone) for e in events] == [(EventType.IN_RESTRICTED_ZONE, "pit")]


def test_operator_in_cab_gets_no_zone_check():
    camera = CameraGeometry.from_config(
        {
            "image_size": [1280, 720],
            "restricted_zones": {"all": [[0, 0], [1279, 0], [1279, 719], [0, 719]]},
        },
        image_space=True,
        min_spread=CFG["geometry"]["calibration_min_spread"],
    )
    cab = Detection(0, "excavator", Box(300, 200, 700, 650), 0.9)
    operator = Detection(0, "person", Box(450, 250, 520, 380), 0.9)
    checks = checks_for(0.0, [], [cab, operator], [], camera, CFG["geometry"])
    assert checks == []


def test_rule_results_map_crop_boxes_to_the_worker():
    person = Detection(0, "person", WORKER, 0.9)
    region = Box(390, 280, 490, 520)
    helmet = PPEBox("helmet", Box(15, 25, 75, 60), 0.9)  # centre inside the head band
    results = rule_results([person], [(region, [helmet])], CFG["ppe"])
    assert results[0].helmet is PPEState.WEARING


def test_ppe_uses_the_pixel_origin_for_a_fractional_crop():
    frame = np.zeros((80, 80, 3), dtype=np.uint8)
    person = Detection(0, "person", Box(11.6, 11.6, 31.6, 51.6), 0.9)
    [(region, view)] = crops_for(frame, [person], 0.15)
    assert region == Box(10, 8, 34, 55)
    assert view.shape == (47, 24, 3)
    # Centre close to the worker's left boundary must be judged in slice coordinates.
    helmet = PPEBox("helmet", Box(0.5, 4.0, 2.5, 6.0), 0.9)
    [result] = rule_results([person], [(region, [helmet])], CFG["ppe"])
    assert result.helmet is PPEState.CANT_TELL
