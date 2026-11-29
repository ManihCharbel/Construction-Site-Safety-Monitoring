"""Offline synthetic checks of current exported models, NodePipeline and evidence.

This checks component integration, not real-model accuracy or a live camera service.
ONNX is a test-image dependency only; PyTorch must be absent.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from edge_camera.config import load_config
from edge_camera.detector import ExportedDetector
from edge_camera.evidence import ffmpeg_binary, write_clip, write_photos
from edge_camera.node import main as node_main
from edge_camera.pipeline import ModelJudge, NodePipeline
from edge_camera.ppe_model import PPEModel
from edge_camera.run import main as detection_main
from edge_camera.schema import Event


def constant_model(path: Path, values: np.ndarray, size: int, metadata: dict) -> None:
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["output0"], value=numpy_helper.from_array(values))],
        "container-test",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(values.shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = {
        **metadata,
        "input_size": size,
        "input_name": "images",
        "output_name": "output0",
        "sha256": {path.name: digest} if metadata["output_layout"] == "end2end" else digest,
    }
    path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")


def smoke(config: Path) -> None:
    if importlib.util.find_spec("torch") is not None:
        raise RuntimeError("PyTorch must not be in the runtime image")
    import ncnn  # noqa: F401

    ffmpeg_binary()
    cfg = load_config(config)
    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        detector_path = root / "detector.onnx"
        scale = cfg["detector"]["input_size"] / 320
        values = np.array(
            [[[100 * scale, 40 * scale, 180 * scale, 260 * scale, 0.95, 0]]], dtype=np.float32
        )
        constant_model(
            detector_path,
            values,
            cfg["detector"]["input_size"],
            {"names": ["person"], "output_layout": "end2end"},
        )
        detector = ExportedDetector(detector_path, cfg["detector"])
        names = ["Hardhat", "NO-Hardhat", "Safety Vest", "NO-Safety Vest"]
        classes = {
            "helmet": [names[0]],
            "no_helmet": [names[1]],
            "vest": [names[2]],
            "no_vest": [names[3]],
        }
        for case, helmet_class, vest_class, expected in [
            ("compliant", 0, 2, None),
            ("unknown", None, None, None),
            ("missing-vest", 0, 3, "no_vest"),
            ("missing-helmet", 1, 2, "no_helmet"),
        ]:
            size = cfg["ppe"]["crop_size"]
            output = np.zeros((1, 8, 2), dtype=np.float32)
            for anchor, cls, position in [
                (0, helmet_class, (0.5, 0.1, 0.2, 0.1)),
                (1, vest_class, (0.5, 0.5, 0.25, 0.3)),
            ]:
                output[0, :4, anchor] = np.array(position) * size
                if cls is not None:
                    output[0, 4 + cls, anchor] = 0.95
            ppe_path = root / f"{case}.onnx"
            constant_model(
                ppe_path, output, size, {"names": names, "classes": classes, "output_layout": "raw"}
            )
            ppe = PPEModel(ppe_path)
            assert len(ppe.detect([frame, frame])) == 2  # fixed-batch export, multiple crops
            pipeline = NodePipeline(
                cfg, detector, ModelJudge(ppe, cfg), None, case, datetime.now(UTC)
            )
            events = []
            for index in range(cfg["vote"]["window_checks"] + 2):
                result = pipeline.process(frame, index / cfg["node"]["target_fps"], index)
                assert len(result.ppe) == 1
                events.extend(o.event for o in result.outputs if o.kind == "new")
            if expected is None:
                assert not events, f"{case} produced an alert"
                continue
            assert len(events) == 1
            event = events[0]
            assert event.type.value == expected
            assert event.severity.value == cfg["rules"]["severity"][expected]
            folder = write_photos(root, event, [frame] * 3, expected)
            write_clip(folder, event, [frame] * 5, 5, expected, cfg["rules"])
            saved = Event.from_dict(json.loads((folder / "event.json").read_text()))
            assert saved.to_dict() == event.to_dict()  # wire times intentionally have ms precision
            assert all((folder / name).stat().st_size for name in event.evidence.as_dict().values())
            cap = cv2.VideoCapture(str(folder / event.evidence.clip))
            ok, _ = cap.read()
            cap.release()
            assert ok, "evidence clip did not decode"

        video = root / "input.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 320))
        assert writer.isOpened()
        for _ in range(10):
            writer.write(frame)
        writer.release()
        # The current CLI is detection-only unless an explicit marked demo is requested.
        output_dir = root / "detection"
        assert (
            detection_main(
                [
                    "--config",
                    str(config),
                    "--model",
                    str(detector_path),
                    "--video",
                    str(video),
                    "--output",
                    str(output_dir),
                ]
            )
            == 0
        )
        summary = json.loads((output_dir / "run.json").read_text())
        assert summary["ppe_evaluated"] is False and summary["event_id"] is None
        # Exercise the production full-node CLI as well as individual components.
        full_output = root / "full-node"
        assert (
            node_main(
                [
                    "--config",
                    str(config),
                    "--model",
                    str(detector_path),
                    "--ppe-model",
                    str(ppe_path),
                    "--video",
                    str(video),
                    "--output",
                    str(full_output),
                    "--profile",
                ]
            )
            == 0
        )
        summary = json.loads((full_output / "run.json").read_text())
        assert summary["ppe_evaluated"] is True and len(summary["events"]) == 1
        measurements = [
            json.loads(line) for line in (full_output / "metrics.jsonl").read_text().splitlines()
        ]
        assert measurements[-1]["phase"] == "drained"
        assert measurements[-1]["encoder_waits"] == 0
        print(json.dumps({"smoke_metrics": measurements[-1]}))
    print("PASS: manifests, PPE batches, NodePipeline votes/rules, H.264 evidence, detection CLI")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("/app/configs/default.yaml"))
    smoke(parser.parse_args().config)
