"""Exercise offline detector inference and marked H.264 evidence in the node image."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from edge_camera.config import load_config
from edge_camera.evidence import ffmpeg_binary
from edge_camera.run import main
from edge_camera.schema import Event

VIDEO_SIZE = 160
CONFIG_PATH = Path("/app/configs/default.yaml")


def make_detector(path: Path, layout: str, size: int) -> None:
    scale = size / VIDEO_SIZE
    if layout == "raw":
        values = [[[70 * scale], [80 * scale], [40 * scale], [70 * scale], [0.99]]]
    else:
        values = [[[50 * scale, 45 * scale, 90 * scale, 115 * scale, 0.99, 0]]]
    output = np.asarray(values, dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["output"], value=numpy_helper.from_array(output))],
        "container-smoke",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, list(output.shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "names": ["person"],
                "input_size": size,
                "input_name": "images",
                "output_name": "output",
                "output_layout": layout,
                "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
            }
        ),
        encoding="utf-8",
    )


def probe_clip(path: Path) -> None:
    result = subprocess.run(
        [ffmpeg_binary(), "-hide_banner", "-i", str(path), "-f", "null", "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Video: h264" in result.stderr


def smoke() -> None:
    assert importlib.util.find_spec("torch") is None, "PyTorch must stay out of the node image"
    cfg = load_config(CONFIG_PATH)
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        video = root / "input.avi"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (VIDEO_SIZE, VIDEO_SIZE)
        )
        try:
            assert writer.isOpened()
            image = np.zeros((VIDEO_SIZE, VIDEO_SIZE, 3), dtype=np.uint8)
            for _ in range(20):
                writer.write(image)
        finally:
            writer.release()
        for layout in ("raw", "end2end"):
            detector = root / f"{layout}.onnx"
            make_detector(detector, layout, cfg["detector"]["input_size"])
            output = root / layout
            arguments = [
                "--config",
                str(CONFIG_PATH),
                "--video",
                str(video),
                "--model",
                str(detector),
                "--output",
                str(output),
            ]
            if layout == "end2end":
                arguments += ["--demo-event", "--demo-at", "0.4"]
            assert main(arguments) == 0
            first = json.loads((output / "detections.jsonl").read_text().splitlines()[0])
            (person,) = first["detections"]
            assert person["label"] == "person"
            assert np.allclose(person["box"], [50, 45, 90, 115])
            events = list(output.glob("*/event.json"))
            if layout == "raw":
                assert not events
                continue
            (manifest,) = events
            event = Event.from_dict(json.loads(manifest.read_text()))
            assert event.camera_id.startswith("demo-")
            assert all(
                cv2.imread(str(manifest.parent / name)) is not None
                for role, name in event.evidence.as_dict().items()
                if role != "clip"
            )
            probe_clip(manifest.parent / event.evidence.clip)
    print("Offline node smoke passed for raw and end-to-end ONNX, with playable demo evidence.")


if __name__ == "__main__":
    smoke()
