import hashlib
import json

import numpy as np
import pytest

from edge_camera.detector import ExportedDetector, decode, letterbox


def test_letterbox_keeps_aspect_and_rgb():
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[:] = (0, 0, 255)
    image, scale, left, top = letterbox(frame, 640)
    assert (image.shape, scale, left, top) == ((3, 640, 640), 3.2, 0, 160)
    assert image[:, 200, 20].tolist() == [1, 0, 0]


@pytest.mark.parametrize("agnostic,classes", [(False, [1, 0]), (True, [1])])
def test_raw_nms_across_classes_follows_config(agnostic, classes):
    raw = np.array(
        [[20, 20, 10, 10, 0.9, 0.1], [20, 20, 10, 10, 0.8, 0.1], [20, 20, 10, 10, 0.1, 0.95]],
        np.float32,
    ).T
    rows = decode(raw, ["person", "truck"], "raw", 0.25, 0.7, 300, agnostic)
    assert rows[:, 5].tolist() == classes


def test_agnostic_nms_keeps_separate_objects():
    raw = np.array([[20, 20, 10, 10, 0.9, 0.1], [80, 80, 10, 10, 0.1, 0.8]], np.float32).T
    assert len(decode(raw, ["person", "truck"], "raw", 0.25, 0.7, 300, True)) == 2


def test_end2end_does_not_apply_a_second_nms():
    rows = np.array([[[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 0]]])
    assert len(decode(rows, ["person"], "end2end", 0.25, 0.7, 300, True)) == 2


@pytest.mark.parametrize(
    "rows", [np.array([[0, 0, 10, 10, 0.9, 9]]), np.array([[0, 0, 10, 10, np.nan, 0]])]
)
def test_invalid_output_fails_loudly(rows):
    with pytest.raises(ValueError):
        decode(rows, ["person"], "end2end", 0.25, 0.7, 300, True)


def test_manifest_preserves_training_order_with_real_onnx_session(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    names = [f"machine{i}" for i in range(11)] + ["person"]
    values = np.array([[[32, 192, 160, 416, 0.9, 11], [0, 0, 20, 20, 0.8, 0]]], np.float32)
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["output0"], value=numpy_helper.from_array(values))],
        "synthetic",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 2, 6])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    path = tmp_path / "synthetic.onnx"
    onnx.save(model, path)
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "names": names,
                "input_size": 640,
                "input_name": "images",
                "output_name": "output0",
                "output_layout": "end2end",
                "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
            }
        )
    )
    config = {
        "input_size": 640,
        "confidence": 0.25,
        "classes": ["person"],
        "nms_iou": 0.7,
        "max_detections": 300,
        "nms_agnostic": True,
        "threads": 4,
    }
    detector = ExportedDetector(path, config)
    detections = detector.detect(np.zeros((100, 200, 3), np.uint8), 7)
    assert len(detections) == 1
    assert detections[0].label == "person"
    assert detections[0].frame_index == 7
    assert detections[0].box.as_list() == pytest.approx([10, 10, 50, 80])
    assert json.loads(json.dumps(detections[0].box.as_list())) == [10, 10, 50, 80]


def test_missing_weights_do_not_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        ExportedDetector(tmp_path / "absent.onnx", {})
