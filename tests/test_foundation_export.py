import pytest

from training.export import output_layout
from training.parity_check import compare


def test_export_shape_is_explicit():
    assert output_layout((1, 300, 6), 12) == "end2end"
    assert output_layout((16, 8400), 12) == "raw"
    with pytest.raises(ValueError):
        output_layout((1, 84, 8400), 12)


def test_parity_counts_extra_and_missing_boxes():
    from edge_camera.schema import Box, Detection

    a = Detection(0, "person", Box(0, 0, 10, 10), 0.9)
    b = Detection(0, "truck", Box(0, 0, 10, 10), 0.9)
    assert compare([a], [a], 0.9)["passed"]
    assert not compare([a, a], [a], 0.9)["passed"]
    assert compare([a], [a, b], 0.9)["extra"] == 1
    assert compare([a], [b], 0.9)["missing"] == 1


def test_manifest_refuses_to_overwrite(tmp_path):
    from training.export import write_manifest

    path = tmp_path / "detector.onnx"
    path.write_bytes(b"synthetic")
    write_manifest(path, ["person"], 640, "end2end", "images", "output0")
    with pytest.raises(FileExistsError):
        write_manifest(path, ["person"], 640, "end2end", "images", "output0")
