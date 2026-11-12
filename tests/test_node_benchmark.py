import pytest

from scripts.benchmark_node import main


@pytest.mark.parametrize("duration", ["0", "nan", "inf"])
def test_invalid_duration_fails_before_opening_model_or_video(tmp_path, duration):
    with pytest.raises(ValueError, match="positive and finite"):
        main(
            [
                "--model",
                str(tmp_path / "absent.param"),
                "--video",
                str(tmp_path / "absent.mp4"),
                "--seconds",
                duration,
                "--output",
                str(tmp_path / "result.json"),
            ]
        )
    assert not (tmp_path / "result.json").exists()
