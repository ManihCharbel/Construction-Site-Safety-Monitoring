import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

from training.benchmark_detectors import per_frame_params  # noqa: E402


def test_prompt_encoders_are_not_counted_per_frame():
    model = torch.nn.Module()
    model.conv = torch.nn.Linear(10, 10)  # 110 parameters
    model.savpe = torch.nn.Linear(100, 100)
    model.reprta = torch.nn.Linear(100, 100)
    assert per_frame_params(model) == 110
