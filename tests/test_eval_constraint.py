"""Virtual clock of the CPU-constrained replay (eval/constraint.py)."""

import pytest

from eval.constraint import virtual_clock

TIMING = {
    "detector_ncnn": {"median_ms": 100.0},
    "ppe_batch_1": {"median_ms": 50.0},
    "ppe_batch_2": {"median_ms": 150.0},
    "activity": None,
}


def _cache(times, passed=0):
    return [{"frame": i, "t": t, "passed": [0] * passed} for i, t in enumerate(times)]


def test_keeps_every_frame_when_fast_enough_even_with_short_sampled_gaps():
    times = [0.0, 0.2083, 0.375, 0.5833, 0.75]
    kept, fps = virtual_clock(_cache(times), TIMING, 1.0)
    assert kept == set(range(5))
    assert fps == pytest.approx(5 / (0.75 + 0.1875))


def test_drops_frames_while_busy():
    kept, _ = virtual_clock(_cache([0.0, 0.2, 0.4, 0.6], passed=2), TIMING, 1.0)
    assert kept == {0, 2}


def test_rate_ignores_gaps_between_shots():
    times = [0.0, 0.2, 0.4, 100.0, 100.2, 100.4]
    kept, fps = virtual_clock(_cache(times), TIMING, 1.0)
    assert len(kept) == 6
    assert fps == pytest.approx(6 / (0.8 + 0.4))
