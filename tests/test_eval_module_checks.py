"""Pure parts of the module checks (eval/module_checks.py)."""

import pytest

from eval.module_checks import crowded_periods, longest_gap


def test_longest_gap_counts_the_wait_before_the_first_judgement():
    assert longest_gap([0.0, 0.2, 0.4, 3.0], [1.0, 2.0]) == pytest.approx(1.0)


def test_longest_gap_of_a_worker_never_judged_is_the_whole_presence():
    assert longest_gap([5.0, 5.2, 7.0], []) == pytest.approx(2.0)


def test_longest_gap_ignores_judgements_outside_the_presence():
    assert longest_gap([1.0, 2.0], [0.0, 1.5, 9.0]) == pytest.approx(0.5)


def _frame(t, eligible, other=0):
    people = [{"gate": None}] * eligible + [{"gate": "too_small"}] * other
    return {"t": t, "people": people}


def test_crowded_periods_split_on_quiet_frames_and_gaps():
    frames = [
        _frame(0.0, 9),
        _frame(0.2, 10),
        _frame(0.4, 3, other=9),
        _frame(0.6, 9),
        _frame(5.0, 9),
    ]
    periods = crowded_periods(frames, cap=8)
    assert [(a, b) for a, b, _ in periods] == [(0.0, 0.2), (0.6, 0.6), (5.0, 5.0)]
