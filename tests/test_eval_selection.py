"""Dev selection rules (protocol 6.4, v1.4)."""

from eval.run_system import select, select_as_written


def row(name, hits, fa, flags=3, conf=0.25, episodes=100, hours=0.2):
    return {
        "name": name,
        "spec": {"required_flags": flags, "min_box_confidence": conf},
        "recall": hits / episodes,
        "hits": hits,
        "episodes": episodes,
        "fa_count": fa,
        "fa_rate": fa / hours,
        "fa_hours": hours,
    }


ROWS = [
    row("noisy", 86, 59, flags=2),
    row("balanced", 75, 17, flags=4),
    row("balanced_v3", 76, 18, flags=3),  # same net score as `balanced`, higher recall
    row("silent", 7, 0),
]


def test_hits_minus_false_alarms_ties_go_to_higher_recall():
    assert select(ROWS)["name"] == "balanced_v3"


def test_rule_as_written_picks_the_silent_point_and_the_floor_excludes_it():
    assert select_as_written(ROWS, 1.0)["name"] == "silent"
    # Floor at half the best recall (43): nothing under 1/h, so the lowest FA rate wins.
    assert select_as_written(ROWS, 1.0, 0.5)["name"] == "balanced"
