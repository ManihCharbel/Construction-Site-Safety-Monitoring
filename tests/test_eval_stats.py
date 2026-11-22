import math

import pytest

from eval import stats


def test_wilson_matches_a_hand_value():
    lo, hi = stats.wilson(6, 115)
    assert lo == pytest.approx(0.0242, abs=5e-4)
    assert hi == pytest.approx(0.1092, abs=5e-4)


def test_wilson_of_nothing_is_undefined():
    assert all(math.isnan(x) for x in stats.wilson(0, 0))


def test_garwood_interval_for_zero_and_five():
    lo, hi = stats.poisson_ci(0)
    assert lo == 0.0
    assert hi == pytest.approx(3.689, abs=2e-3)
    lo, hi = stats.poisson_ci(5)
    assert lo == pytest.approx(1.6235, abs=2e-3)
    assert hi == pytest.approx(11.668, abs=3e-3)


def test_zero_false_alarms_in_three_hours_bound_the_rate_near_one_per_hour():
    _, hi = stats.poisson_ci(0)
    assert hi / 3.689 == pytest.approx(1.0, abs=1e-3)


def test_mcnemar_best_case_with_five_discordant_pairs():
    assert stats.mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert stats.mcnemar_exact(0, 0) == 1.0


def test_rate_test_is_symmetric_and_detects_a_large_gap():
    assert stats.rate_test(3, 3) == 1.0
    assert stats.rate_test(0, 12) < 0.001
    assert stats.rate_test(2, 9) == pytest.approx(stats.rate_test(9, 2))


def test_rate_test_uses_the_exposures():
    # Same rate per hour, different hours: no evidence of a difference.
    assert stats.rate_test(2, 4, 1.0, 2.0) == pytest.approx(1.0)


def test_holm_adjusts_in_input_order_and_keeps_nan():
    adjusted = stats.holm([0.01, 0.04, float("nan"), 0.03])
    assert adjusted[0] == pytest.approx(0.03)
    assert adjusted[3] == pytest.approx(0.06)
    assert adjusted[1] == pytest.approx(0.06)
    assert math.isnan(adjusted[2])


def test_nearest_rank_returns_observed_values():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert stats.nearest_rank(values, 95) == 10
    assert stats.nearest_rank(values, 50) == 5
    assert stats.median([3, 1, 2, 4]) == 2.5


def test_cluster_bootstrap_resamples_whole_clusters():
    clusters = {"a": [1, 1], "b": [0, 0]}
    lo, hi, values = stats.cluster_bootstrap(
        clusters,
        lambda groups: sum(sum(g) for g in groups) / sum(len(g) for g in groups),
        resamples=2000,
    )
    assert set(values) <= {0.0, 0.5, 1.0}
    assert lo == 0.0 and hi == 1.0


def test_bootstrap_p_is_one_when_centred_and_small_when_one_sided():
    assert stats.bootstrap_p([-1, 1, -1, 1]) == 1.0
    assert stats.bootstrap_p([1] * 100) == 0.0


def test_kappa_perfect_and_chance():
    assert stats.cohen_kappa([("a", "a"), ("b", "b")]) == 1.0
    assert stats.cohen_kappa([("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]) == 0.0
