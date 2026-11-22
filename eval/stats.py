"""Statistics for the system evaluation (eval/docs/PROTOCOL.md, Section 13). Pure Python, no
SciPy: exact intervals and tests are computed from binomial and Poisson sums, so the node's
dependency list stays short and every number can be checked by hand."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TypeVar

T = TypeVar("T")


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def _log_poisson_pmf(i: int, lam: float) -> float:
    return -lam + i * math.log(lam) - math.lgamma(i + 1)


def poisson_cdf(k: int, lam: float) -> float:
    """P(X <= k) for X ~ Poisson(lam)."""
    if k < 0:
        return 0.0
    if lam <= 0:
        return 1.0
    terms = [_log_poisson_pmf(i, lam) for i in range(k + 1)]
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


def _bisect(f: Callable[[float], float], lo: float, hi: float, iterations: int = 200) -> float:
    """Root of an increasing function f on [lo, hi]."""
    for _ in range(iterations):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def poisson_ci(k: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Garwood) interval for the mean of a Poisson count k."""
    if k < 0:
        raise ValueError("count must be non-negative")
    hi_bound = max(10.0, 10 * (k + 10))
    lower = 0.0
    if k > 0:
        # P(X >= k | lam) = alpha / 2, increasing in lam.
        lower = _bisect(lambda lam: (1 - poisson_cdf(k - 1, lam)) - alpha / 2, 0.0, hi_bound)
    # P(X <= k | lam) = alpha / 2, decreasing in lam.
    upper = _bisect(lambda lam: alpha / 2 - poisson_cdf(k, lam), 0.0, hi_bound)
    return (lower, upper)


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0
    terms = [
        math.lgamma(n + 1)
        - math.lgamma(i + 1)
        - math.lgamma(n - i + 1)
        + i * math.log(p)
        + (n - i) * math.log(1 - p)
        for i in range(k + 1)
    ]
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


def binom_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """Two-sided exact binomial p-value, doubling the smaller tail."""
    if n == 0:
        return 1.0
    low = binom_cdf(k, n, p)
    high = 1 - binom_cdf(k - 1, n, p)
    return min(1.0, 2 * min(low, high))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Exact McNemar test from the discordant pairs (A right and B wrong, and the reverse)."""
    return binom_two_sided(min(only_a, only_b), only_a + only_b, 0.5)


def rate_test(k1: int, k2: int, exposure1: float = 1.0, exposure2: float = 1.0) -> float:
    """Exact conditional test that two Poisson counts have the same rate: given k1 + k2,
    k1 is binomial with p = exposure1 / (exposure1 + exposure2) under the null."""
    if exposure1 <= 0 or exposure2 <= 0:
        raise ValueError("exposures must be positive")
    return binom_two_sided(k1, k1 + k2, exposure1 / (exposure1 + exposure2))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order. NaN stays NaN and is skipped."""
    indexed = [(p, i) for i, p in enumerate(pvalues) if not math.isnan(p)]
    indexed.sort()
    m = len(indexed)
    adjusted = [math.nan] * len(pvalues)
    running = 0.0
    for rank, (p, i) in enumerate(indexed):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return adjusted


def nearest_rank(values: Sequence[float], q: float) -> float:
    """The q-th percentile (0..100) by nearest rank: an observed value, never interpolated."""
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def median(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def cluster_bootstrap(
    clusters: Mapping[Hashable, T],
    statistic: Callable[[list[T]], float],
    resamples: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, list[float]]:
    """Percentile interval of `statistic` over resamples of whole clusters (clips) with
    replacement. Returns the interval and the resampled values (NaN resamples dropped)."""
    keys = sorted(clusters, key=str)
    if not keys:
        return (math.nan, math.nan, [])
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        picked = [clusters[rng.choice(keys)] for _ in keys]
        v = statistic(picked)
        if not math.isnan(v):
            values.append(v)
    if not values:
        return (math.nan, math.nan, [])
    values.sort()
    lo = values[int(math.floor(alpha / 2 * (len(values) - 1)))]
    hi = values[int(math.ceil((1 - alpha / 2) * (len(values) - 1)))]
    return (lo, hi, values)


def bootstrap_p(values: Sequence[float]) -> float:
    """Two-sided p-value that the resampled statistic's centre is 0: twice the smaller share
    of resamples on one side of 0 (ties split)."""
    if not values:
        return math.nan
    below = sum(v < 0 for v in values) + 0.5 * sum(v == 0 for v in values)
    above = sum(v > 0 for v in values) + 0.5 * sum(v == 0 for v in values)
    return min(1.0, 2 * min(below, above) / len(values))


def cohen_kappa(pairs: Sequence[tuple[Hashable, Hashable]]) -> float:
    """Cohen's kappa for two raters' labels on the same items."""
    n = len(pairs)
    if n == 0:
        return math.nan
    labels = {a for a, _ in pairs} | {b for _, b in pairs}
    observed = sum(a == b for a, b in pairs) / n
    expected = sum(
        (sum(a == lab for a, _ in pairs) / n) * (sum(b == lab for _, b in pairs) / n)
        for lab in labels
    )
    if expected >= 1:
        return 1.0 if observed >= 1 else math.nan
    return (observed - expected) / (1 - expected)
