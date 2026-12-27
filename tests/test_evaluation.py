"""Exact scoring against a known count distribution (src/evaluation.py)."""
import itertools

import numpy as np
import pytest
from scipy.stats import binom, poisson

from src.evaluation import (CountDistribution, interval_score, poisson_binomial_pmf,
                            poisson_interval)


def brute_force_pmf(p):
    pmf = np.zeros(len(p) + 1)
    for draw in itertools.product((0, 1), repeat=len(p)):
        pmf[sum(draw)] += np.prod([pi if d else 1 - pi for pi, d in zip(p, draw)])
    return pmf


def test_pmf_matches_enumeration_and_binomial():
    p = [0.1, 0.55, 0.9, 0.3, 0.72]
    assert np.allclose(poisson_binomial_pmf(p), brute_force_pmf(p))
    assert np.allclose(poisson_binomial_pmf([0.3] * 7), binom.pmf(np.arange(8), 7, 0.3))
    assert poisson_binomial_pmf([]).tolist() == [1.0]


@pytest.mark.parametrize("bad", [[1.2], [-0.1], [np.nan], [[0.1, 0.2]]])
def test_pmf_rejects_invalid_probabilities(bad):
    with pytest.raises(ValueError):
        poisson_binomial_pmf(bad)


def test_moments_quantiles_and_coverage():
    p = [0.2, 0.7, 0.4, 0.9, 0.5, 0.1, 0.6]
    d = CountDistribution.from_probabilities(p)
    assert d.mean == pytest.approx(sum(p))
    assert d.variance == pytest.approx(sum(x * (1 - x) for x in p))
    cdf = np.cumsum(d.pmf)
    for q in (0.025, 0.1, 0.5, 0.9, 0.975):
        k = d.quantile(q)
        assert cdf[k] >= q - 1e-12 and (k == 0 or cdf[k - 1] < q)
    lo, hi = d.interval(0.8)
    assert d.coverage(lo, hi) >= 0.8
    # non-integer bounds cover the integers between them
    assert d.coverage(1.2, 3.7) == pytest.approx(d.pmf[2] + d.pmf[3])
    assert d.coverage(-5, 100) == pytest.approx(1.0)
    assert d.coverage(3, 2) == 0.0


def test_expected_scores_equal_enumeration():
    p = [0.3, 0.8, 0.5, 0.65]
    d = CountDistribution.from_probabilities(p)
    y = d.support
    for f in (0.0, 1.0, 1.7, 2.25, 4.0):
        assert d.expected_abs_error(f) == pytest.approx(d.pmf @ np.abs(y - f))
        assert d.expected_sq_error(f) == pytest.approx(d.pmf @ np.square(y - f))
    for lo, hi, level in ((0.5, 2.5, 0.8), (1, 3, 0.95), (2.2, 2.4, 0.9)):
        exact = sum(w * interval_score(k, lo, hi, level) for k, w in enumerate(d.pmf))
        assert d.expected_interval_score(lo, hi, level) == pytest.approx(exact)


def test_median_minimises_absolute_error_and_mean_squared_error():
    d = CountDistribution.from_probabilities([0.7] * 3 + [0.2] * 4)
    grid = np.linspace(0, 7, 701)
    abs_err = [d.expected_abs_error(g) for g in grid]
    sq_err = [d.expected_sq_error(g) for g in grid]
    assert d.expected_abs_error(d.median()) == pytest.approx(min(abs_err))
    assert grid[int(np.argmin(sq_err))] == pytest.approx(d.mean, abs=0.01)


def test_daily_bernoulli_median_is_zero_or_one():
    assert CountDistribution.from_probabilities([0.4]).median() == 0
    assert CountDistribution.from_probabilities([0.6]).median() == 1


def test_interval_score_formula():
    assert interval_score(5, 2, 8, 0.9) == 6
    assert interval_score(10, 2, 8, 0.9) == pytest.approx(6 + 2 / 0.1 * 2)
    assert interval_score(0, 2, 8, 0.8) == pytest.approx(6 + 2 / 0.2 * 2)


def test_poisson_interval():
    assert poisson_interval(0, 0.95) == (0, 0)
    lo, hi = poisson_interval(3.5, 0.95)
    assert (lo, hi) == (int(poisson.ppf(0.025, 3.5)), int(poisson.ppf(0.975, 3.5)))
    assert poisson.cdf(hi, 3.5) - poisson.cdf(lo - 1, 3.5) >= 0.95
