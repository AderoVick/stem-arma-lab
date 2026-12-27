"""Scoring forecasts of counts against a known count distribution.

The research study in ``experiments/`` knows the true probability that a topic word
appears on each day, so the count in a period follows a Poisson-binomial
distribution (a sum of independent Bernoulli trials with unequal probabilities).
These helpers score a forecast against that distribution exactly: the expected
absolute and squared error, the probability that an interval covers the count, and
the expected interval score. Averaging the exact expectations, rather than the
realised outcome, removes the noise of the single future draw.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson


def poisson_binomial_pmf(probabilities: Sequence[float]) -> np.ndarray:
    """Probability of 0, 1, ..., n successes in independent Bernoulli trials."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or ((p < 0) | (p > 1)).any() or not np.isfinite(p).all():
        raise ValueError("Probabilities must be a finite one-dimensional array in [0, 1].")
    pmf = np.array([1.0])
    for value in p:
        pmf = np.convolve(pmf, [1.0 - value, value])
    return pmf


@dataclass(frozen=True)
class CountDistribution:
    """A distribution on 0, 1, ..., n given by its probability mass function."""

    pmf: np.ndarray

    @classmethod
    def from_probabilities(cls, probabilities: Sequence[float]) -> "CountDistribution":
        return cls(poisson_binomial_pmf(probabilities))

    @property
    def support(self) -> np.ndarray:
        return np.arange(len(self.pmf), dtype=float)

    @property
    def mean(self) -> float:
        return float(self.pmf @ self.support)

    @property
    def variance(self) -> float:
        return float(self.pmf @ np.square(self.support - self.mean))

    def cdf(self, k: float) -> float:
        """P(Y <= k) for any real k."""
        if k < 0:
            return 0.0
        return float(self.pmf[: int(np.floor(k)) + 1].sum())

    def quantile(self, q: float) -> int:
        """Smallest count k with P(Y <= k) >= q."""
        if not 0 <= q <= 1:
            raise ValueError("q must be between 0 and 1.")
        cumulative = np.cumsum(self.pmf)
        return int(np.searchsorted(cumulative, q - 1e-12, side="left"))

    def median(self) -> int:
        return self.quantile(0.5)

    def interval(self, level: float) -> tuple[int, int]:
        """Equal-tailed interval: the alpha/2 and 1 - alpha/2 quantiles."""
        alpha = 1.0 - level
        return self.quantile(alpha / 2), self.quantile(1 - alpha / 2)

    def expected_abs_error(self, forecast: float) -> float:
        return float(self.pmf @ np.abs(self.support - forecast))

    def expected_sq_error(self, forecast: float) -> float:
        return (forecast - self.mean) ** 2 + self.variance

    def coverage(self, lower: float, upper: float) -> float:
        """P(lower <= Y <= upper); the count is an integer, the bounds need not be."""
        if upper < lower:
            return 0.0
        return self.cdf(upper) - self.cdf(np.ceil(lower) - 1)

    def expected_interval_score(self, lower: float, upper: float, level: float) -> float:
        """E[IS] for a central interval at the given level (Gneiting and Raftery 2007)."""
        alpha = 1.0 - level
        y = self.support
        below = np.maximum(lower - y, 0.0)
        above = np.maximum(y - upper, 0.0)
        return float((upper - lower) + (2 / alpha) * (self.pmf @ below) + (2 / alpha) * (self.pmf @ above))


def interval_score(y: float, lower: float, upper: float, level: float) -> float:
    """Interval score of one realised value (Gneiting and Raftery 2007, eq. 43)."""
    alpha = 1.0 - level
    return (upper - lower) + (2 / alpha) * max(lower - y, 0.0) + (2 / alpha) * max(y - upper, 0.0)


def poisson_interval(mean: float, level: float) -> tuple[int, int]:
    """Equal-tailed interval of a Poisson distribution with the given mean."""
    if mean <= 0:
        return 0, 0
    alpha = 1.0 - level
    return int(poisson.ppf(alpha / 2, mean)), int(poisson.ppf(1 - alpha / 2, mean))
