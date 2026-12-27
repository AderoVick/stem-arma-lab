"""The research study: generator truth, complete periods, forecasters and experiments."""
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import study  # noqa: E402
from scripts.generate_sample_data import (TOPICS, generate_sample_data,  # noqa: E402
                                          topic_probabilities)


@pytest.fixture(scope="module")
def sample():
    data, _ = study.load_text_data(generate_sample_data(seed=42))
    return data


def test_bundled_sample_is_seed_42():
    bundled = pd.read_csv(ROOT / "data" / "sample_text.csv")
    pd.testing.assert_frame_equal(bundled, generate_sample_data())


def test_true_probabilities_match_simulated_frequencies():
    p = topic_probabilities()
    hits = np.zeros((len(p), len(TOPICS)))
    n = 60
    for seed in range(500, 500 + n):
        tokens = generate_sample_data(seed=seed)["text"].str.lower().str.findall(r"[a-z]+")
        hits += np.column_stack([tokens.map(lambda row, t=t: row.count(t)) for t in TOPICS])
    # pooled over all days, the simulated mean is within 4 standard errors of the truth
    for j, t in enumerate(TOPICS):
        expected = p[t].to_numpy()
        se = np.sqrt((expected * (1 - expected)).sum() / n) / len(p)
        assert abs(hits[:, j].mean() / n - expected.mean()) < 4 * se, t


def test_complete_periods(sample):
    for freq, n in (("D", 730), ("W", 104), ("ME", 23)):
        counts, days = study.complete_series(sample, freq)
        assert len(counts) == len(days) == n
        assert days[0][0] == pd.Timestamp("2024-01-01") and days[-1][-1] <= pd.Timestamp("2025-12-30")
        lengths = {len(d) for d in days}
        assert lengths == ({1} if freq == "D" else {7} if freq == "W" else {28, 29, 30, 31})
        # the counts are the sums of the daily counts over each period's days
        daily, _ = study.complete_series(sample, "D")
        for i in (0, n // 2, n - 1):
            assert counts["traffic"].iloc[i] == daily["traffic"].loc[days[i]].sum()


def test_app_keeps_the_partial_last_week(sample):
    weekly = study.build_topic_timeseries(sample, ["traffic"], frequency="W")
    assert weekly.index[-1] == pd.Timestamp("2026-01-04")  # the week of Monday 29 December, two days long
    complete, _ = study.complete_series(sample, "W")
    assert len(weekly) == len(complete) + 1


def test_forecasters_return_consistent_intervals(sample):
    warnings.simplefilter("ignore")
    counts, days = study.complete_series(sample, "W")
    truth = study.truth_for("climate", days)
    fc = study.forecasts_at_origin(counts["climate"].astype(float).iloc[:60], 8, truth[60:68])
    assert set(fc) == set(study.METHODS)
    for method, f in fc.items():
        assert len(f["point"]) == 8
        for level in study.LEVELS:
            lo, hi = f[level]
            assert (lo <= hi + 1e-9).all() and (lo >= 0).all(), method
        lo80, hi80 = f[0.80]
        lo95, hi95 = f[0.95]
        assert (lo95 <= lo80 + 1e-9).all() and (hi80 <= hi95 + 1e-9).all(), method
    assert np.allclose(fc["oracle"]["point"], [t.mean for t in truth[60:68]])
    assert fc["mean4"]["point"][0] == pytest.approx(counts["climate"].iloc[56:60].mean())
    assert fc["naive"]["point"][0] == counts["climate"].iloc[59]


def test_scores_use_the_oracle_median_for_absolute_error():
    truth = study.CountDistribution.from_probabilities([0.3] * 7)
    f = {"point": np.array([2.1]), "median": np.array([2.0]),
         0.8: (np.array([1.0]), np.array([3.0])), 0.95: (np.array([0.0]), np.array([4.0]))}
    s = study.score("oracle", f, 0, truth, y=2.0)
    assert s["e_abs"] == pytest.approx(truth.expected_abs_error(2.0))
    assert s["e_sq"] == pytest.approx(truth.expected_sq_error(2.1))
    assert s["cov95"] == pytest.approx(truth.coverage(0, 4)) and s["rcov95"] == 1.0


def test_explorer_check_reproduces_the_browser_explorer():
    """Recompute the explorer's 12-week comparison the way assets/topics.js does."""
    rows = study.explorer_check(42)
    csv = (ROOT / "data" / "sample_text.csv").read_text(encoding="utf-8").strip().splitlines()[1:]
    dates = pd.to_datetime([line[:10] for line in csv])
    tokens = [re.findall(r"[a-z]+", line[11:].lower()) for line in csv]
    for topic in ("traffic", "outage"):
        daily = pd.Series([t.count(topic) for t in tokens], index=dates)
        weekly = daily.resample("W-SUN").agg(["sum", "size"])
        y = weekly[weekly["size"] == 7]["sum"].to_numpy(dtype=float)
        recent = range(len(y) - 12, len(y))
        mae_mean4 = np.mean([abs(y[i] - y[i - 4:i].mean()) for i in recent])
        mae_last = np.mean([abs(y[i] - y[i - 1]) for i in recent])
        r = rows[(rows.freq == "W") & (rows.topic == topic)].iloc[0]
        assert r.r_mae_mean4 == pytest.approx(mae_mean4)
        assert r.r_mae_last == pytest.approx(mae_last)
