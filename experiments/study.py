"""Rolling-origin evaluation of TextPulse forecasts against the known generating process.

One *task* is one synthetic dataset (a seed of ``scripts/generate_sample_data.py``).
For every topic and every aggregation (daily, weekly, monthly) the task:

1. builds the count series with the app's own pipeline (``load_text_data`` and
   ``build_topic_timeseries``, Porter stemming as in the dashboard), keeping complete
   calendar periods only;
2. at each forecast origin, gives the history up to that origin to four forecasters:
   the app's automatic procedure (``create_forecast``), the app's last-value method,
   the explorer's mean of the previous four periods with a Poisson interval, and the
   oracle that knows the true daily probabilities;
3. scores every forecast at every horizon against the true Poisson-binomial
   distribution of the future count (exact expectations) and against the realised
   count.

Experiment 2 (``run_partial_task``) asks what happens when the data end part-way
through a week or a month, which the app's aggregation keeps as its last period.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_sample_data import TOPICS, generate_sample_data, topic_probabilities  # noqa: E402
from src import forecasting  # noqa: E402
from src.data_loader import load_text_data  # noqa: E402
from src.evaluation import CountDistribution, poisson_interval  # noqa: E402
from src.text_analysis import build_topic_timeseries  # noqa: E402

LEVELS = (0.80, 0.95)
METHODS = ("auto", "naive", "mean4", "oracle")
# Horizon, first origin and spacing of origins for each aggregation.
DESIGN = {
    "D": {"horizon": 14, "first": 365, "step": 14},
    "W": {"horizon": 8, "first": 52, "step": 1},
    "ME": {"horizon": 3, "first": 12, "step": 1},
}
FREQ_LABEL = {"D": "Daily", "W": "Weekly", "ME": "Monthly"}

_TRUTH = topic_probabilities()


def _quiet():
    warnings.simplefilter("ignore")


def period_days(index: pd.DatetimeIndex, freq: str) -> list[pd.DatetimeIndex]:
    """Calendar days that make up each period label produced by ``resample``."""
    if freq == "D":
        return [pd.DatetimeIndex([d]) for d in index]
    if freq == "W":
        return [pd.date_range(end - pd.Timedelta(days=6), end, freq="D") for end in index]
    if freq == "ME":
        return [pd.date_range(end.replace(day=1), end, freq="D") for end in index]
    raise ValueError(freq)


def complete_series(data: pd.DataFrame, freq: str) -> tuple[pd.DataFrame, list[pd.DatetimeIndex]]:
    """Topic counts from the app's aggregation, keeping only fully observed periods."""
    counts = build_topic_timeseries(data, list(TOPICS), frequency=freq, mode="stem")
    first, last = data["date"].min(), data["date"].max()
    days = period_days(counts.index, freq)
    keep = [i for i, d in enumerate(days) if d[0] >= first and d[-1] <= last]
    if keep != list(range(keep[0], keep[-1] + 1)):
        raise RuntimeError("complete periods are not contiguous")
    counts = counts.iloc[keep[0]: keep[-1] + 1]
    counts.index = pd.DatetimeIndex(counts.index, freq=counts.index.inferred_freq)
    return counts, [days[i] for i in keep]


def truth_for(topic: str, days: list[pd.DatetimeIndex]) -> list[CountDistribution]:
    p = _TRUTH[topic]
    return [CountDistribution.from_probabilities(p.loc[d].to_numpy()) for d in days]


def forecasts_at_origin(history: pd.Series, horizon: int, truth_future: list[CountDistribution]):
    """Point forecasts and 80%/95% intervals from every method, h = 1..horizon."""
    out = {}
    clean = forecasting.validate_series(history)

    # The app's automatic procedure, exactly as the dashboard runs it.
    bundle = forecasting.create_forecast(history, steps=horizon, automatic=True, confidence=0.95)
    auto = {"point": bundle.forecast.to_numpy(dtype=float), "model": bundle.model_name,
            "fallback": bool(bundle.skipped_models)}
    for level in LEVELS:
        if bundle.order is None:
            _, lo, hi = forecasting._forecast_naive(clean.tail(365), horizon, level)
        else:
            ci = bundle.fitted_model.get_forecast(steps=horizon).conf_int(alpha=1 - level)
            lo, hi = ci.iloc[:, 0].clip(lower=0), ci.iloc[:, 1].clip(lower=0)
        auto[level] = (np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
    out["auto"] = auto

    # The app's last-value method with its random-walk interval.
    naive = {"model": "Naive"}
    for level in LEVELS:
        mean, lo, hi = forecasting._forecast_naive(clean.tail(365), horizon, level)
        naive["point"] = mean.to_numpy(dtype=float)
        naive[level] = (lo.to_numpy(dtype=float), hi.to_numpy(dtype=float))
    out["naive"] = naive

    # The explorer's mean of the previous four periods, with a Poisson interval.
    m = float(clean.iloc[-4:].mean())
    mean4 = {"point": np.repeat(m, horizon), "model": "Mean of last 4"}
    for level in LEVELS:
        lo, hi = poisson_interval(m, level)
        mean4[level] = (np.repeat(float(lo), horizon), np.repeat(float(hi), horizon))
    out["mean4"] = mean4

    # The oracle: the true distribution. Its mean minimises squared error, its median
    # absolute error; the interval is the equal-tailed one.
    oracle = {"point": np.array([t.mean for t in truth_future]),
              "median": np.array([t.median() for t in truth_future], dtype=float), "model": "Oracle"}
    for level in LEVELS:
        bounds = [t.interval(level) for t in truth_future]
        oracle[level] = (np.array([b[0] for b in bounds], float), np.array([b[1] for b in bounds], float))
    out["oracle"] = oracle
    return out


def score(method: str, f: dict, h: int, truth: CountDistribution, y: float) -> dict:
    point = float(f["point"][h])
    abs_point = float(f["median"][h]) if method == "oracle" else point
    row = {
        "point": point,
        "e_abs": truth.expected_abs_error(abs_point),
        "e_sq": truth.expected_sq_error(point),
        "sig_sq": (point - truth.mean) ** 2,
        "bias": point - truth.mean,
        "r_abs": abs(y - abs_point),
        "r_sq": (y - point) ** 2,
    }
    for level in LEVELS:
        lo, hi = float(f[level][0][h]), float(f[level][1][h])
        tag = int(round(level * 100))
        row[f"cov{tag}"] = truth.coverage(lo, hi)
        row[f"rcov{tag}"] = float(lo <= y <= hi)
        row[f"w{tag}"] = hi - lo
        row[f"is{tag}"] = truth.expected_interval_score(lo, hi, level)
        alpha = 1 - level
        row[f"ris{tag}"] = (hi - lo) + (2 / alpha) * max(lo - y, 0) + (2 / alpha) * max(y - hi, 0)
    return row


def run_task(seed: int, keep_origins: bool = False) -> dict:
    """Experiment 1 for one synthetic dataset. Returns per-horizon sums and model choices."""
    _quiet()
    t0 = time.process_time()
    data, _ = load_text_data(generate_sample_data(seed=seed))
    rows, choices = [], []
    for freq, design in DESIGN.items():
        counts, days = complete_series(data, freq)
        H = design["horizon"]
        n = len(counts)
        for topic in TOPICS:
            series = counts[topic].astype(float)
            truth = truth_for(topic, days)
            for T in range(design["first"], n, design["step"]):
                hmax = min(H, n - T)
                fc = forecasts_at_origin(series.iloc[:T], H, truth[T:T + H])
                scale = float(np.mean(np.abs(np.diff(series.iloc[:T].to_numpy()))))
                choices.append({"seed": seed, "freq": freq, "topic": topic, "origin": T,
                                "model": fc["auto"]["model"], "fallback": fc["auto"]["fallback"]})
                for h in range(hmax):
                    y = float(series.iloc[T + h])
                    for method in METHODS:
                        r = score(method, fc[method], h, truth[T + h], y)
                        r.update(seed=seed, freq=freq, topic=topic, method=method, h=h + 1, origin=T,
                                 y=y, mu=truth[T + h].mean, var=truth[T + h].variance,
                                 scaled_abs=r["e_abs"] / scale if scale > 0 else np.nan)
                        rows.append(r)
    frame = pd.DataFrame(rows)
    keys = ["seed", "freq", "topic", "method", "h"]
    agg = frame.drop(columns=["origin"]).groupby(keys, sort=False).agg(["sum"]).droplevel(1, axis=1)
    agg["n"] = frame.groupby(keys, sort=False).size()
    result = {"agg": agg.reset_index(), "choices": pd.DataFrame(choices),
              "cpu_seconds": time.process_time() - t0}
    if keep_origins:
        result["origins"] = frame
    return result


def explorer_check(seed: int) -> pd.DataFrame:
    """Experiment 3: the website explorer's 12-period comparison on one dataset.

    The explorer scores two one-step forecasts over the last 12 complete weeks or months:
    the mean of the previous four periods and the last value. For each topic this records
    their realised mean absolute errors (what the explorer shows) and their expected mean
    absolute errors under the true process over the same 12 periods.
    """
    data, _ = load_text_data(generate_sample_data(seed=seed))
    rows = []
    for freq in ("W", "ME"):
        counts, days = complete_series(data, freq)
        n = len(counts)
        for topic in TOPICS:
            y = counts[topic].to_numpy(dtype=float)
            truth = truth_for(topic, days[n - 12:])
            r = {"mean4": [], "last": []}
            e = {"mean4": [], "last": []}
            for j, i in enumerate(range(n - 12, n)):
                for name, f in (("mean4", y[i - 4:i].mean()), ("last", y[i - 1])):
                    r[name].append(abs(y[i] - f))
                    e[name].append(truth[j].expected_abs_error(f))
            rows.append({"seed": seed, "freq": freq, "topic": topic,
                         "r_mae_mean4": np.mean(r["mean4"]), "r_mae_last": np.mean(r["last"]),
                         "e_mae_mean4": np.mean(e["mean4"]), "e_mae_last": np.mean(e["last"])})
    return pd.DataFrame(rows)


def partial_series(data: pd.DataFrame, end: pd.Timestamp, freq: str) -> pd.DataFrame:
    """What the app builds from data that end on ``end`` (the last period may be partial)."""
    cut = data[data["date"] <= end]
    return build_topic_timeseries(cut, list(TOPICS), frequency=freq, mode="stem")


PARTIAL = {"W": {"origins": range(60, 101, 8), "extra": range(0, 7)},
           "ME": {"origins": range(14, 21, 2), "extra": (0, 7, 14, 21)}}


def expected_naive_partial_bias() -> pd.DataFrame:
    """Exact expected bias of the last-value forecast in experiment 2.

    The last value's expectation is the true expected count of the last (possibly
    partial) period, so its bias needs no simulation. Pooled over topics and origins
    as in ``summarize.py``: sum of expected biases divided by the sum of true means.
    """
    rows = []
    for freq, design in PARTIAL.items():
        per = _TRUTH.resample(freq).sum().iloc[:-1]  # complete periods, as in complete_series
        for extra in design["extra"]:
            bias = mu = 0.0
            for T in design["origins"]:
                if extra == 0:
                    last, target = per.iloc[T - 1], per.iloc[T]
                else:
                    end = per.index[T - 1]
                    last = _TRUTH[(_TRUTH.index > end) & (_TRUTH.index <= end + pd.Timedelta(days=extra))].sum()
                    target = per.iloc[T + 1]
                bias += float((last - target).sum())
                mu += float(target.sum())
            rows.append({"freq": freq, "extra": extra, "rel_bias_exact": bias / mu})
    return pd.DataFrame(rows)


def run_partial_task(seed: int) -> pd.DataFrame:
    """Experiment 2: forecasts made when the data end ``extra`` days into a period.

    The origin is the end of a complete period. With ``extra`` = 0 the history is
    complete; otherwise the app's series ends with a partial period of ``extra`` days.
    The forecast for the first period after the partial one is scored against the truth
    for that period, which is complete in every case.
    """
    _quiet()
    data, _ = load_text_data(generate_sample_data(seed=seed))
    rows = []
    for freq, design in PARTIAL.items():
        full, days = complete_series(data, freq)
        for T in design["origins"]:
            period_end = days[T - 1][-1]
            for extra in design["extra"]:
                end = period_end + pd.Timedelta(days=extra)
                counts = partial_series(data, end, freq)
                # the target is the first period that starts after the data end
                target_idx = T + (1 if extra > 0 else 0)
                if target_idx >= len(days):
                    continue
                for topic in TOPICS:
                    series = counts[topic].astype(float)
                    truth = CountDistribution.from_probabilities(_TRUTH[topic].loc[days[target_idx]].to_numpy())
                    clean = forecasting.validate_series(series)
                    bundle = forecasting.create_forecast(series, steps=1, automatic=True, confidence=0.95)
                    naive = float(clean.iloc[-1])
                    for method, point, lo, hi in (
                        ("auto", float(bundle.forecast.iloc[0]), float(bundle.lower.iloc[0]),
                         float(bundle.upper.iloc[0])),
                        ("naive", naive, *map(float, forecasting._forecast_naive(clean.tail(365), 1, .95)[1:])),
                    ):
                        rows.append({"seed": seed, "freq": freq, "topic": topic, "origin": T, "extra": extra,
                                     "method": method, "point": point, "mu": truth.mean,
                                     "bias": point - truth.mean, "rel_bias": (point - truth.mean) / truth.mean,
                                     "e_abs": truth.expected_abs_error(point),
                                     "e_sq": truth.expected_sq_error(point),
                                     "cov95": truth.coverage(lo, hi), "model": bundle.model_name,
                                     "fallback": bool(bundle.skipped_models)})
    return pd.DataFrame(rows)
