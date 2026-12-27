"""Forecasting, backtesting, model comparison, and diagnostics."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA


@dataclass
class ForecastBundle:
    """Forecast output and model metadata."""

    model_name: str
    order: tuple[int, int, int] | None
    forecast: pd.Series
    lower: pd.Series
    upper: pd.Series
    fitted_model: Any | None
    metrics: dict[str, float]
    comparison: pd.DataFrame
    confidence: float = 0.95
    baseline_metrics: dict[str, float] = field(default_factory=dict)
    test_predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    selection_note: str = ""
    skipped_models: tuple[str, ...] = ()


def validate_series(series: pd.Series, minimum_points: int = 12) -> pd.Series:
    """Return a clean numeric series or raise a user-friendly error."""
    if series is None or len(series) == 0:
        raise ValueError("The selected topic produced an empty time series.")
    clean = pd.to_numeric(series, errors="coerce").astype(float)
    if len(clean) < minimum_points:
        raise ValueError(
            f"At least {minimum_points} time periods are required; only {len(clean)} were found."
        )
    if not np.isfinite(clean.to_numpy()).all():
        raise ValueError("The time series contains non-finite values.")
    if (clean < 0).any():
        raise ValueError("Topic counts must be nonnegative.")
    if clean.sum() <= 0:
        raise ValueError("The selected topic has no occurrences in the chosen period.")
    if not isinstance(clean.index, pd.DatetimeIndex):
        raise ValueError("The time series must use a DatetimeIndex.")
    if clean.index.hasnans or not clean.index.is_unique or not clean.index.is_monotonic_increasing:
        raise ValueError("Use unique, increasing dates with no missing timestamps.")
    freq = clean.index.freq or pd.infer_freq(clean.index)
    if not freq:
        raise ValueError("The time series must follow a regular calendar frequency without gaps.")
    clean.index = pd.DatetimeIndex(clean.index, freq=freq)
    return clean


def calculate_metrics(
    actual: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Calculate MAE, RMSE, and symmetric MAPE."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    if actual_values.shape != predicted_values.shape:
        raise ValueError("Actual and predicted values must have the same shape.")
    if actual_values.size == 0 or not (
        np.isfinite(actual_values).all() and np.isfinite(predicted_values).all()
    ):
        raise ValueError("Scoring requires finite, nonempty observations and predictions.")
    error = actual_values - predicted_values
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))
    denominator = np.abs(actual_values) + np.abs(predicted_values)
    smape_terms = np.divide(
        2.0 * np.abs(error),
        denominator,
        out=np.zeros_like(error, dtype=float),
        where=denominator != 0,
    )
    return {"MAE": mae, "RMSE": rmse, "sMAPE": float(np.mean(smape_terms) * 100)}


def _future_index(series: pd.Series, steps: int) -> pd.DatetimeIndex:
    frequency = series.index.freq or pd.infer_freq(series.index)
    if frequency is None:
        raise ValueError("Cannot infer a regular forecast frequency.")
    return pd.date_range(series.index[-1], periods=steps + 1, freq=frequency)[1:]


def fit_arima(series: pd.Series, order: tuple[int, int, int]):
    """Fit an ARIMA-family model with guarded warnings and validation."""
    # Backtest windows can be shorter than the 12 observations required by the UI.
    clean = validate_series(series, minimum_points=8)
    p, d, q = order
    if min(p, d, q) < 0:
        raise ValueError("ARIMA order values cannot be negative.")
    if p + q > max(1, len(clean) // 4):
        raise ValueError("The selected p and q values are too large for this dataset.")
    with warnings.catch_warnings():
        # Non-convergence is handled explicitly below; preserve other warnings.
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = ARIMA(
            clean,
            order=order,
        )
        fitted = model.fit(method_kwargs={"maxiter": 80})
    if not fitted.mle_retvals.get("converged", False) or not np.isfinite(fitted.params).all():
        raise ValueError(f"ARIMA{order} did not converge. Try a simpler model.")
    return fitted


def _forecast_arima(
    series: pd.Series,
    order: tuple[int, int, int],
    steps: int,
    confidence: float,
) -> tuple[pd.Series, pd.Series, pd.Series, Any]:
    fitted = fit_arima(series, order)
    result = fitted.get_forecast(steps=steps)
    alpha = 1.0 - confidence
    mean = pd.Series(result.predicted_mean.to_numpy(), index=_future_index(series, steps))
    interval = result.conf_int(alpha=alpha)
    lower = pd.Series(interval.iloc[:, 0].to_numpy(), index=mean.index)
    upper = pd.Series(interval.iloc[:, 1].to_numpy(), index=mean.index)
    if not np.isfinite([mean, lower, upper]).all():
        raise ValueError("The fitted model produced non-finite intervals. Try a simpler order.")
    return mean.clip(lower=0), lower.clip(lower=0), upper.clip(lower=0), fitted


def _forecast_naive(
    series: pd.Series, steps: int, confidence: float = 0.95
) -> tuple[pd.Series, pd.Series, pd.Series]:
    clean = validate_series(series)
    future = _future_index(clean, steps)
    last_value = float(clean.iloc[-1])
    differences = clean.diff().dropna()
    spread = float(differences.std()) if len(differences) > 1 else 0.0
    horizon_scale = np.sqrt(np.arange(1, steps + 1))
    quantile = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    mean = pd.Series(np.repeat(last_value, steps), index=future)
    lower = pd.Series(np.maximum(0, last_value - quantile * spread * horizon_scale), index=future)
    upper = pd.Series(last_value + quantile * spread * horizon_scale, index=future)
    return mean, lower, upper


def _predict_from(
    history: pd.Series, order: tuple[int, int, int] | None, horizon: int
) -> np.ndarray:
    if order is None:
        return np.repeat(float(history.iloc[-1]), horizon)
    model = fit_arima(history.tail(365), order)
    return np.maximum(0, np.asarray(model.forecast(steps=horizon), dtype=float))


def compare_models(
    series: pd.Series,
    candidate_orders: list[tuple[int, int, int]] | None = None,
    test_size: int | None = None,
) -> pd.DataFrame:
    """Rank models on rolling validation windows of the supplied development data."""
    clean = validate_series(series, minimum_points=16).tail(365)
    if candidate_orders is None:
        candidate_orders = [(1, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 0), (0, 1, 1)]
    if test_size is None:
        test_size = min(14, max(2, len(clean) // 5), (len(clean) - 12) // 2)
    if not isinstance(test_size, (int, np.integer)) or test_size < 1:
        raise ValueError("The validation window must be a positive number of periods.")
    folds = min(3, (len(clean) - 12) // test_size)
    if folds < 1:
        raise ValueError("Not enough training observations remain for backtesting.")
    origins = range(len(clean) - folds * test_size, len(clean), test_size)
    actual = clean.iloc[-folds * test_size:].to_numpy()
    rows = []
    for order in [None, *candidate_orders]:
        row = {
            "Model": "Naive" if order is None else f"ARIMA{order}",
            "Order": "—" if order is None else str(order),
            "Origins": folds,
            "Periods per origin": test_size,
        }
        try:
            forecast = np.concatenate([
                _predict_from(clean.iloc[:end], order, test_size) for end in origins
            ])
            row.update(calculate_metrics(actual, forecast))
            row["Status"] = "OK"
        except (ValueError, RuntimeError, np.linalg.LinAlgError, ArithmeticError) as exc:
            # A model must complete every fold; scoring a subset would bias the ranking.
            row.update(MAE=np.nan, RMSE=np.nan, sMAPE=np.nan, Status=f"Skipped: {exc}")
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["RMSE", "MAE", "sMAPE"], kind="stable", na_position="last", ignore_index=True
    )


def _parse_order(model_name: str) -> tuple[int, int, int]:
    """Turn a comparison label such as "ARIMA(1, 0, 0)" back into an order."""
    p, d, q = (int(part) for part in model_name.removeprefix("ARIMA").strip("()").split(","))
    return p, d, q


def create_forecast(
    series: pd.Series,
    steps: int = 7,
    order: tuple[int, int, int] | None = None,
    automatic: bool = True,
    confidence: float = 0.95,
) -> ForecastBundle:
    """Tune only on earlier data, evaluate once, then fit the operational forecast."""
    clean = validate_series(series)
    if not isinstance(steps, (int, np.integer)) or not 1 <= steps <= 365:
        raise ValueError("Forecast steps must be between 1 and 365.")
    if not 0.5 < confidence < 1.0:
        raise ValueError("Confidence must be between 0.5 and 1.0.")
    horizon = min(14, max(2, len(clean) // 5))
    development, test = clean.iloc[:-horizon], clean.iloc[-horizon:]
    comparison = pd.DataFrame()
    if not automatic:
        if order is None:
            raise ValueError("Provide an ARIMA order for manual forecasting.")
        candidates: list[tuple[int, int, int] | None] = [order]
        note = "Manual order. No tuning took place."
    elif len(clean) < 20 or development.nunique() == 1:
        candidates = [None]
        note = "Used the last value because the training series was constant or too short for tuning."
    else:
        comparison = compare_models(development, test_size=min(horizon, (len(development) - 12) // 2))
        winner = comparison.iloc[0]
        # Candidates in ranked order. The last value always fits, so it closes the list.
        ranked = comparison.loc[comparison["Status"] == "OK", "Model"]
        candidates = [None if name == "Naive" else _parse_order(name) for name in ranked]
        if None not in candidates:
            candidates.append(None)
        candidates = candidates[: candidates.index(None) + 1]
        note = (
            f"Selected by pooled validation RMSE across {winner['Origins']} earlier windows "
            f"of {winner['Periods per origin']} periods. The final test was excluded from selection."
        )

    baseline = _predict_from(development, None, horizon)
    skipped: list[str] = []
    reasons: list[str] = []
    for order in candidates:
        stage = "the data before the final test"
        try:
            if order is None:
                predicted = baseline
                stage = "the full history"
                forecast, lower, upper = _forecast_naive(clean.tail(365), steps, confidence)
                fitted = None
            else:
                predicted = _predict_from(development, order, horizon)
                stage = "the full history"
                forecast, lower, upper, fitted = _forecast_arima(clean.tail(365), order, steps, confidence)
            break
        except (ValueError, RuntimeError, np.linalg.LinAlgError, ArithmeticError):
            # A manual order reports its own failure. The last value closes the automatic
            # list, so if even it fails (no mentions in the last 365 periods) the error stands.
            if not automatic or order is None:
                raise
            # A model that ranked well on the validation windows can still fail to converge
            # when it is refitted, either for the final test or for the forecast itself;
            # fall back to the next-ranked model.
            skipped.append(f"ARIMA{order}")
            reasons.append(f"ARIMA{order} ranked higher but could not be refitted to {stage}")
    else:  # pragma: no cover - the loop above always breaks or raises
        raise RuntimeError("No forecasting model could be fitted.")
    model_name = "Naive" if order is None else f"ARIMA{order}"
    if skipped:
        note += f" {'; '.join(reasons)}, so {model_name} was used."
    metrics = calculate_metrics(test, predicted)
    baseline_metrics = calculate_metrics(test, baseline)
    predictions = pd.DataFrame(
        {"Actual": test, "Selected": predicted, "Last value": baseline}, index=test.index
    )

    return ForecastBundle(
        model_name=model_name, order=order, forecast=forecast,
        lower=lower, upper=upper, fitted_model=fitted,
        metrics=metrics, comparison=comparison, confidence=confidence,
        baseline_metrics=baseline_metrics, test_predictions=predictions, selection_note=note,
        skipped_models=tuple(skipped),
    )
