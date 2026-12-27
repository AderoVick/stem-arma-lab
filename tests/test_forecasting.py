import numpy as np
import pandas as pd
import pytest

from src import forecasting

from src.forecasting import calculate_metrics, compare_models, create_forecast


def make_series(length=60):
    index = pd.date_range("2025-01-01", periods=length, freq="D")
    values = 4 + 0.03 * np.arange(length) + 1.2 * np.sin(np.arange(length) / 5)
    return pd.Series(np.maximum(0, values), index=index)


def test_calculate_metrics_returns_expected_values():
    metrics = calculate_metrics([1, 2, 3], [1, 2, 4])
    assert round(metrics["MAE"], 3) == 0.333
    assert round(metrics["RMSE"], 3) == 0.577
    assert metrics["sMAPE"] > 0


def test_manual_forecast_has_intervals_and_future_dates():
    series = make_series()
    bundle = create_forecast(
        series,
        steps=7,
        order=(1, 0, 0),
        automatic=False,
    )

    assert len(bundle.forecast) == 7
    assert bundle.forecast.index[0] == series.index[-1] + pd.Timedelta(days=1)
    assert (bundle.forecast >= 0).all()
    assert (bundle.upper >= bundle.lower).all()
    assert bundle.model_name == "ARIMA(1, 0, 0)"


def test_model_comparison_includes_naive_baseline():
    comparison = compare_models(
        make_series(),
        candidate_orders=[(1, 0, 0), (0, 1, 1)],
        test_size=8,
    )
    assert "Naive" in comparison["Model"].tolist()
    assert comparison.iloc[0]["Status"] == "OK"


def test_final_test_does_not_affect_selection(monkeypatch):
    original = make_series(48)
    altered = original.copy()
    altered.iloc[-9:] += 100
    comparison = forecasting.compare_models

    def small_set(series, **kwargs):
        assert series.index[-1] < original.index[-9]
        return comparison(series, candidate_orders=[(1, 0, 0)], **kwargs)

    monkeypatch.setattr(forecasting, "compare_models", small_set)
    a = create_forecast(original)
    b = create_forecast(altered)
    pd.testing.assert_frame_equal(a.comparison, b.comparison)
    assert a.comparison.iloc[0]["Origins"] >= 2
    assert a.metrics != b.metrics
    assert a.model_name == b.model_name
    assert len(a.test_predictions) == 9
    assert a.test_predictions["Selected"].equals(b.test_predictions["Selected"])
    assert a.baseline_metrics == calculate_metrics(
        original.iloc[-9:], np.repeat(original.iloc[-10], 9)
    )


def test_short_manual_forecast_and_naive_fallback():
    series = make_series(12)
    manual = create_forecast(series, automatic=False, order=(1, 0, 0))
    assert len(manual.test_predictions) == 2
    assert np.isfinite(manual.metrics["MAE"])
    assert create_forecast(series).model_name == "Naive"
    with pytest.raises(ValueError, match="At least 12"):
        create_forecast(series.iloc[:-1])


def test_naive_interval_scales_with_selected_confidence():
    series = make_series(16)
    high = create_forecast(series, confidence=.99)
    low = create_forecast(series, confidence=.80)
    assert high.model_name == low.model_name == "Naive"
    assert (high.upper > low.upper).all()
    assert high.confidence == .99


def test_constant_monthly_series_is_stable():
    series = pd.Series(3, index=pd.date_range("2023-01-01", periods=36, freq="MS"))
    result = create_forecast(series)
    assert result.forecast.index[0] == pd.Timestamp("2026-01-01")
    assert result.metrics["MAE"] == 0
    assert (result.upper == result.lower).all()


def test_irregular_missing_and_duplicate_data_are_rejected():
    series = make_series()
    for s in (series.drop(series.index[9]), series.iloc[::-1],
              pd.concat([series, series[-1:]]), series.mask(series.index == series.index[5])):
        with pytest.raises(ValueError):
            create_forecast(s)


def test_nonconverged_model_is_skipped(monkeypatch):
    class BadFit:
        mle_retvals = {"converged": False}

    monkeypatch.setattr(forecasting.ARIMA, "fit", lambda *a, **kw: BadFit())
    comparison = compare_models(make_series(), candidate_orders=[(1, 0, 0)])
    assert comparison.iloc[0].Model == "Naive"
    assert "did not converge" in comparison.iloc[1].Status


def test_automatic_forecast_falls_back_when_the_winner_cannot_be_refitted(monkeypatch):
    # A model can rank first on the validation windows and still fail to converge
    # on the full history. The automatic forecast must then use the next-ranked model.
    series = make_series(120)
    reference = create_forecast(series, steps=4)
    ranked = reference.comparison.loc[reference.comparison.Status == "OK", "Model"].tolist()
    assert ranked[0] != "Naive", "the fixture should make an ARIMA model win"
    real = forecasting._forecast_arima
    winner = forecasting._parse_order(ranked[0])

    def refit(history, order, steps, confidence):
        if order == winner:
            raise ValueError(f"ARIMA{order} did not converge. Try a simpler model.")
        return real(history, order, steps, confidence)

    monkeypatch.setattr(forecasting, "_forecast_arima", refit)
    bundle = create_forecast(series, steps=4)
    assert bundle.skipped_models == (ranked[0],)
    assert bundle.model_name == ranked[1]
    assert "could not be refitted to the full history" in bundle.selection_note
    assert len(bundle.forecast) == 4 and (bundle.upper >= bundle.lower).all()
    assert reference.skipped_models == ()


def test_manual_forecast_still_reports_a_failed_fit(monkeypatch):
    def refit(history, order, steps, confidence):
        raise ValueError(f"ARIMA{order} did not converge. Try a simpler model.")

    monkeypatch.setattr(forecasting, "_forecast_arima", refit)
    with pytest.raises(ValueError, match="did not converge"):
        create_forecast(make_series(), automatic=False, order=(1, 0, 0))


def test_automatic_forecast_falls_back_when_the_winner_fails_before_the_final_test(monkeypatch):
    # The winner is refitted twice: on the data before the final test, to score it,
    # and on the full history, to forecast. A failure in the first refit also falls back.
    series = make_series(120)
    reference = create_forecast(series, steps=4)
    ranked = reference.comparison.loc[reference.comparison.Status == "OK", "Model"].tolist()
    real = forecasting._predict_from
    winner = forecasting._parse_order(ranked[0])

    development_length = len(series) - min(14, max(2, len(series) // 5))

    def predict(history, order, horizon):
        # fail only the refit on the whole development part, not the validation windows
        if order == winner and len(history) == development_length:
            raise ValueError(f"ARIMA{order} did not converge. Try a simpler model.")
        return real(history, order, horizon)

    monkeypatch.setattr(forecasting, "_predict_from", predict)
    bundle = create_forecast(series, steps=4)
    assert bundle.skipped_models == (ranked[0],)
    assert bundle.model_name == ranked[1]
    assert "could not be refitted to the data before the final test" in bundle.selection_note


def test_automatic_forecast_reports_when_no_model_can_be_fitted():
    # A topic with no mentions in the last 365 days cannot be forecast by any candidate,
    # the last value included; the user gets the validation message, not a crash.
    rng = np.random.default_rng(1)
    values = np.concatenate([rng.poisson(3, 40), np.zeros(365)])
    series = pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values), freq="D"))
    with pytest.raises(ValueError, match="no occurrences"):
        create_forecast(series, steps=7)
