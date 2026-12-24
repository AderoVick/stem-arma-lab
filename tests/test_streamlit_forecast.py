"""A forecast is only valid for the same source series and settings."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_run_and_invalidate():
    path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(path), default_timeout=90).run()
    assert not app.exception and not app.error
    next(s for s in app.slider if s.label == "Confidence level").set_value(0.9)
    next(b for b in app.button if b.label == "Run forecast").click().run()
    assert not app.exception and not app.error
    bundle = app.session_state["forecast_bundle"]
    assert bundle.confidence == 0.9 and not bundle.test_predictions.empty
    assert any("Final test" in cap.value for cap in app.caption)
    next(s for s in app.slider if s.label == "Forecast periods").set_value(7).run()
    assert not app.exception and "forecast_bundle" not in app.session_state
