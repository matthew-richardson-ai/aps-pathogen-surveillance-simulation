"""Smoke-test that Streamlit can build the full student-facing APS page.

This complements algorithm unit tests: the Python test suite alone cannot
catch integration errors in the dashboard's initial widget/Plotly rendering.
"""
from pathlib import Path
import sys

import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "OB"))


def test_dashboard_initial_render_has_no_streamlit_exceptions():
    app = AppTest.from_file(str(ROOT / "OB" / "live_dashboard.py"), default_timeout=30)
    app.run()
    if app.exception:
        pytest.fail(f"Streamlit rendering raised: {[item.message for item in app.exception]}")
    assert any("Adaptive Pathogen Surveillance" in title.value for title in app.title)


def test_experiment_lab_runs_trials_without_errors():
    """A single click should populate the new presentation-first lab charts."""
    app = AppTest.from_file(str(ROOT / "OB" / "live_dashboard.py"), default_timeout=60)
    app.run()
    matches = [button for button in app.button if button.label == "Run Argmax Trials"]
    assert len(matches) == 1
    matches[0].click().run()
    if app.exception:
        pytest.fail(f"Experiment Lab raised: {[item.message for item in app.exception]}")
    assert "batch_results" in app.session_state
    assert len(app.session_state["batch_results"]) == 100


def test_model_preparation_precedes_facility_visualization():
    """Audience sees the one-time supervised training control before the demo."""
    source = (ROOT / "OB" / "live_dashboard.py").read_text(encoding="utf-8")
    assert source.count('"Prepare ML Models"') == 1
    assert source.index('"Prepare ML Models"') < source.index("#### Facility and Sensor Readings")
    assert "Train and Compare Models" not in source
    assert "Simulated events (not training examples)" in source
    assert "- **Argmax baseline:**" in source
    assert "- **Graph-Aware Bayesian Inference:**" in source
