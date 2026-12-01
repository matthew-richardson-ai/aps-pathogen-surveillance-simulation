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
    assert source.index('"Prepare ML Models"') < source.index("#### 3. Facility and Source Predictions")
    assert "Train and Compare Models" not in source
    assert "Simulated events (not training examples)" in source
    assert "- **Argmax baseline:**" in source
    assert "- **Graph-Aware Bayesian Inference:**" in source


def test_demonstration_explains_training_and_repeated_simulations():
    """The audience should see the sequence and be able to inspect the details."""
    source = (ROOT / "OB" / "live_dashboard.py").read_text(encoding="utf-8")
    for instruction in (
        "Demonstration workflow",
        "1. Choose conditions  →  2. Prepare models once",
        "How training and evaluation differ",
        "No pretrained model files are committed",
        "Streamlit caches the fitted models",
        "20 to 300 new seeded events",
        "tests the training-free Argmax baseline only",
        "What happens in each trial, and what is measured?",
    ):
        assert instruction in source
    assert source.index("#### 5. Reveal the Source and Evaluate") < source.index(
        'key="reveal_near_predictions"'
    )
