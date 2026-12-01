"""Interactive APS simulation dashboard built on the real eight-zone simulator.

From repository root:
    python -m streamlit run OB/live_dashboard.py
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Simulation.facility import build_facility
from OB.prediction_scoring import score_current_predictions, score_before_after
from OB.dashboard_diagnostics import prediction_counts, accuracy_by_missingness
from OB.scenario_comparison import comparison_table, scenario_takeaways, sampling_takeaways
from live_engine import Scenario, simulate, sample_one_more, predict_baseline, baseline_error, batch_baseline
from Localization.ml_pipeline import (
    train_models, predict_models, reading_features, default_dataset_path,
)
from Localization.dataset_catalog import (
    bundled_dataset_paths, dataset_display_name, read_dataset, dataset_profile,
    MAX_UPLOAD_BYTES,
)
from Localization.graph_likelihood import GRAPH_MODEL_NAME, graph_prediction, source_posterior
from Adaptive.sampler import source_prior, choose_next_zone_blind
from OB.adaptive_experiments import compare_sampling_policies, summarize_comparison
from facility_3d import facility_3d_plot

st.set_page_config(page_title="Adaptive Pathogen Surveillance (APS)", page_icon="🧬", layout="wide")

UPLOAD_DATASET_OPTION = "Upload a CSV (current session only)"


@st.cache_resource(show_spinner="Fitting supervised APS models to the selected synthetic dataset...")
def _cached_repository_models(relative_path: str, size_bytes: int, modified_ns: int):
    """Fit one repository dataset once per file version, then reuse its estimators."""
    return train_models(dataset_path=ROOT / relative_path)


@st.cache_data(show_spinner=False)
def _repository_dataset_profile(relative_path: str, size_bytes: int, modified_ns: int):
    return dataset_profile(read_dataset(dataset_path=ROOT / relative_path))


def reset_dataset_preparation():
    """Different CSVs require freshly fitted models, not stale predictions."""
    st.session_state["ml_enabled"] = False
    st.session_state.pop("adaptive_results", None)
    st.session_state.pop("uploaded_model_token", None)
    st.session_state.pop("uploaded_model_artifacts", None)


def load_ml_artifacts():
    """Load the selected dataset's fitted classifiers without mixing datasets."""
    selected = st.session_state.get("aps_dataset_choice")
    if selected is None:
        selected = str(default_dataset_path().relative_to(ROOT))
    if selected == UPLOAD_DATASET_OPTION:
        uploaded = st.session_state.get("aps_dataset_upload")
        if uploaded is None:
            raise ValueError("Upload a compatible APS training CSV first.")
        data = uploaded.getvalue()
        display_name = (
            st.session_state.get("aps_uploaded_dataset_name", "").strip()
            or uploaded.name
        )
        token = (hashlib.sha256(data).hexdigest(), display_name)
        if st.session_state.get("uploaded_model_token") != token:
            artifacts = train_models(dataset_bytes=data, dataset_name=display_name)
            st.session_state["uploaded_model_artifacts"] = artifacts
            st.session_state["uploaded_model_token"] = token
        return st.session_state["uploaded_model_artifacts"]

    dataset_path = ROOT / selected
    if not dataset_path.is_file():
        raise FileNotFoundError("Selected dataset does not exist: " + selected)
    stat = dataset_path.stat()
    return _cached_repository_models(selected, stat.st_size, stat.st_mtime_ns)
BG, PANEL, MUTED, CYAN, GREEN, PURPLE = "#0B1220", "#142238", "#DEE8F6", "#40DCD0", "#65E6BA", "#BBA7FF"

def zone_label(zone):
    """Use readable UI names without modifying canonical simulation IDs."""
    if zone is None or bool(pd.isna(zone)):
        return "No Reading"
    value = str(zone)
    if value.startswith("zone_") and value[5:].isdigit():
        return f"Zone {int(value[5:])}"
    return value.replace("_", " ").title()

def condition_label(value):
    return str(value).replace("_", " ").title()

ARGMAX_LABEL = "Argmax Baseline"

def method_label(value):
    """Annotate audience-visible names without changing estimator lookup keys."""
    if value in ("Strongest sensor", "Strongest Sensor"):
        return ARGMAX_LABEL
    if value in ("Logistic Regression", "Random Forest"):
        return f"{value} (Robust)"
    return value

def graph_for_snapshot(snapshot):
    """Infer from observations alone, never using true scenario parameters."""
    return graph_prediction(snapshot.readings, requested_zone=snapshot.requested_zone)


def sampling_prior(method, snapshot):
    """Use either learned ML probabilities or the graph likelihood posterior.

    Only robust ML models (not their original controls) drive sampling.
    Graph-aware inference marginalizes unknown nuisance parameters.
    """
    if method == GRAPH_MODEL_NAME:
        return source_posterior(
            snapshot.readings, requested_zone=snapshot.requested_zone,
        )
    artifacts = load_ml_artifacts()
    if artifacts.data_domain != "synthetic_aps":
        raise ValueError(
            "Real METEC models cannot drive sampling in the synthetic APS facility. "
            "Select APS Synthetic Benchmark to run the five-step live demo."
        )
    return source_prior(artifacts.models[method], snapshot.readings)


def all_current_predictions(artifacts, snapshot):
    """Compare all methods on exactly the same current observation snapshot.

    The Argmax heuristic also appears in the model comparison.
    Original ML variants are controls; robust variants are actively used.
    All-missing views abstain rather than guessing a location.
    """
    if artifacts.data_domain != "synthetic_aps":
        raise ValueError(
            "Predictions on the synthetic APS facility are disabled for models "
            "trained on real METEC sensors. Use Model Comparison for real held-out results."
        )
    observations = snapshot.readings
    frame = predict_models(artifacts, observations)
    missing_all = all(value is None for value in observations.values())
    if artifacts.reference_models:
        controls = []
        for label, estimator in artifacts.reference_models.items():
            if missing_all:
                guess, probability = None, float("nan")
            else:
                probabilities = estimator.predict_proba(reading_features(observations))[0]
                index = int(probabilities.argmax())
                guess, probability = str(estimator.classes_[index]), float(probabilities[index])
            controls.append({
                "model": f"{label} (Original)",
                "predicted_source": guess,
                "max_class_probability": probability,
            })
        frame = pd.concat([frame, pd.DataFrame(controls)], ignore_index=True)

    graph_guess, graph_scores = graph_for_snapshot(snapshot)
    graph_row = pd.DataFrame([{
        "model": GRAPH_MODEL_NAME,
        "predicted_source": graph_guess,
        "max_class_probability": (
            max(graph_scores.values()) if graph_guess is not None else float("nan")
        ),
    }])
    baseline_row = pd.DataFrame([{
        "model": ARGMAX_LABEL,
        "predicted_source": predict_baseline(observations),
        "max_class_probability": float("nan"),
    }])
    return pd.concat([baseline_row, frame, graph_row], ignore_index=True)


def display_zone_columns(frame, names):
    display = frame.copy()
    for field in names:
        if field in display.columns:
            display[field] = display[field].map(zone_label)
    return display

st.markdown("""
<style>
/* The native theme is set in .streamlit/config.toml; styles here
   augment it without replacing native widget colors. */
html { color-scheme: dark; }
.stApp, [data-testid="stAppViewContainer"] { background: #0B1220; color: #F0F5FC; }
[data-testid="stHeader"] { background: #0B1220; }
[data-testid="stSidebar"] { background: #121F33; border-right: 1px solid #32445D; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stWidgetLabel"] p { color: #E6EFFC !important; }
.stApp h1, .stApp h2, .stApp h3 { color: #F6F9FF; }
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] *,
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li {
  color: #EAF2FC !important;
  opacity: 1 !important;
}
.stApp [data-testid="stCaptionContainer"] * { font-size: 0.96rem !important; line-height: 1.6 !important; }
.stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stSidebar"] [data-testid="stWidgetLabel"] * {
  color: #F3F7FD !important;
  opacity: 1 !important;
}
[data-testid="stMetric"] { background: #17263D; border: 1px solid #324763;
  border-radius: 12px; padding: 14px; }
[data-testid="stMetricLabel"] p { color: #C5D6E9 !important; }
[data-testid="stMetricValue"] { color: #F1F7FF !important; }
[data-testid="stTabs"] button p { color: #BCCDE3 !important; }
[data-testid="stTabs"] button[aria-selected="true"] p { color: #65E5D9 !important; }
[data-testid="stTabs"] button[aria-selected="true"] { border-color: #40DCD0 !important; }
.stApp button[kind="primary"],
.stApp button[data-testid="stBaseButton-primary"] {
  background: #40DDD0 !important;
  border: 1px solid #76F3E6 !important;
  color: #071C26 !important;
  font-weight: 750 !important;
}
.stApp button[kind="primary"] *,
.stApp button[data-testid="stBaseButton-primary"] * {
  color: #071C26 !important;
  opacity: 1 !important;
  font-weight: 750 !important;
}
.stApp button[kind="primary"]:hover,
.stApp button[data-testid="stBaseButton-primary"]:hover {
  background: #88F3E8 !important;
  border-color: #C7FFF6 !important;
}
.stApp button[kind="secondary"],
.stApp button[data-testid="stBaseButton-secondary"] {
  color: #F0F8FF !important;
  background: #22354E !important;
  border: 1px solid #71859F !important;
}
.stApp button[kind="secondary"] *,
.stApp button[data-testid="stBaseButton-secondary"] * { color: #F0F8FF !important; opacity: 1 !important; }
.stApp button[kind="secondary"]:hover,
.stApp button[data-testid="stBaseButton-secondary"]:hover {
  background: #304A69 !important;
  border-color: #94DBE1 !important;
}
.block-container { max-width: 1550px; padding-top: 1.35rem; }
.aps-tag { color: #65E5D9; font-size: .78rem; font-weight: 700; letter-spacing: .1em; }
.aps-notice { background: #192B42; border: 1px solid #38516B;
 border-left: 3px solid #40DCD0; border-radius: 9px; padding: 12px 14px;
 color: #E4EFF9; }
</style>
""", unsafe_allow_html=True)

PRESETS = {
    "Normal conditions": dict(initial_sensors=6, noise_std=0.06, missing_rate=0.05, source_intensity=1.0, decay_rate=0.65),
    "Limited coverage": dict(initial_sensors=3, noise_std=0.08, missing_rate=0.10, source_intensity=1.0, decay_rate=0.65),
    "High noise": dict(initial_sensors=5, noise_std=0.26, missing_rate=0.10, source_intensity=1.0, decay_rate=0.65),
    "High missingness": dict(initial_sensors=6, noise_std=0.08, missing_rate=0.50, source_intensity=1.0, decay_rate=0.65),
    "Weak source": dict(initial_sensors=5, noise_std=0.09, missing_rate=0.10, source_intensity=0.35, decay_rate=0.65),
    "Combined stress": dict(initial_sensors=4, noise_std=0.22, missing_rate=0.35, source_intensity=0.45, decay_rate=0.95),
}
DEMO_SCENES = {
    "Normal Conditions": {"preset": "Normal conditions", "source": "zone_4", "seed": 42},
    "Missing Readings": {"preset": "High missingness", "source": "zone_2", "seed": 64},
    "Combined Stress": {"preset": "Combined stress", "source": "zone_6", "seed": 81},
}

def load_demo_scene(name):
    """Apply repeatable demo controls before Streamlit renders the widgets."""
    scene = DEMO_SCENES[name]
    st.session_state["preset"] = scene["preset"]
    for field, value in PRESETS[scene["preset"]].items():
        st.session_state[field] = value
    st.session_state["source"] = scene["source"]
    st.session_state["seed"] = scene["seed"]
    st.session_state["demo_reveal"] = False
    st.session_state["reveal_truth"] = False
    st.session_state.pop("auto_sample_details", None)

for key, value in {"seed": 42, "source": "Random", "preset": "Normal conditions", **PRESETS["Normal conditions"]}.items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault("demo_selected_zone", "zone_3")
st.session_state.setdefault("live_selected_zone", "zone_3")

def apply_preset():
    for key, value in PRESETS[st.session_state.preset].items():
        st.session_state[key] = value


def sync_demo_reveal():
    """Keep the live-facility reveal toggle synchronized with the demo checkbox."""
    st.session_state["reveal_truth"] = bool(st.session_state["demo_reveal"])


def sync_live_reveal():
    """Keep the demo checkbox synchronized with the live-facility reveal toggle."""
    st.session_state["demo_reveal"] = bool(st.session_state["reveal_truth"])


def toggle_demo_reveal():
    """Button callback runs before Streamlit instantiates keyed widgets."""
    revealed = not bool(st.session_state.get("demo_reveal", False))
    st.session_state["demo_reveal"] = revealed
    st.session_state["reveal_truth"] = revealed


def clear_previous_scenario():
    """Forget only the one-event comparison history, not the current scene."""
    st.session_state.pop("previous_snapshot", None)


def advance_seed():
    """Generate a new random-source event, retaining the current conditions.

    This callback runs before sidebar widgets are instantiated. Loading a
    fixed demonstration preset remains reproducible, while generating a
    new event deliberately switches away from that fixed source.
    """
    max_seed = 2_000_000_000
    current = int(st.session_state["seed"])
    st.session_state["seed"] = current + 1 if current < max_seed else 0
    st.session_state["source"] = "Random"
    st.session_state["demo_reveal"] = False
    st.session_state["reveal_truth"] = False

with st.sidebar:
    st.markdown('<div class="aps-tag">APS / SIMULATION CONTROLS</div>', unsafe_allow_html=True)
    st.header("Simulation settings")
    st.selectbox("Scenario preset", list(PRESETS), key="preset", on_change=apply_preset)
    st.selectbox("Hidden source", ["Random"] + sorted(build_facility().nodes),
                 key="source", format_func=lambda zone: "Random Source" if zone == "Random" else zone_label(zone))
    st.number_input("Random seed", min_value=0, max_value=2_000_000_000, step=1, key="seed")
    with st.expander("Advanced sensor and signal settings", expanded=False):
        st.slider("Initially sampled zones", 2, 7, step=1, key="initial_sensors")
        st.slider("Sensor noise (standard deviation)", 0.0, 0.40, step=0.01, key="noise_std")
        st.slider("Missing-reading probability", 0.0, 0.95, step=0.05, key="missing_rate")
        st.slider("Source intensity", 0.20, 1.00, step=0.05, key="source_intensity")
        st.slider("Distance decay", 0.10, 1.50, step=0.05, key="decay_rate")
    st.button(
        "Generate New Scenario (Random Source)",
        type="primary",
        use_container_width=True,
        on_click=advance_seed,
    )
    st.caption(
        "Preset demo buttons load fixed examples. Generating a new scenario keeps "
        "the current sensor conditions but randomizes the hidden source and seed. "
        "A random selection can occasionally pick the same zone again."
    )
    st.divider()
    st.caption("CSC 4240 | Synthetic facility simulation only.")

params = Scenario(
    seed=int(st.session_state.seed),
    source=None if st.session_state.source == "Random" else st.session_state.source,
    initial_sensors=int(st.session_state.initial_sensors),
    noise_std=float(st.session_state.noise_std),
    missing_rate=float(st.session_state.missing_rate),
    source_intensity=float(st.session_state.source_intensity),
    decay_rate=float(st.session_state.decay_rate),
)
if st.session_state.get("active_params") != params:
    # Preserve the full previous event, including any follow-up measurement.
    # Do not overwrite history on ordinary widget reruns or sample selection.
    # A fresh browser session has no previous event to compare.
    prior_snapshot = st.session_state.get("active_snapshot")
    if prior_snapshot is not None:
        st.session_state.previous_snapshot = prior_snapshot
    st.session_state.active_params = params
    st.session_state.active_snapshot = simulate(params)
    st.session_state.reveal_truth = False
    st.session_state.demo_reveal = False
    st.session_state.pop("manual_zone", None)
    st.session_state.pop("batch_results", None)
    st.session_state.pop("adaptive_results", None)
    st.session_state.pop("auto_sample_details", None)
snap = st.session_state.active_snapshot

# Stable layout of the canonical facility topology, not Owen's example graph.
POS = {
    "zone_1": (-1.9, 1.1), "zone_2": (-1.9, -1.1), "zone_3": (-0.6, 0),
    "zone_4": (0.65, 1.05), "zone_5": (0.65, -1.05), "zone_6": (1.9, 0),
    "zone_7": (3.1, 0), "zone_8": (4.25, 0),
}

st.session_state.setdefault("facility_positions", POS.copy())
POS.update(st.session_state["facility_positions"])

def facility_plot(snapshot, reveal):
    fig = go.Figure()
    graph = build_facility()
    for a, b in graph.edges:
        fig.add_trace(go.Scatter(
            x=[POS[a][0], POS[b][0]], y=[POS[a][1], POS[b][1]], mode="lines",
            line=dict(color="#34465e", width=4), hoverinfo="skip", showlegend=False,
        ))
    present = [z for z, r in snapshot.readings.items() if r is not None]
    missing = [z for z, r in snapshot.readings.items() if r is None]
    for zones, available in [(present, True), (missing, False)]:
        if not zones:
            continue
        marker = dict(size=77, line=dict(color="#0B1220", width=2))
        if available:
            marker.update(color=[snapshot.readings[z] for z in zones],
                          colorscale=[[0, "#D9EFF9"], [.5, "#52DACC"], [1, "#F9CE83"]],
                          cmin=0, cmax=1, showscale=True,
                          colorbar=dict(title="Signal", thickness=12, len=.55, x=1.02))
        else:
            marker.update(color="#33465C", line=dict(color="#A7BBCE", width=2))
        fig.add_trace(go.Scatter(
            x=[POS[z][0] for z in zones], y=[POS[z][1] for z in zones],
            mode="markers+text", text=[zone_label(z) for z in zones],
            textposition="middle center", textfont=dict(size=12, color="#071624" if available else "#F0F6FF"),
            marker=marker, name="Measured" if available else "Unavailable",
            customdata=[[zone_label(z), f"{snapshot.readings[z]:.3f}" if available else "Not Observed"] for z in zones],
            hovertemplate="%{customdata[0]}: %{customdata[1]}<extra></extra>",
        ))
    prediction = predict_baseline(snapshot.readings)
    if prediction:
        x, y = POS[prediction]
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers", name="Argmax Baseline",
            marker=dict(symbol="circle-open", size=78, line=dict(color=GREEN, width=6)),
            hovertemplate=f"Argmax Baseline: {zone_label(prediction)}<extra></extra>",
        ))
    if snapshot.requested_zone:
        x, y = POS[snapshot.requested_zone]
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers", name="Additional measurement",
            marker=dict(symbol="circle-open", size=89, line=dict(color=PURPLE, width=3)),
            hovertemplate=f"Extra sample: {zone_label(snapshot.requested_zone)}<extra></extra>",
        ))
    if reveal:
        x, y = POS[snapshot.true_source]
        fig.add_trace(go.Scatter(
            x=[x+.27], y=[y+.37], mode="markers", name="True source",
            marker=dict(symbol="star", size=22, color="#fff493"),
            hovertemplate=f"True source: {zone_label(snapshot.true_source)}<extra></extra>",
        ))
    fig.update_layout(
        paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color=MUTED), height=490,
        margin=dict(l=15, r=75, t=20, b=5),
        xaxis=dict(visible=False, range=[-2.65, 5.0]),
        yaxis=dict(visible=False, range=[-1.85, 2.15], scaleanchor="x", scaleratio=1),
        legend=dict(orientation="h", x=0.02, y=-.07, font=dict(size=11)),
        dragmode="pan",
    )
    return fig

def reading_plot(snapshot):
    zones = sorted(snapshot.readings)
    values = [snapshot.readings[z] for z in zones]
    fig = go.Figure(go.Bar(
        x=[zone_label(z) for z in zones],
        y=[v if v is not None else 0 for v in values],
        marker_color=[CYAN if v is not None else "#34465e" for v in values],
        customdata=["unavailable" if v is None else f"{v:.3f}" for v in values],
        hovertemplate="%{x}: %{customdata}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color=MUTED),
        height=240, margin=dict(l=8, r=8, t=15, b=8), showlegend=False,
        yaxis=dict(range=[0, 1.05], title="Signal", gridcolor="#27394e"),
    )
    return fig

st.markdown('<div class="aps-tag">CSC 4240 / INTERACTIVE PROJECT DEMONSTRATION</div>', unsafe_allow_html=True)
st.title("Adaptive Pathogen Surveillance (APS)")
st.caption(
    "Eight simulated facility zones. Noisy or missing sensor readings. "
    "Compare source estimates, request one additional measurement, and test performance across repeated events."
)

demo_tab, batch_tab, models_tab, adaptive_tab, live, about, real_tab = st.tabs(
    ["APS Demonstration", "Experiment Lab", "Model Comparison",
     "Adaptive Sampling", "Live Facility", "Research Method", "Real-World Evaluation"]
)

with demo_tab:
    st.markdown("**Demonstration workflow**")
    st.caption(
        "1. Choose conditions  →  2. Prepare models once  →  "
        "3. Compare predictions  →  4. Request one more reading  →  "
        "5. Reveal the source and evaluate"
    )
    st.markdown("**1. Choose simulation conditions**")

    scene_cols = st.columns(3)
    for column, name in zip(scene_cols, DEMO_SCENES):
        with column:
            st.button(
                f"Load {name}",
                key=f"demo_scene_{name.replace(' ', '_')}",
                use_container_width=True,
                on_click=load_demo_scene,
                args=(name,),
            )
    scene_name = next(
        (name for name, scene in DEMO_SCENES.items()
         if (st.session_state.source == scene["source"]
             and st.session_state.seed == scene["seed"]
             and st.session_state.preset == scene["preset"])),
        "Custom Scenario",
    )
    st.caption(f"Scenario: {scene_name} | Seed: {params.seed} | "
               f"Initial sensor budget: {params.initial_sensors} zones")

    st.markdown("**2. Prepare supervised ML models (once)**")

    catalog_paths = bundled_dataset_paths(ROOT)
    catalog_options = [str(path.relative_to(ROOT)) for path in catalog_paths]
    if not catalog_options:
        st.warning("No bundled synthetic training datasets were found.")
    dataset_options = catalog_options + [UPLOAD_DATASET_OPTION]
    default_choice = str(default_dataset_path().relative_to(ROOT)) if catalog_options else UPLOAD_DATASET_OPTION
    if st.session_state.get("aps_dataset_choice") not in dataset_options:
        st.session_state["aps_dataset_choice"] = default_choice

    selected_dataset = st.session_state["aps_dataset_choice"]
    real_dataset_selected = Path(selected_dataset).name == "metec_2022_methane_real_aps.csv"
    selected_name = (
        (
            st.session_state.get("aps_uploaded_dataset_name", "").strip()
            or getattr(st.session_state.get("aps_dataset_upload"), "name", "New Dataset")
        )
        if selected_dataset == UPLOAD_DATASET_OPTION
        else dataset_display_name(selected_dataset)
    )
    st.caption(f"**Selected dataset:** {selected_name}")

    dataset_ready = False
    with st.expander("Choose, inspect, or add a training dataset", expanded=False):
        st.selectbox(
            "Training and held-out evaluation dataset", dataset_options,
            key="aps_dataset_choice",
            format_func=lambda option: (
                "Upload your own APS CSV (session only)"
                if option == UPLOAD_DATASET_OPTION
                else dataset_display_name(option) + (" (default)" if option == default_choice else " (legacy)")
            ),
            on_change=reset_dataset_preparation,
        )
        selected_dataset = st.session_state["aps_dataset_choice"]
        uploaded_data = None
        if selected_dataset == UPLOAD_DATASET_OPTION:
            uploaded_file = st.file_uploader(
                "Add an APS-compatible CSV", type=["csv"],
                key="aps_dataset_upload", on_change=reset_dataset_preparation,
                help="Upload data with run_id, split, true_source_node, and all 16 sensor features.",
            )
            st.text_input(
                "Dataset display name (optional)",
                key="aps_uploaded_dataset_name",
                placeholder="For example: Extended noise scenarios",
                on_change=reset_dataset_preparation,
                max_chars=80,
            )
            if uploaded_file is not None:
                uploaded_data = uploaded_file.getvalue()
                st.caption(
                    "This CSV is used only in the running session. It is not saved to "
                    "GitHub or added to the repository. Models are fitted independently "
                    "from the selected CSV."
                )
            else:
                st.info("Select a CSV to preview its splits and enable model preparation.")
        else:
            st.caption(
                "File: " + selected_dataset + ". "
                "Legacy CSVs may lack the required train/test split columns."
            )
        profile = None
        try:
            if selected_dataset == UPLOAD_DATASET_OPTION:
                if uploaded_data is None:
                    profile = None
                elif len(uploaded_data) > MAX_UPLOAD_BYTES:
                    raise ValueError("CSV exceeds the 20 MiB upload limit.")
                else:
                    profile = dataset_profile(read_dataset(dataset_bytes=uploaded_data))
            else:
                selected_path = ROOT / selected_dataset
                stat = selected_path.stat()
                profile = _repository_dataset_profile(
                    selected_dataset, stat.st_size, stat.st_mtime_ns,
                )
            if profile is not None:
                dataset_ready = True
                if profile["measurement_domain"] == "metec_real":
                    st.info(
                        "REAL FIELD DATA (METEC, 2022): Recorded methane measurements at "
                        "eight sensor positions from controlled releases. The 286 rows are "
                        "time windows grouped into 17 release events, NOT 286 independent leaks. "
                        "The five physical release groups are mapped to the nearest sensor "
                        "location as proxy zone labels. Synthetic APS graph inference and "
                        "sampling are not comparable to this field layout."
                    )
                    st.caption(
                        f"Independent controlled release events: {profile['independent_events']}. "
                        "Training, validation and test partitions are separated by release ID."
                    )
                dataset_counts = st.columns(4)
                dataset_counts[0].metric("Events", f"{profile['rows']:,}")
                dataset_counts[1].metric("Training", f"{profile['train']:,}")
                dataset_counts[2].metric("Validation", f"{profile['validation']:,}")
                dataset_counts[3].metric("Held-out tests", f"{profile['test']:,}")
                st.caption(
                    f"Eight-zone classes represented: {profile['source_zones']}. "
                    "Classifiers use eight readings and eight missingness flags (16 inputs)."
                )
                if profile["scenario_types"]:
                    st.caption("Scenario categories: " + ", ".join(profile["scenario_types"]))
        except (ValueError, FileNotFoundError, UnicodeError, pd.errors.ParserError,
                pd.errors.EmptyDataError) as error:
            st.warning(
                "This dataset cannot be used by the current model pipeline: "
                + str(error)
            )
        st.markdown("**What the dataset does**")
        st.markdown(
            "- **One row = one simulated event:** Sensor measurements from eight connected zones.\n"
            "- **16 model inputs:** Eight observed readings and eight missing-reading flags.\n"
            "- **True source label:** The correct zone teaches the supervised classifiers "
            "during training, but is hidden from predictions.\n"
            "- **Data partitions:** Training fits the classifiers; validation is kept separate; "
            "held-out testing measures accuracy on unseen events.\n"
            "- **Robust training:** Creates additional noisy or incomplete views of training "
            "events only. These are not new independent events."
        )
        st.caption(
            "Required CSV columns: run_id, split (train/validation/test), "
            "true_source_node, and zone_1 through zone_8 reading/missing flags. "
            "Group overlap is rejected. Generic datasets require conversion to this eight-zone schema."
        )

    # Use the validated data domain, including session-only uploads, rather
    # than guessing domain from a filename.
    if profile is not None:
        real_dataset_selected = profile["measurement_domain"] != "synthetic_aps"
    if not dataset_ready:
        st.caption(
            "Choose a compatible dataset in the panel above before preparing models."
        )
    prepare_left, prepare_right = st.columns([1.1, 2], gap="medium")
    with prepare_left:
        if not st.session_state.get("ml_enabled", False):
            if st.button(
                "Prepare ML Models", key="demo_train_models",
                type="primary", use_container_width=True,
                disabled=not dataset_ready,
            ):
                try:
                    load_ml_artifacts()
                    st.session_state.ml_enabled = True
                    st.rerun()
                except (FileNotFoundError, ValueError) as error:
                    st.error(f"Model preparation unavailable: {error}")
        else:
            st.success("ML models ready")
    with prepare_right:
        st.caption(
            "Fits original and robust Logistic Regression / Random Forest classifiers "
            "on the selected dataset's training partition, then tests them on its "
            "held-out partition. Models are cached; scenario controls do not retrain them."
        )
        if real_dataset_selected:
            st.caption(
                "Real measurements use sensor-position proxy source labels. "
                "Switch to Model Comparison for real-data evaluation; the "
                "five-step APS facility demo uses synthetic data only."
            )

    with st.expander("How training and evaluation differ", expanded=False):
        train_explanation, eval_explanation = st.columns(2, gap="medium")
        with train_explanation:
            st.markdown("**Model preparation**")
            st.markdown(
                "- No pretrained model files are committed. The first preparation fits the "
                "classifiers using the existing training split.\n"
                "- Both original and robust versions are fitted, then scored on an "
                "untouched held-out test split.\n"
                "- Streamlit caches the fitted models for reuse within the application. "
                "Scenario changes affect the demo readings, not the training dataset."
            )
        with eval_explanation:
            st.markdown("**Simulation and evaluation**")
            st.markdown(
                "- Argmax selects the strongest observed reading without training.\n"
                "- Graph-Aware Bayesian Inference uses the known graph and a defined "
                "signal model, not a fitted classifier.\n"
                "- Experiment Lab generates 20 to 300 new seeded simulated events to "
                "evaluate **Argmax only**. It does not train the ML models.\n"
                "- The lab reports exact-source accuracy, graph-distance error, "
                "a confusion matrix, and accuracy by missing readings."
            )

    st.markdown("#### 3. Facility and Source Predictions")
    view_left, view_right = st.columns([1.8, 1], gap="large")
    with view_left:
        demo_view = st.radio(
            "Facility visualization", ["3D Rooms", "2D Network"],
            key="demo_facility_view", horizontal=True,
        )
        st.checkbox("Reveal True Source", key="demo_reveal", on_change=sync_demo_reveal)
        if demo_view == "3D Rooms":
            graph_figure = facility_3d_plot(
                snap, build_facility(), predict_baseline(snap.readings),
                show_source=st.session_state.demo_reveal,
                selected_zone=st.session_state.demo_selected_zone,
            )
        else:
            graph_figure = facility_plot(snap, st.session_state.demo_reveal)
        st.plotly_chart(
            graph_figure, use_container_width=True, key="aps_demo_facility",
            config={"displaylogo": False, "scrollZoom": True},
        )
        if demo_view == "3D Rooms":
            st.caption(
                "Drag to rotate; scroll to zoom. Blue = low signal, amber = high signal, "
                "gray = unavailable. Green diamond = Argmax prediction, purple = additional sample, "
                "gold = true source when revealed."
            )
        else:
            st.caption("Connections show graph edges, not actual corridors or airflow.")
    with view_right:
        available = sum(reading is not None for reading in snap.readings.values())
        st.metric("Available sensor readings", f"{available} / 8")
        st.metric(ARGMAX_LABEL, zone_label(predict_baseline(snap.readings)))
        graph_guess, graph_probs = graph_for_snapshot(snap)
        st.metric("Graph-Aware Bayesian Inference", zone_label(graph_guess))
        st.caption(
            "Derives its source estimate from sensor readings, averaging over "
            "plausible intensity, decay and noise settings; actual values stay hidden."
        )
        top_sources = sorted(graph_probs.items(), key=lambda item: item[1], reverse=True)[:3]
        st.caption(
            "Top candidate zones: " +
            " · ".join(f"{zone_label(zone)} ({prob:.1%})" for zone, prob in top_sources)
            + " — estimates under the assumed simulator model"
        )
        room = st.selectbox(
            "Inspect a Room", sorted(snap.readings),
            key="demo_selected_zone", format_func=zone_label,
        )
        value = snap.readings[room]
        st.metric("Room Signal", "Unavailable" if value is None else f"{value:.3f}")
        linked = sorted(build_facility().neighbors(room))
        st.caption("Connected to: " + ", ".join(zone_label(z) for z in linked))
        if snap.requested_zone == room:
            st.caption("This room received the additional measurement.")
        if st.session_state.demo_reveal:
            st.metric("True source", zone_label(snap.true_source))
            error = baseline_error(snap)
            st.caption(f"Baseline graph-distance error: {error if error is not None else 'N/A'} edges")
        with st.expander("How the Argmax baseline works", expanded=False):
            st.caption(
                "The baseline predicts the zone with the strongest observed signal. "
                "It uses no training or learned parameters."
            )
            st.markdown(r"$\hat{s} = \underset{i \in O}{\operatorname{arg\,max}}\; r_i$")
            st.caption("O = observed zones; rᵢ = the reading at zone i.")

    st.markdown("**Compare predictions from the current simulated event**")
    with st.expander("What each prediction method does", expanded=False):
        st.markdown(
            "- **Argmax baseline:** Selects the zone with the highest observed sensor reading. No training.\n"
            "- **Logistic Regression:** Learns weighted relationships between sensor readings and source zones.\n"
            "- **Random Forest:** Combines 120 decision trees to model more complex patterns.\n"
            "- **Graph-Aware Bayesian Inference:** Ranks candidate zones using the facility graph and plausible signal settings. No fitted classifier.\n"
        )
        st.caption(
            "Logistic Regression and Random Forest are standard scikit-learn classifiers "
            "fitted separately on original or augmented synthetic events; they are not "
            "newly invented model architectures. APS adds its own simulator, graph-aware "
            "inference and information-gain sampling. All methods predict without seeing "
            "the hidden source. Probabilities are not calibrated."
        )
    if real_dataset_selected:
        st.info(
            "Real METEC models are evaluated on held-out recorded methane releases "
            "in Model Comparison. The synthetic room predictions below are not "
            "evaluated using this physically different sensor network."
        )
    elif st.session_state.get("ml_enabled", False):
        try:
            artifacts = load_ml_artifacts()
            predictions = all_current_predictions(artifacts, snap)
            # Ground truth is only consulted for display *after* reveal.
            if st.session_state.demo_reveal:
                predictions = score_current_predictions(predictions, snap.true_source)
            predictions = predictions.rename(columns={
                "model": "Model", "predicted_source": "Predicted Source",
                "max_class_probability": "Top Model Probability",
            })
            predictions["Predicted Source"] = predictions["Predicted Source"].map(zone_label)
            predictions["Top Model Probability"] = predictions["Top Model Probability"].map(
                lambda p: "N/A" if pd.isna(p) else f"{p:.1%}"
            )
            predictions["Model"] = predictions["Model"].map(method_label)
            st.dataframe(predictions, hide_index=True, use_container_width=True)
            if st.session_state.demo_reveal:
                st.caption(
                    "Graph Distance counts shortest-path edges from the predicted zone "
                    "to the revealed source; zero indicates an exact match."
                )
            else:
                st.caption(
                    "Reveal True Source above to see Correct? and Graph Distance "
                    "without exposing the answer to the algorithms."
                )
            st.caption(
                "Original = standard training; Robust = sparse/noise-augmented training. "
                "Model probabilities are not guaranteed confidence values."
            )
        except (FileNotFoundError, ValueError) as error:
            st.error(f"Model comparison unavailable: {error}")
    else:
        st.caption(
            "Select Prepare ML Models above to see the trained classifier predictions. "
            "Argmax and Graph-Aware Bayesian Inference are available without ML training."
        )

    st.markdown("#### 4. Request One Additional Measurement")
    st.caption(
        "The information-gain policy estimates which currently unobserved zone is most informative. "
        "The new reading is revealed only after the model selects the zone."
    )
    sample_left, sample_right = st.columns([1.4, 1])
    with sample_left:
        demo_selector = st.selectbox(
            "Sampling model", ["Logistic Regression", "Random Forest", GRAPH_MODEL_NAME],
            key="demo_selector", format_func=method_label,
        )
        candidates = [zone for zone, reading in snap.readings.items() if reading is None]
        if snap.requested_zone is None and candidates:
            if st.button("Select and Measure Next Zone", type="primary", key="demo_sample"):
                try:
                    prior = sampling_prior(demo_selector, snap)
                    choice = choose_next_zone_blind(
                        build_facility(), snap.readings, prior,
                    )
                    if choice is not None:
                        st.session_state.active_snapshot = sample_one_more(snap, choice.zone)
                        if demo_selector != GRAPH_MODEL_NAME:
                            st.session_state.ml_enabled = True
                        st.session_state.auto_sample_details = {
                            "model": demo_selector, "zone": choice.zone,
                            "gain": choice.expected_gain_bits,
                        }
                        st.rerun()
                except (FileNotFoundError, ValueError) as error:
                    st.error(f"Adaptive sampling unavailable: {error}")
        elif snap.requested_zone is not None:
            st.success(f"Additional reading at {zone_label(snap.requested_zone)}: {snap.requested_reading:.3f}")
            if st.button("Reset this measurement", key="demo_reset_sample"):
                st.session_state.active_snapshot = simulate(params)
                st.session_state.pop("auto_sample_details", None)
                st.rerun()
        else:
            st.info("No unobserved zones remain.")
    with sample_right:
        if snap.requested_zone is not None:
            details = st.session_state.get("auto_sample_details")
            if details:
                st.metric("Selected zone", zone_label(details["zone"]))
                st.metric("Estimated uncertainty reduction", f"{details['gain']:.3f} bits")
            st.caption("A change in this individual prediction does not by itself prove better aggregate accuracy.")
        else:
            st.caption("The selector has not yet requested an extra measurement.")

    if snap.requested_zone is not None:
        try:
            previous = simulate(params)
            initial_graph, _ = graph_for_snapshot(previous)
            updated_graph, _ = graph_for_snapshot(snap)
            rows = [
                {"Model": ARGMAX_LABEL, "Before": snap.initial_prediction,
                 "After": predict_baseline(snap.readings)},
                {"Model": GRAPH_MODEL_NAME, "Before": initial_graph,
                 "After": updated_graph},
            ]
            if st.session_state.get("ml_enabled", False) and not real_dataset_selected:
                trained_models = load_ml_artifacts()
                initial = all_current_predictions(trained_models, previous)
                updated = all_current_predictions(trained_models, snap)
                original = initial[["model", "predicted_source"]].merge(
                    updated[["model", "predicted_source"]],
                    on="model", suffixes=("_before", "_after"),
                )
                rows.extend({
                    "Model": r["model"], "Before": r["predicted_source_before"],
                    "After": r["predicted_source_after"],
                } for _, r in original.iterrows()
                  if r["model"] not in (GRAPH_MODEL_NAME, ARGMAX_LABEL))
            comparison = pd.DataFrame(rows)
            if st.session_state.demo_reveal:
                comparison = score_before_after(comparison, snap.true_source)
            comparison = display_zone_columns(comparison, ["Before", "After"])
            comparison["Model"] = comparison["Model"].map(method_label)
            st.markdown("**Source Predictions Before and After Sampling**")
            st.dataframe(comparison, hide_index=True, use_container_width=True)
            st.markdown("**Quick takeaway: impact of this additional reading**")
            for takeaway in sampling_takeaways(
                comparison, reveal=st.session_state.demo_reveal,
            ):
                st.write("• " + takeaway)
            if st.session_state.demo_reveal:
                st.caption("Positive Error Reduction means a prediction moved closer; negative means farther away.")
            else:
                st.caption("Reveal True Source to see exact correctness and before/after graph distance.")
        except (FileNotFoundError, ValueError) as error:
            st.error(f"Prediction comparison unavailable: {error}")

    st.markdown("#### 5. Reveal the Source and Evaluate")
    st.button(
        "Hide True Source and Scoring" if st.session_state.demo_reveal
        else "Reveal True Source and Score Predictions",
        key="reveal_near_predictions", on_click=toggle_demo_reveal,
        type="primary", help="Scores predictions against the hidden simulated source.",
    )
    st.caption(
        "Revealing the source shows which predictions were correct and their graph "
        "distance from the answer. Then use Experiment Lab to test reliability "
        "across many new simulated events."
    )
    with st.expander("Optional: compare two different scenarios", expanded=False):
        prior_event = st.session_state.get("previous_snapshot")
        if prior_event is None:
            st.info(
                "Generate a new seeded scenario or load another preset to compare "
                "the previous event with the current one automatically. "
                "The comparison stays in this browser session."
            )
        else:
            st.caption(
                "Automatically preserves the last simulated event, including any "
                "additional measurement. This is a comparison between DIFFERENT "
                "events, not before/after sampling within one event."
            )
            prev_col, curr_col = st.columns(2)
            with prev_col:
                st.metric("Previous seed", prior_event.parameters.seed)
                if st.session_state.demo_reveal:
                    st.caption("Previous true source: " + zone_label(prior_event.true_source))
                st.caption(
                    "Previous observed readings: " +
                    str(sum(r is not None for r in prior_event.readings.values())) + "/8"
                )
            with curr_col:
                st.metric("Current seed", snap.parameters.seed)
                if st.session_state.demo_reveal:
                    st.caption("Current true source: " + zone_label(snap.true_source))
                st.caption(
                    "Current observed readings: " +
                    str(sum(r is not None for r in snap.readings.values())) + "/8"
                )
            try:
                if st.session_state.get("ml_enabled", False) and not real_dataset_selected:
                    trained_models = load_ml_artifacts()
                    previous_rows = all_current_predictions(trained_models, prior_event)
                    current_rows = all_current_predictions(trained_models, snap)
                else:
                    previous_graph, _ = graph_for_snapshot(prior_event)
                    current_graph, _ = graph_for_snapshot(snap)
                    previous_rows = pd.DataFrame([
                        {"model": ARGMAX_LABEL,
                         "predicted_source": predict_baseline(prior_event.readings)},
                        {"model": GRAPH_MODEL_NAME,
                         "predicted_source": previous_graph},
                    ])
                    current_rows = pd.DataFrame([
                        {"model": ARGMAX_LABEL,
                         "predicted_source": predict_baseline(snap.readings)},
                        {"model": GRAPH_MODEL_NAME,
                         "predicted_source": current_graph},
                    ])
                event_comparison = comparison_table(
                    prior_event, snap, previous_rows, current_rows,
                    reveal=st.session_state.demo_reveal,
                )
                st.markdown("**How the models responded to two different events**")
                with st.container():
                    visible_events = display_zone_columns(
                        event_comparison, ["Previous Prediction", "Current Prediction"]
                    )
                    visible_events["Model"] = visible_events["Model"].map(method_label)
                    st.dataframe(visible_events, hide_index=True, use_container_width=True)
                st.markdown("**Quick takeaways**")
                for takeaway in scenario_takeaways(
                    prior_event, snap, event_comparison,
                    reveal=st.session_state.demo_reveal,
                ):
                    st.write("• " + takeaway)
            except (FileNotFoundError, ValueError) as error:
                st.warning(f"Scenario comparison unavailable: {error}")
            st.button(
                "Clear Previous Comparison",
                key="clear_previous_scenario", on_click=clear_previous_scenario,
            )


with live:
    st.markdown('<div class="aps-notice">The green ring indicates the Argmax Baseline prediction: the zone with the highest observed sensor reading. The purple ring identifies the additional sample.</div>', unsafe_allow_html=True)
    st.write("")
    prediction = predict_baseline(snap.readings)
    graph_guess, _ = graph_for_snapshot(snap)
    metrics = st.columns(5)
    metrics[0].metric("Available readings", f"{sum(x is not None for x in snap.readings.values())}/8")
    metrics[1].metric(ARGMAX_LABEL, zone_label(prediction))
    metrics[2].metric("Graph Likelihood", zone_label(graph_guess))
    metrics[3].metric("Sensor noise", f"{params.noise_std:.2f}")
    metrics[4].metric("Missing probability", f"{params.missing_rate:.0%}")
    if st.session_state.get("ml_enabled", False) and not real_dataset_selected:
        try:
            live_ml_predictions = predict_models(load_ml_artifacts(), snap.readings)
            ml_cols = st.columns(2)
            for column, (_, result) in zip(ml_cols, live_ml_predictions.iterrows()):
                zone = result["predicted_source"]
                column.metric(method_label(result["model"]), zone_label(zone))
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"ML model integration: {exc}")
    l, r = st.columns([1.75, 1], gap="large")
    with l:
        st.subheader("Eight-Zone Facility")
        live_view = st.radio(
            "Facility visualization", ["3D Rooms", "2D Network"],
            key="live_facility_view", horizontal=True,
        )
        st.toggle("Reveal hidden source", key="reveal_truth", on_change=sync_live_reveal)
        if live_view == "2D Network":
            with st.expander("Edit schematic facility positions"):
                st.caption("Changes affect the 2D display only. Canonical graph connections, simulation inputs, and 3D rooms remain unchanged.")
                positions_frame = pd.DataFrame([
                    {"Zone": zone, "X": POS[zone][0], "Y": POS[zone][1]}
                    for zone in sorted(POS)
                ])
                edited_positions = st.data_editor(
                    positions_frame, disabled=["Zone"], hide_index=True,
                    use_container_width=True, key="aps_2d_position_editor",
                )
                numeric = edited_positions[["X", "Y"]].apply(pd.to_numeric, errors="coerce")
                if numeric.notna().all().all():
                    updated = {
                        zone: (float(x), float(y))
                        for zone, x, y in zip(
                            edited_positions["Zone"], numeric["X"], numeric["Y"]
                        )
                    }
                    if set(updated) == set(POS):
                        POS.update(updated)
                        st.session_state["facility_positions"] = updated
                else:
                    st.warning("Every X/Y coordinate must be numeric; keeping the last valid layout.")
        if live_view == "3D Rooms":
            live_figure = facility_3d_plot(
                snap, build_facility(), predict_baseline(snap.readings),
                show_source=st.session_state.reveal_truth,
                selected_zone=st.session_state.live_selected_zone,
            )
        else:
            live_figure = facility_plot(snap, st.session_state.reveal_truth)
        st.plotly_chart(
            live_figure, use_container_width=True, key="aps_live_facility",
            config={"displaylogo": False, "scrollZoom": True},
        )
        if live_view == "3D Rooms":
            st.caption(
                "Rotate and zoom the facility. Blue = low, amber = high, gray = unavailable. "
                "Green = Argmax prediction, purple = additional sample, gold = revealed source."
            )
        else:
            st.caption("Graph edges show connectivity, not physical distances or airflow.")
    with r:
        st.subheader("Sensor Readings")
        room = st.selectbox(
            "Inspect a Room", sorted(snap.readings),
            key="live_selected_zone", format_func=zone_label,
        )
        room_reading = snap.readings[room]
        st.caption(
            f"{zone_label(room)}: "
            + ("No available reading" if room_reading is None else f"Signal {room_reading:.3f}")
            + " | Connected to: "
            + ", ".join(zone_label(z) for z in sorted(build_facility().neighbors(room)))
        )
        st.plotly_chart(reading_plot(snap), use_container_width=True,
                        key="aps_live_readings", config={"displaylogo": False})
        st.subheader("One Additional Measurement")
        st.caption("Compare a manual additional sample with model-assisted sampling that selects a currently unobserved zone.")
        candidates = sorted([z for z, value in snap.readings.items() if value is None])
        if snap.requested_zone is None and candidates:
            target = st.selectbox("Sample location", candidates, key="manual_zone", format_func=zone_label)
            if st.button("Request manual sample", use_container_width=True):
                st.session_state.pop("auto_sample_details", None)
                st.session_state.active_snapshot = sample_one_more(snap, target)
                st.rerun()
            selector_model = st.selectbox(
                "Information-gain selector", ["Logistic Regression", "Random Forest", GRAPH_MODEL_NAME],
                key="adaptive_selector_model", format_func=method_label,
            )
            if st.button("AI selects next zone", type="primary", use_container_width=True):
                try:
                    prior = sampling_prior(selector_model, snap)
                    choice = choose_next_zone_blind(
                        build_facility(), snap.readings, prior,
                    )
                    if choice is not None:
                        st.session_state.active_snapshot = sample_one_more(snap, choice.zone)
                        st.session_state.auto_sample_details = {
                            "model": selector_model,
                            "zone": choice.zone,
                            "gain": choice.expected_gain_bits,
                        }
                        if selector_model != GRAPH_MODEL_NAME:
                            st.session_state.ml_enabled = True
                        st.rerun()
                except (FileNotFoundError, ValueError) as error:
                    st.error(f"Adaptive selection failed: {error}")
        elif snap.requested_zone:
            st.success(f"New reading at {zone_label(snap.requested_zone)}: {snap.requested_reading:.3f}")
            selected = st.session_state.get("auto_sample_details")
            if selected:
                st.caption(
                    f"{selected['model']} selected {zone_label(selected['zone'])} "
                    f"(estimated information gain: {selected['gain']:.3f} bits)."
                )
            if st.button("Reset sampling", use_container_width=True):
                st.session_state.active_snapshot = simulate(params)
                st.session_state.pop("auto_sample_details", None)
                st.rerun()
        else:
            st.info("No unavailable zone remains to sample.")
        if st.session_state.reveal_truth:
            before, after = baseline_error(snap, after_sample=False), baseline_error(snap)
            st.write(f"True source: {zone_label(snap.true_source)}")
            st.write(f"Initial Argmax: {zone_label(snap.initial_prediction)} | error: {before if before is not None else 'N/A'}")
            st.write(f"Current Argmax: {zone_label(prediction)} | error: {after if after is not None else 'N/A'}")
    table = pd.DataFrame([
        {"zone": z, "initially_selected": z in snap.initially_selected, "reading": snap.readings[z]}
        for z in sorted(snap.readings)
    ])
    with st.expander("View and export current sensor data"):
        shown_readings = table.rename(columns={
            "zone": "Zone", "initially_selected": "Initially Selected", "reading": "Signal Reading"
        })
        shown_readings["Zone"] = shown_readings["Zone"].map(zone_label)
        st.dataframe(shown_readings, hide_index=True, use_container_width=True)
        st.download_button("Download CSV", table.to_csv(index=False).encode(), file_name="aps_sensor_readings.csv", mime="text/csv")

with models_tab:
    st.subheader("Machine-Learning Source Localization")
    st.write(
        "Compare original Logistic Regression and Random Forest against versions trained "
        "with additional sparse/noisy views of the **selected dataset's training partition only**. "
        "Accuracy is measured on the same untouched held-out test partition."
    )
    st.caption(
        "Graph-Aware Bayesian Inference uses the public eight-zone graph and "
        "a predefined range of plausible signal/noise parameters. It integrates "
        "over those unknown values rather than reading actual simulation settings. "
        "It is a model-based estimator, not a trained classifier."
    )
    if st.button(
        "Train and Evaluate Models",
        type="primary", disabled=not dataset_ready or st.session_state.get("ml_enabled", False),
        key="comparison_train_models",
    ):
        st.session_state.ml_enabled = True
    st.caption("The demonstration and comparison share the selected dataset and fitted models. "
               "Repeated preparation is unnecessary; fitted models are cached. "
               "Use Real-World Evaluation for independent METEC experiments.")
    if not st.session_state.get("ml_enabled", False):
        st.info("Compare Logistic Regression and Random Forest against the rule-based Maximum-Sensor-Reading (Argmax) Baseline.")
    else:
        try:
            trained = load_ml_artifacts()
            st.success("Models ready — existing fitted results are reused on subsequent runs.")
            if trained.data_domain == "metec_real":
                st.warning(
                    "METEC FIELD PILOT: Real methane concentrations from 17 controlled "
                    "release events. The five source groups are mapped to nearby sensor "
                    "zones; this is a proxy-label classification task. Training/test "
                    "splits are by release ID. The synthetic APS graph model and graph "
                    "error are not applicable to this real sensor geometry."
                )
            st.caption(
                f"Dataset: {dataset_display_name(trained.source_path)} | "
                f"Training: {trained.train_count:,} "
                f"{'measurement windows' if trained.data_domain == 'metec_real' else 'independent scenarios'} | "
                f"Augmented training views: {trained.augmented_train_count:,} | "
                f"Held-out test: {trained.test_count:,} "
                f"{'windows from held-out releases' if trained.data_domain == 'metec_real' else 'untouched scenarios'}"
            )
            if trained.data_domain == "metec_real":
                st.caption(
                    f"Independent controlled-release experiments: {trained.independent_event_count}. "
                    "Predictions estimate a source group represented by its closest sensor, "
                    "not an exact leak coordinate."
                )
            scores = trained.scores.copy()
            shown_scores = scores.copy()
            shown_scores["model"] = shown_scores["model"].map(method_label)
            shown_scores["accuracy"] = shown_scores["accuracy"].map(lambda x: f"{x:.1%}")
            shown_scores["mean_graph_error"] = shown_scores["mean_graph_error"].map(
                lambda x: "N/A" if pd.isna(x) else f"{x:.3f}"
            )
            shown_scores.columns = ["Model", "Exact accuracy", "Mean graph error (edges)", "Test scenarios"]
            st.dataframe(shown_scores, hide_index=True, use_container_width=True)
            fig = go.Figure(go.Bar(
                x=scores["accuracy"] * 100,
                y=scores["model"].map(method_label),
                orientation="h",
                marker_color=[
                    "#7389A5" if "(Original)" in name else
                    "#EDB978" if name == GRAPH_MODEL_NAME else
                    CYAN if name in ("Logistic Regression", "Random Forest") else GREEN
                    for name in scores["model"]
                ],
                text=[f"{v:.1%}" for v in scores["accuracy"]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=13),
            ))
            fig.update_layout(
                title="Held-out exact-source accuracy",
                xaxis=dict(title="Accuracy (%)", range=[0, 115], gridcolor="#26384f", dtick=20),
                yaxis=dict(autorange="reversed"),
                paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color=MUTED),
                height=440, margin=dict(t=70, l=285, r=45, b=65), showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True, key="aps_heldout_accuracy")
            if trained.data_domain == "metec_real":
                st.info(
                    "The current live APS scenario represents a DIFFERENT facility. "
                    "Cross-domain inference with these real-data models is not shown. "
                    "The held-out performance above uses recorded METEC measurements."
                )
            else:
                st.subheader("Predictions on the Current Scenario")
                current_predictions = all_current_predictions(trained, snap)
                initial_predictions = all_current_predictions(trained, simulate(params))
                display_predictions = current_predictions.copy()
                reveal_scoring = bool(
                    st.session_state.get("demo_reveal", False)
                    or st.session_state.get("reveal_truth", False)
                )
                if reveal_scoring:
                    display_predictions = score_current_predictions(
                        display_predictions, snap.true_source
                    )
                display_predictions["max_class_probability"] = display_predictions[
                    "max_class_probability"
                ].map(lambda p: "N/A" if pd.isna(p) else f"{p:.1%}")
                display_predictions = display_predictions.rename(columns={
                    "model": "Model",
                    "predicted_source": "Predicted Source",
                    "max_class_probability": "Top Model Probability",
                })
                display_predictions["Model"] = display_predictions["Model"].map(method_label)
                display_predictions["Predicted Source"] = display_predictions["Predicted Source"].map(zone_label)
                st.dataframe(display_predictions, hide_index=True, use_container_width=True)
                if not reveal_scoring:
                    st.caption("Reveal the true source in APS Demonstration or Live Facility to show correctness and graph-distance error.")
                if snap.requested_zone is not None:
                    before_after = initial_predictions[["model", "predicted_source"]].merge(
                        current_predictions[["model", "predicted_source"]],
                        on="model", suffixes=("_before", "_after")
                    )
                    before_after.columns = ["Model", "Before", "After"]
                    if reveal_scoring:
                        before_after = score_before_after(before_after, snap.true_source)
                    before_after["Model"] = before_after["Model"].map(method_label)
                    before_after = display_zone_columns(before_after, ["Before", "After"])
                    st.caption(f"Prediction comparison after sampling {zone_label(snap.requested_zone)}")
                    st.dataframe(before_after, hide_index=True, use_container_width=True)
            by_condition = trained.test_predictions.groupby(
                ["scenario_type", "model"]
            )["correct"].mean().reset_index()
            condition_fig = go.Figure()
            for model_name, data in by_condition.groupby("model", sort=False):
                condition_fig.add_trace(go.Scatter(
                    name=method_label(model_name),
                    mode="lines+markers",
                    x=data["scenario_type"].map(condition_label),
                    y=data["correct"] * 100,
                    marker=dict(size=8),
                ))
            condition_fig.update_layout(
                title="Held-out accuracy by measured release type" if trained.data_domain == "metec_real"
                      else "Held-out accuracy by synthetic condition",
                yaxis=dict(range=[0, 105], title="Accuracy (%)", gridcolor="#26384f"),
                paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color=MUTED),
                height=470, margin=dict(t=65, l=55, r=45, b=130),
                legend=dict(orientation="h", y=-0.46, x=0),
            )
            st.plotly_chart(condition_fig, use_container_width=True, key="aps_condition_accuracy")
            st.download_button(
                "Download held-out prediction records",
                trained.test_predictions.to_csv(index=False).encode("utf-8"),
                file_name="aps_holdout_model_predictions.csv", mime="text/csv"
            )
            st.caption(
                "Original and robust classifiers use the same training partition "
                "and untouched held-out test partition. More training views do not "
                "guarantee better generalization. METEC windows from one release "
                "are dependent, so this is a small exploratory field-data pilot, "
                "not a field-validated pathogen localization system."
                if trained.data_domain == "metec_real" else
                "Original and augmented classifiers share the same training IDs "
                "and are tested on unseen events. Graph inference uses its "
                "prespecified synthetic facility model and unknown signal parameters. "
                "Model probabilities are not calibrated."
            )
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"Unable to train or evaluate models: {exc}")
            st.session_state.ml_enabled = False

with adaptive_tab:
    st.subheader("Does Intelligent Sensor Selection Actually Help?")
    st.write(
        "Compare no additional measurement, one random measurement, and "
        "one model-selected measurement on exactly the same seeded scenarios. "
        "Both sampling strategies are allowed one extra measurement."
    )
    c_trials, c_method = st.columns([1, 2])
    with c_trials:
        experiment_trials = st.slider(
            "Matched simulated events", min_value=20, max_value=200,
            value=60, step=20, key="adaptive_trial_count",
        )
    with c_method:
        selected_models = st.multiselect(
            "Models to evaluate",
            ["Logistic Regression", "Random Forest", GRAPH_MODEL_NAME,
             "Logistic Regression (Original)", "Random Forest (Original)"],
            default=["Logistic Regression", "Random Forest", GRAPH_MODEL_NAME],
            key="adaptive_evaluation_models",
        )
    if real_dataset_selected:
        st.info(
            "Adaptive-sampling comparisons use the synthetic APS facility and graph. "
            "Select APS Synthetic Benchmark for this tab; real METEC evaluation is "
            "available in Model Comparison."
        )
    if st.button("Run matched sampling experiment", type="primary",
                 disabled=real_dataset_selected):
        if not selected_models:
            st.error("Select at least one model.")
        else:
            try:
                st.session_state.adaptive_results = compare_sampling_policies(
                    load_ml_artifacts(), params,
                    trials=experiment_trials,
                    model_names=tuple(selected_models),
                )
            except (FileNotFoundError, ValueError) as error:
                st.error(f"Adaptive experiment failed: {error}")
    matched = st.session_state.get("adaptive_results")
    if matched is None:
        st.info("Run the experiment to generate paired comparisons and accuracy charts.")
    else:
        summary = summarize_comparison(matched)
        results_view = summary.copy()
        results_view["model"] = results_view["model"].map(method_label)
        results_view["accuracy"] = results_view["accuracy"].map(lambda a: f"{a:.1%}")
        results_view["mean_graph_error"] = results_view["mean_graph_error"].map(
            lambda x: "N/A" if pd.isna(x) else f"{x:.3f}"
        )
        results_view["additional_samples"] = results_view["additional_samples"].map(
            lambda x: f"{x:.1f}"
        )
        results_view.columns = [
            "Model", "Sampling strategy", "Trials", "Exact-source accuracy",
            "Mean graph error (edges)", "Extra samples per run",
        ]
        st.dataframe(results_view, hide_index=True, use_container_width=True)
        if "source_initially_observed" in matched:
            missing_cases = matched[matched["source_initially_observed"] == 0]
            if not missing_cases.empty:
                st.markdown("**When the source's own sensor was unavailable**")
                missing_scores = missing_cases.groupby(
                    ["model", "strategy"], sort=False
                ).agg(
                    Trials=("correct", "size"),
                    Accuracy=("correct", "mean"),
                ).reset_index()
                missing_scores["Accuracy"] = missing_scores["Accuracy"].map(
                    lambda value: f"{value:.1%}"
                )
                missing_scores.columns = ["Model", "Sampling strategy", "Trials", "Accuracy"]
                st.dataframe(missing_scores, hide_index=True, use_container_width=True)
        fig = go.Figure()
        label_map = {
            "static": "No additional sample",
            "random": "Random selection",
            "information_gain": "Expected information gain",
        }
        for name, group in summary.groupby("model", sort=False):
            fig.add_trace(go.Bar(
                name=method_label(name),
                x=[label_map[x] for x in group["strategy"]],
                y=group["accuracy"] * 100,
                text=[f"{a:.1%}" for a in group["accuracy"]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=13),
            ))
        fig.update_layout(
            barmode="group", title="Accuracy on matched simulated events",
            yaxis=dict(title="Exact-source accuracy (%)", range=[0, 115],
                       gridcolor="#27394e", dtick=20),
            paper_bgcolor=PANEL, plot_bgcolor=PANEL,
            font=dict(color=MUTED), height=440,
            margin=dict(t=75, l=58, r=30, b=110),
            legend=dict(orientation="h", x=0, y=-0.32),
        )
        st.plotly_chart(fig, use_container_width=True, key="aps_adaptive_accuracy")
        for name, group in summary.groupby("model", sort=False):
            rates = dict(zip(group["strategy"], group["accuracy"]))
            st.caption(
                f"{method_label(name)}: information gain vs. random = "
                f"{100 * (rates['information_gain'] - rates['random']):+.1f} "
                f"percentage points. A negative value means random sampling did better."
            )
        st.download_button(
            "Download paired experiment CSV",
            matched.to_csv(index=False).encode("utf-8"),
            file_name="aps_sampling_policy_comparison.csv", mime="text/csv",
        )
        with st.expander("Inspect all paired predictions"):
            display_matched = matched.rename(columns={
                "run_id": "Trial", "seed": "Seed", "model": "Model", "strategy": "Sampling Strategy",
                "true_source": "True Source", "predicted_source": "Predicted Source",
                "correct": "Correct", "graph_distance": "Graph Error",
                "sampled_zone": "Sampled Zone", "extra_samples": "Additional Samples",
                "expected_gain_bits": "Expected Gain (bits)", "noise_std": "Noise SD",
                "missing_rate": "Missing Probability", "initial_sensors": "Initial Sensors",
                "source_intensity": "Source Intensity", "decay_rate": "Distance Decay",
            })
            display_matched = display_zone_columns(
                display_matched, ["True Source", "Predicted Source", "Sampled Zone"]
            )
            display_matched["Sampling Strategy"] = display_matched["Sampling Strategy"].map(condition_label)
            st.dataframe(display_matched, hide_index=True, use_container_width=True)
    st.caption(
        "This is a controlled spatial snapshot simulation. Source truth is used "
        "only for scoring. ML-driven information gain uses uncalibrated class "
        "probabilities. Graph inference and the sampling planner both integrate "
        "over a prespecified range of signal parameters; neither receives actual "
        "event intensity, decay or noise settings. Graph inference still assumes "
        "the simulator's graph topology and signal family. Neither augmentation nor sampling "
        "is guaranteed to outperform the original models or random sampling."
    )


with batch_tab:
    st.subheader("Experiment Lab")
    st.markdown("**Repeated simulation tests, not model training**")
    st.caption(
        "Choose 20 to 300 new seeded events. Each event has a randomly assigned hidden "
        "source and simulated sensor readings based on the sidebar's noise, missingness "
        "and other signal settings. The source selector in the sidebar is ignored for "
        "these batch trials. This lab tests the training-free Argmax baseline only."
    )
    with st.expander("What happens in each trial, and what is measured?", expanded=False):
        st.markdown(
            "1. **Generate:** Assign a random source and simulate sensor readings with "
            "the selected conditions and a reproducible seed.\n"
            "2. **Predict:** Argmax chooses the zone with the highest available reading. "
            "No classifier is fitted or retrained.\n"
            "3. **Score:** Compare its prediction with the hidden source. Record exact "
            "accuracy, shortest-path graph error, and missing readings.\n"
            "4. **Summarize:** Show overall accuracy, a confusion matrix, and accuracy "
            "grouped by how many sensor readings were missing."
        )
        st.caption(
            "To compare Logistic Regression, Random Forest, or information-gain sampling, "
            "use Model Comparison, Adaptive Sampling, or the saved evaluation below."
        )
    controls_left, controls_right = st.columns([1, 2], gap="large")
    with controls_left:
        n = st.slider(
            "Simulated events (not training examples)",
            20, 300, 100, 20, key="batch_trial_count",
        )
    with controls_right:
        st.write("")
        st.button(
            "Run Argmax Trials", type="primary", key="run_argmax_trials",
            use_container_width=True,
            on_click=lambda: st.session_state.update(
                batch_results=pd.DataFrame(batch_baseline(params, n=int(st.session_state.batch_trial_count)))
            ),
        )
    results = st.session_state.get("batch_results")
    if results is None:
        st.info("Choose the trial count and run the experiment to see its results.")
    else:
        accuracy = results["correct"].mean()
        graph_error = results["graph_distance"].mean()
        missing = results["predicted_source"].isna().sum()
        c1, c2, c3 = st.columns(3)
        c1.metric("Exact-source accuracy", f"{accuracy:.1%}")
        c2.metric("Mean graph error", f"{graph_error:.2f} edges" if pd.notna(graph_error) else "N/A")
        c3.metric("No-reading trials", f"{missing}/{len(results)}")
        st.caption(
            "Correct means the predicted zone exactly matches the simulated source. "
            "Graph error counts shortest-path edges from the prediction to the source; "
            "lower is better. All trials count toward accuracy, including abstentions."
        )

        zone_order = sorted(build_facility().nodes)
        confusion = prediction_counts(results, zone_order)
        missing_summary = accuracy_by_missingness(results, total_zones=len(zone_order))
        left_chart, right_chart = st.columns(2, gap="large")
        with left_chart:
            heatmap = go.Figure(go.Heatmap(
                z=confusion.to_numpy(),
                x=[zone_label(z) for z in confusion.columns],
                y=[zone_label(z) for z in confusion.index],
                colorscale="Blues",
                text=confusion.to_numpy(),
                texttemplate="%{text}",
                hovertemplate="True: %{y}<br>Predicted: %{x}<br>Trials: %{z}<extra></extra>",
            ))
            heatmap.update_layout(
                title="Where predictions were correct or confused",
                xaxis_title="Predicted source", yaxis_title="Actual source",
                paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color=MUTED),
                height=405, margin=dict(l=70, r=15, t=65, b=90),
            )
            st.plotly_chart(heatmap, use_container_width=True, key="aps_argmax_confusion")
        with right_chart:
            missing_fig = go.Figure(go.Bar(
                x=missing_summary["missing_readings"],
                y=missing_summary["accuracy"] * 100,
                text=[f"n={v}" for v in missing_summary["trials"]],
                textposition="outside", marker_color=CYAN,
                customdata=missing_summary["trials"],
                hovertemplate="%{x} missing readings<br>Accuracy %{y:.1f}%<br>Trials %{customdata}<extra></extra>",
            ))
            missing_fig.update_layout(
                title="Accuracy by missing-reading count",
                xaxis=dict(title="Unavailable zones (of 8)", dtick=1),
                yaxis=dict(title="Exact-source accuracy (%)", range=[0, 115]),
                paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color=MUTED),
                height=405, margin=dict(l=60, r=15, t=65, b=75),
            )
            st.plotly_chart(missing_fig, use_container_width=True, key="aps_argmax_missingness")
        st.caption(
            "Confusion matrix rows are true sources and columns are predicted sources. "
            "The missingness chart groups trials by how many sensor values were unavailable. "
            "Both plots use the same simulated batch, not uploaded observations."
        )

        with st.expander("Per-zone accuracy, downloads, and individual trial records", expanded=False):
            by_source = results.groupby("true_source").agg(
                accuracy=("correct", "mean"), trials=("correct", "size")
            ).reset_index()
            source_fig = go.Figure(go.Bar(
                x=by_source["true_source"].map(zone_label),
                y=by_source["accuracy"] * 100, marker_color=CYAN,
                customdata=by_source["trials"],
                hovertemplate="%{x}: %{y:.1f}% (n=%{customdata})<extra></extra>",
            ))
            source_fig.update_layout(
                title="Argmax accuracy by true source",
                height=325, paper_bgcolor=PANEL, plot_bgcolor=PANEL,
                font=dict(color=MUTED),
                yaxis=dict(title="Accuracy (%)", range=[0, 110]),
            )
            st.plotly_chart(source_fig, use_container_width=True, key="aps_baseline_accuracy")
            st.download_button(
                "Download confusion matrix CSV", confusion.to_csv().encode("utf-8"),
                file_name="aps_argmax_confusion_matrix.csv", mime="text/csv",
            )
            st.download_button(
                "Download trial records", results.to_csv(index=False).encode(),
                file_name="aps_baseline_trials.csv", mime="text/csv",
            )
            records = results.rename(columns={
                "run_id": "Trial", "seed": "Seed", "true_source": "True Source",
                "predicted_source": "Predicted Source", "correct": "Correct",
                "graph_distance": "Graph Error", "observed_count": "Available Readings",
                "initial_sensors": "Initially Sampled", "noise_std": "Noise SD",
                "missing_rate": "Missing Probability",
                "source_intensity": "Source Intensity", "decay_rate": "Distance Decay",
            })
            records = display_zone_columns(records, ["True Source", "Predicted Source"])
            st.dataframe(records, use_container_width=True, hide_index=True)
    with st.expander("Saved evaluation: model and sampling comparison", expanded=False):
        st.caption(
            "Four conditions, 100 matched events per condition. Static takes no extra sample; "
            "random and information gain each take one. These results were generated "
            "with the repository's default dataset using Scripts/prepare_demo_results.py."
        )
        if st.session_state.get("aps_dataset_choice") not in (
            None, str(default_dataset_path().relative_to(ROOT)),
        ):
            st.warning(
                "These saved aggregate results belong to the default repository "
                "training dataset, NOT the CSV currently selected above. For a "
                "comparison fitted to your chosen CSV, use Model Comparison or "
                "run Adaptive Sampling. The Experiment Lab baseline trials "
                "themselves do not require training data."
            )
        summary_path = ROOT / "Results" / "Demo" / "sampling_summary.csv"
        if summary_path.is_file():
            saved = pd.read_csv(summary_path)
            if "Graph-Aware Likelihood (Known Params)" in set(saved.get("model", [])):
                st.warning(
                    "These saved experimental results belong to the previous "
                    "parameter-aware sampling system. All information-gain chart "
                    "values are out of date. Regenerate with: "
                    "python Scripts/prepare_demo_results.py"
                )
            else:
                required = {"condition", "model", "strategy", "trials", "accuracy",
                            "mean_graph_error", "mean_additional_samples"}
                if not required.issubset(saved):
                    st.error("Evaluation results could not be displayed because the saved summary is incomplete.")
                else:
                    selected_condition = st.selectbox(
                        "Evaluation condition", sorted(saved["condition"].unique()),
                        key="demo_result_condition",
                    )
                    subset = saved[saved["condition"] == selected_condition].copy()
                    methods = sorted(subset["model"].unique())
                    preferred = ["Logistic Regression", "Random Forest", GRAPH_MODEL_NAME]
                    shown_methods = st.multiselect(
                        "Methods shown in chart and table", methods,
                        default=[name for name in preferred if name in methods],
                        key="demo_results_models", format_func=method_label,
                    )
                    if GRAPH_MODEL_NAME not in methods:
                        st.info(
                            "Saved evaluations predate the new graph-aware method. "
                            "Recalculate the repeated trials to compare the upgraded system."
                        )
                    subset = subset[subset["model"].isin(shown_methods)].copy()
                    subset["strategy"] = subset["strategy"].map({
                        "static": "No Additional Sample",
                        "random": "Random Extra Sample",
                        "information_gain": "Information-Gain Sample",
                    })
                    fig = go.Figure()
                    for model_name, group in subset.groupby("model", sort=False):
                        fig.add_trace(go.Bar(
                            name=method_label(model_name), x=group["strategy"],
                            y=group["accuracy"] * 100,
                            text=group["accuracy"].map(lambda v: f"{v:.1%}"),
                            textposition="outside",
                            cliponaxis=False,
                            textfont=dict(size=13),
                        ))
                    fig.update_layout(
                        title=f"Measured accuracy: {selected_condition}",
                        barmode="group", height=440,
                        yaxis=dict(range=[0, 115], title="Exact-source accuracy (%)",
                                   gridcolor="#33475D", dtick=20),
                        margin=dict(t=70, l=65, r=30, b=110),
                        legend=dict(orientation="h", x=0, y=-0.32),
                        paper_bgcolor=PANEL, plot_bgcolor=PANEL,
                        font=dict(color=MUTED),
                    )
                    st.plotly_chart(fig, use_container_width=True, key="aps_demo_results")
                    st.caption(
                        "Both random and information-gain strategies use one additional measurement; "
                        "the static strategy uses none. Results are based on repeated synthetic trials."
                    )
                    metrics_table = subset[[
                        "model", "strategy", "trials", "accuracy",
                        "mean_graph_error", "mean_additional_samples",
                    ]].copy()
                    metrics_table["accuracy"] = metrics_table["accuracy"].map(lambda v: f"{v:.1%}")
                    metrics_table["mean_graph_error"] = metrics_table["mean_graph_error"].map(
                        lambda v: "N/A" if pd.isna(v) else f"{v:.2f}"
                    )
                    metrics_table["mean_additional_samples"] = metrics_table["mean_additional_samples"].map(
                        lambda v: f"{v:.1f}"
                    )
                    metrics_table.columns = [
                        "Model", "Sampling Strategy", "Trials", "Accuracy",
                        "Mean Graph Error (Edges)", "Additional Measurements",
                    ]
                    metrics_table["Model"] = metrics_table["Model"].map(method_label)
                    if "missing_source_accuracy" in subset:
                        metrics_table["Source Unobserved Accuracy"] = subset[
                            "missing_source_accuracy"
                        ].map(lambda v: "N/A" if pd.isna(v) else f"{v:.1%}")
                    st.dataframe(metrics_table, hide_index=True, use_container_width=True)
                    st.caption(
                        "Source Unobserved Accuracy measures trials where the true source's "
                        "initial sensor reading was missing. All results use seeded independent "
                        "synthetic events. Blind graph inference marginalizes unknown "
                        "physical parameters instead of using true scenario settings."
                    )
        else:
            st.info("Repeated-trial evaluation results are not available for display.")

with about:
    st.subheader("Research Question")
    st.markdown(
        "**Can machine learning identify the hidden source of a simulated contamination "
        "event using noisy or missing sensor readings, and can one strategically selected "
        "additional measurement improve source localization?**"
    )
    st.subheader("Localization Algorithms")
    st.markdown(
        "**1. Maximum-Sensor-Reading (Argmax) Baseline:** A deterministic "
        "reference algorithm selecting the highest observed signal without training.\n"
        "**2. Logistic Regression:** A supervised multiclass classifier using "
        "eight readings and eight missingness flags.\n"
        "**3. Random Forest:** An ensemble of supervised decision trees using "
        "the same features.\n"
        "**4. Graph-Aware Bayesian Inference:** A model-based source estimator "
        "that tests all eight candidate source zones, including unobserved rooms, "
        "against a range of plausible signal intensities, graph decay values "
        "and sensor noise levels. It integrates out these unknown parameters "
        "without using the true event configuration."
    )
    st.markdown(
        "**Robust training:** The original ML classifiers are retained as "
        "reference controls. The upgraded classifiers also learn from randomly "
        "masked and additionally noised *training-only* views with 2–7 potentially "
        "observed zones. Validation and held-out test examples are never augmented. "
        "Accuracy is measured against unchanged test data; improvements are not assumed."
    )
    st.markdown(r"**Argmax prediction:** $\hat{s} = \underset{i \in O}{\operatorname{arg\,max}}\; r_i$")
    st.subheader("Experimental Method")
    st.markdown(
        "1. **Simulate:** Assign a hidden source to one of eight connected zones. "
        "Signals decrease with graph distance, with adjustable noise and missing observations.\n"
        "2. **Predict:** Compare the Maximum-Sensor-Reading (Argmax) Baseline against Logistic Regression "
        "and Random Forest trained on synthetic observations.\n"
        "3. **Sample:** Select one extra measurement at random or at the zone with "
        "the highest estimated information gain. Both strategies use the same budget.\n"
        "4. **Evaluate:** Measure exact-source accuracy and shortest-path error "
        "against the simulator's known ground truth over repeated events."
    )
    st.subheader("Interpretation and Limitations")
    st.write(
        "The network is an idealized spatial graph, not a real building or airflow simulation. "
        "Each event represents a single spatial snapshot, not contamination spreading through time."
    )
    st.write(
        "Higher expected information gain does not guarantee higher source-identification accuracy. "
        "We compare the results empirically, and the classifiers' probabilities have not been calibrated."
    )


with real_tab:
    from OB.real_evaluation_ui import render_real_evaluation

    render_real_evaluation(ROOT)
