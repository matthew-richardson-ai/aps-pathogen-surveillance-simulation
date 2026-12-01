"""Streamlit real-world evaluation, independent of APS demonstration state."""
from pathlib import Path
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from Localization.dataset_catalog import ZONES, dataset_display_name, read_dataset
from Localization.ml_pipeline import train_models
from Localization.real_evaluation import (
    diagnostics, grouped_cv, masked_readings, real_partitions,
    recorded_readings, replay_predictions, tune_on_validation,
)


def sensor_name(value):
    if pd.isna(value):
        return "No prediction"
    return str(value).replace("zone_", "Sensor ")


def model_name(value):
    return {
        "Strongest sensor": "Argmax Baseline",
        "Logistic Regression": "Logistic Regression (Robust)",
        "Random Forest": "Random Forest (Robust)",
    }.get(value, value)


@st.cache_resource(show_spinner="Training and evaluating real-data models...")
def _prepare(path, size, modified):
    frame = read_dataset(dataset_path=path)
    real_partitions(frame)
    return frame, train_models(dataset_path=path), time.monotonic()


@st.cache_data(show_spinner="Running release-grouped cross-validation...")
def _cv(path, size, modified):
    return grouped_cv(read_dataset(dataset_path=path))


@st.cache_data(show_spinner="Selecting parameters on validation releases...")
def _tune(path, size, modified):
    return tune_on_validation(read_dataset(dataset_path=path))


def _percent(value):
    return f"{value:.1%}" if pd.notna(value) else "N/A"


def _show_diagnostics(frame, artifacts):
    records, summary, random_expected, majority = diagnostics(frame, artifacts)
    summary["model"] = summary["model"].map(model_name)
    for col in ("Window accuracy", "Mean release accuracy"):
        summary[col] = summary[col].map(_percent)
    st.dataframe(summary.rename(columns={"model": "Model"}), hide_index=True,
                 use_container_width=True)
    st.caption(
        f"Uniform random expected window accuracy: {random_expected:.1%}. "
        f"Training-majority predicts {sensor_name(majority)}. "
        "Mean release accuracy weights each independent release equally; "
        "window accuracy weights each recorded window equally."
    )
    model = st.selectbox("Confusion matrix model", records["model"].unique().tolist(),
                         format_func=model_name, key="real_eval_confusion_model")
    subset = records.loc[records["model"].eq(model)].copy()
    actual = subset["true_source"].map(sensor_name)
    predicted = subset["predicted_source"].map(sensor_name)
    labels = sorted(set(actual) | set(predicted))
    matrix = pd.crosstab(actual, predicted).reindex(index=labels, columns=labels, fill_value=0)
    fig = go.Figure(go.Heatmap(z=matrix.to_numpy(), x=labels, y=labels,
                              colorscale="Blues", text=matrix.to_numpy(),
                              texttemplate="%{text}", colorbar={"title": "Windows"}))
    fig.update_layout(title=f"Confusion matrix — {model_name(model)}",
                      xaxis_title="Predicted source proxy", yaxis_title="Recorded source proxy",
                      yaxis={"autorange": "reversed"}, height=430)
    st.plotly_chart(fig, use_container_width=True, key="real_eval_confusion")
    with st.expander("Individual held-out prediction records", expanded=False):
        show = records.copy()
        show["model"] = show["model"].map(model_name)
        for col in ("true_source", "predicted_source"):
            show[col] = show[col].map(sensor_name)
        st.dataframe(show[["group_id", "run_id", "model", "true_source",
                           "predicted_source", "correct"]], hide_index=True, use_container_width=True)
        st.download_button("Download real-data prediction records",
                           records.to_csv(index=False).encode("utf-8"),
                           file_name="metec_prediction_records.csv", mime="text/csv",
                           key="real_eval_download")


def _prediction_table(frame, truth=None):
    show = frame.copy()
    show["model"] = show["model"].map(model_name)
    if truth is not None:
        show["correct"] = show["predicted_source"].eq(truth).map({True: "Yes", False: "No"})
    show["predicted_source"] = show["predicted_source"].map(sensor_name)
    show["probability"] = show["probability"].map(_percent)
    return show.rename(columns={"model": "Model", "predicted_source": "Source proxy",
                                "probability": "Top probability", "correct": "Correct"})


def _show_replay(frame, artifacts, token):
    _, _, test = real_partitions(frame)
    st.caption("Replay one untouched test window. Only recorded values are revealed; "
               "no new physical measurement is generated. The graph-based APS "
               "facility estimator is intentionally excluded.")
    groups = test["group_id"].astype(str).unique().tolist()
    release = st.selectbox("Held-out release", groups, key="real_eval_release")
    windows = test.loc[test["group_id"].astype(str).eq(release)]
    window = st.selectbox("Recorded measurement window", windows["run_id"].tolist(),
                          key="real_eval_window")
    record = windows.loc[windows["run_id"].eq(window)].iloc[0]
    if "window_start_utc" in record and "window_end_utc" in record:
        st.caption(f"Recorded interval (UTC): {record['window_start_utc']} – {record['window_end_utc']}")
    available = [z for z, v in recorded_readings(record).items() if v is not None]
    if not available:
        st.warning("This recorded window has no available readings.")
        return
    # Widget keys are scoped to the exact dataset/window; no demo state changes.
    prefix = f"real_eval_{token}_{window}"
    initial = st.multiselect("Initially visible recorded sensors", available,
                             default=available[:min(3, len(available))],
                             format_func=sensor_name, key=prefix + "_initial")
    if not initial:
        st.info("Choose at least one initial sensor.")
        return
    held_back = [z for z in available if z not in initial]
    state_key = prefix + "_revealed"
    initial_key = prefix + "_initial_signature"
    signature = tuple(initial)
    if st.session_state.get(initial_key) != signature:
        st.session_state[initial_key] = signature
        st.session_state[state_key] = []
    revealed = st.session_state.get(state_key, [])
    remaining = [z for z in held_back if z not in revealed]
    if remaining:
        next_sensor = st.selectbox("Next recorded sensor to reveal", remaining,
                                   format_func=sensor_name, key=prefix + "_next")
        if st.button("Reveal additional recorded measurement", type="primary",
                     key=prefix + "_reveal"):
            st.session_state[state_key] = revealed + [next_sensor]
            st.rerun()
    else:
        st.caption("All recorded measurements in this window are visible.")
    if st.button("Reset additional measurements", key=prefix + "_reset",
                 disabled=not revealed):
        st.session_state[state_key] = []
        st.rerun()
    before = replay_predictions(artifacts, masked_readings(record, initial))
    after_values = masked_readings(record, initial + revealed)
    after = replay_predictions(artifacts, after_values)
    sensor_table = pd.DataFrame({
        "Sensor": [sensor_name(z) for z in ZONES],
        "Recorded signal (normalized)": [after_values[z] for z in ZONES],
        "Status": ["Initial" if z in initial else "Revealed" if z in revealed else
                   "Withheld" if z in available else "Not recorded" for z in ZONES],
    })
    st.dataframe(sensor_table, hide_index=True, use_container_width=True)
    measured = sensor_table.dropna(subset=["Recorded signal (normalized)"])
    fig = go.Figure(go.Bar(x=measured["Sensor"], y=measured["Recorded signal (normalized)"],
                           marker_color=["#65E6BA" if s == "Revealed" else "#40DCD0"
                                         for s in measured["Status"]]))
    fig.update_layout(title="Visible recorded sensor signals", yaxis_range=[0, 1],
                      yaxis_title="Normalized signal (not raw methane concentration)", height=330)
    st.plotly_chart(fig, use_container_width=True, key="real_eval_signals")
    reveal_truth = st.checkbox("Reveal recorded source proxy", key=prefix + "_truth")
    truth = record["true_source_node"] if reveal_truth else None
    if reveal_truth:
        st.success(f"Recorded source proxy: {sensor_name(truth)}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Initial predictions**")
        st.dataframe(_prediction_table(before, truth), hide_index=True, use_container_width=True)
    with right:
        st.markdown("**Predictions after additional readings**")
        st.dataframe(_prediction_table(after, truth), hide_index=True, use_container_width=True)
    st.caption("Top probabilities are uncalibrated. Additional recorded readings may improve "
               "or worsen a prediction. This is retrospective replay, not live sensing.")


def _show_research(frame, cache_args, token):
    train, validation, test = real_partitions(frame)
    st.caption("Independent releases, not individual windows, define evaluation groups. "
               "The original four model results remain unchanged.")
    cv_key = "real_eval_cv_" + token
    tune_key = "real_eval_tune_" + token
    if st.button("Run training-only grouped cross-validation", key="real_eval_run_cv",
                 disabled=st.session_state.get(cv_key, False)):
        st.session_state[cv_key] = True
    if st.session_state.get(cv_key):
        try:
            folds = _cv(*cache_args)
            summary = folds.groupby("model")["accuracy"].agg(["mean", "std"]).reset_index()
            summary["model"] = summary["model"].map(model_name)
            for col in ("mean", "std"):
                summary[col] = summary[col].map(_percent)
            st.dataframe(summary.rename(columns={"model": "Model", "mean": "Mean release accuracy",
                                                 "std": "Across-release standard deviation"}),
                         hide_index=True, use_container_width=True)
            if folds["unseen_classes"].ne("None").any():
                st.warning("Some training folds hold out the only release for a source class. "
                           "That class cannot be predicted by that fold's supervised models.")
            with st.expander("Per-release cross-validation results"):
                show = folds.copy()
                show["model"] = show["model"].map(model_name)
                show["accuracy"] = show["accuracy"].map(_percent)
                st.dataframe(show, hide_index=True, use_container_width=True)
        except ValueError as exc:
            st.error(str(exc))
            st.session_state[cv_key] = False
    st.markdown("**Optional hyperparameter experiment**")
    st.caption("A fixed small grid tunes robust Logistic Regression and Random Forest "
               "using mean validation-release accuracy. Models fit only training releases. "
               "The selected configuration is then evaluated on the existing test partition. "
               "Do not iteratively select configurations using the test scores.")
    if st.button("Tune on validation and evaluate frozen selections", key="real_eval_run_tune",
                 disabled=validation.empty or st.session_state.get(tune_key, False)):
        st.session_state[tune_key] = True
    if st.session_state.get(tune_key):
        try:
            trials, selected = _tune(*cache_args)
            for table in (trials, selected):
                table["model"] = table["model"].map(model_name)
                for col in table.columns:
                    if col.endswith("accuracy"):
                        table[col] = table[col].map(_percent)
            st.markdown("**Validation-selected configurations (separate from baseline models)**")
            st.dataframe(selected, hide_index=True, use_container_width=True)
            with st.expander("All candidate validation scores"):
                st.dataframe(trials, hide_index=True, use_container_width=True)
            st.caption("Because the field pilot is small and the held-out partition has already "
                       "been examined, this is exploratory, not independent confirmatory validation.")
        except ValueError as exc:
            st.error(str(exc))
            st.session_state[tune_key] = False


def render_real_evaluation(root):
    st.subheader("Real-World Evaluation — METEC field pilot")
    st.write("Explore recorded environmental measurements without changing the synthetic "
             "APS demonstration or its selected dataset.")
    st.warning("Methane is a surrogate source-localization task, not pathogen detection. "
               "Labels represent nearest-sensor source proxies, not exact leak coordinates.")
    paths = sorted((Path(root) / "Data" / "External").glob("*_real_aps.csv"))
    if not paths:
        st.info("No bundled real-world CSV is available.")
        return
    path = st.selectbox("Real-world dataset", paths, format_func=dataset_display_name,
                        key="real_eval_dataset")
    stat = path.stat()
    cache_args = (str(path), stat.st_size, stat.st_mtime_ns)
    token = f"{path.name}_{stat.st_size}_{stat.st_mtime_ns}"
    ready_key = "real_eval_ready"
    ready = st.session_state.get(ready_key) == token
    clicked = st.button("Train and Evaluate Models", type="primary", disabled=ready,
                        key="real_eval_prepare")
    if clicked:
        st.session_state[ready_key] = token
        ready = True
    if not ready:
        st.info("Prepare the selected real dataset to view diagnostics, replay and research experiments.")
        return
    try:
        started = time.monotonic()
        frame, artifacts, fitted_at = _prepare(*cache_args)
        st.success("Models trained and evaluated." if clicked and fitted_at >= started
                   else "Models ready — cached training results reused.")
        train, validation, test = real_partitions(frame)
        cols = st.columns(3)
        for col, title, part in zip(cols, ("Training", "Validation", "Held-out testing"),
                                    (train, validation, test)):
            col.metric(title, f"{len(part)} windows", f"{part['group_id'].nunique()} releases",
                       delta_color="off")
        diagnostics_tab, replay_tab, research_tab = st.tabs(
            ["Prediction Diagnostics", "Recorded Sensor Replay", "Validation & Tuning"])
        with diagnostics_tab:
            _show_diagnostics(frame, artifacts)
        with replay_tab:
            _show_replay(frame, artifacts, token)
        with research_tab:
            _show_research(frame, cache_args, token)
    except (ValueError, FileNotFoundError) as exc:
        st.error(f"Real-world evaluation unavailable: {exc}")
        st.session_state.pop(ready_key, None)
