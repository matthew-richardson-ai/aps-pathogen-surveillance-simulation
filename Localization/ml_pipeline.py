"""Train APS source-localization models using split synthetic sensor data.

Only the eight sensor readings and missingness indicators are model inputs.
Source labels, scenario metadata and optional extra samples are excluded.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from Localization.baselines import strongest_sensor
from Localization.dataset_catalog import (
    FEATURE_COLUMNS, ZONES, read_dataset, validate_dataset_frame,
)
from Localization.robust_training import augment_sparse_training
from Localization.graph_likelihood import GRAPH_MODEL_NAME, graph_prediction
from Simulation.facility import build_facility


@dataclass
class ModelArtifacts:
    models: dict[str, Pipeline]
    source_path: str
    train_count: int
    test_count: int
    scores: pd.DataFrame
    test_predictions: pd.DataFrame
    augmented_train_count: int = 0
    reference_models: dict[str, Pipeline] | None = None
    data_domain: str = "synthetic_aps"
    independent_event_count: int = 0


def default_dataset_path() -> Path:
    """Locate the newest bundled synthetic training CSV."""
    root = Path(__file__).resolve().parents[1]
    directories = (
        root / "Team" / "Justin" / "Data",
        root / "Justin" / "Data",
    )
    for directory in directories:
        candidates = sorted(directory.glob("outbreak_dataset_*.csv"))
        if candidates:
            return candidates[-1]
    locations = ", ".join(str(path.relative_to(root)) for path in directories)
    raise FileNotFoundError(
        f"No APS training dataset found. Checked {locations}. "
        "A compatible split synthetic dataset must be available before training."
    )


def reading_features(readings: Mapping[str, float | None]) -> pd.DataFrame:
    if set(readings) != set(ZONES):
        raise ValueError("Readings must contain exactly zone_1 through zone_8")
    row = {}
    for zone in ZONES:
        value = readings[zone]
        absent = value is None or bool(pd.isna(value))
        row[f"{zone}_reading"] = np.nan if absent else float(value)
        row[f"{zone}_missing"] = int(absent)
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")


def _baseline_predict(frame: pd.DataFrame) -> list[str | None]:
    guesses = []
    for _, row in frame.iterrows():
        present = {
            zone: float(row[f"{zone}_reading"])
            for zone in ZONES
            if pd.notna(row[f"{zone}_reading"])
        }
        guesses.append(strongest_sensor(present) if present else None)
    return guesses


def _new_classifiers() -> dict[str, Pipeline]:
    """Independent pipelines; every experiment receives fresh estimators."""
    return {
        "Logistic Regression": Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1200, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("model", RandomForestClassifier(
                n_estimators=120, random_state=42, n_jobs=-1,
            )),
        ]),
    }


def _graph_test_predictions(testing: pd.DataFrame) -> list[str | None]:
    """Score the blind graph estimator using observed held-out readings alone.

    The source labels and scenario metadata are available in the test file
    for evaluation, but they NEVER enter this prediction function.
    """
    predictions = []
    for _, record in testing.iterrows():
        observed = {
            zone: None if pd.isna(record[f"{zone}_reading"])
            else float(record[f"{zone}_reading"])
            for zone in ZONES
        }
        guess, _ = graph_prediction(observed)
        predictions.append(guess)
    return predictions


def train_models(
    dataset_path: str | Path | None = None,
    *,
    augmentation_copies: int = 3,
    dataset_bytes: bytes | None = None,
    dataset_name: str | None = None,
) -> ModelArtifacts:
    """Fit robust ML models using training rows only; preserve a true control.

    The reference classifiers are trained on the untouched training split.
    The robust models receive those rows plus sparse, noise-perturbed *training*
    views. Both are scored on the same unchanged held-out test partition.
    Validation rows, if supplied, never become training examples.

    The UI keeps the recognizable names "Logistic Regression" and
    "Random Forest" for robust models, with "(Original)" references shown
    side by side in held-out evaluation. No model is selected based on test
    performance, and no performance improvement is presumed.
    """
    if dataset_bytes is None:
        path = Path(dataset_path) if dataset_path is not None else default_dataset_path()
        frame = read_dataset(dataset_path=path)
        source_name = str(path)
    else:
        frame = read_dataset(dataset_bytes=dataset_bytes)
        source_name = dataset_name or "Uploaded CSV (session only)"
    validate_dataset_frame(frame)
    data_domain = (
        str(frame["data_domain"].iloc[0])
        if "data_domain" in frame else "synthetic_aps"
    )
    independent_event_count = (
        int(frame["group_id"].nunique())
        if "group_id" in frame else len(frame)
    )
    training = frame[frame["split"] == "train"].copy()
    testing = frame[frame["split"] == "test"].copy()

    X_train, X_test = _features(training), _features(testing)
    y_train = training["true_source_node"].astype(str)

    # Reference controls use exactly the previous dataset representation.
    reference_models = _new_classifiers()
    for estimator in reference_models.values():
        estimator.fit(X_train, y_train)

    augmented_x, augmented_y = augment_sparse_training(
        X_train, y_train, copies=augmentation_copies, seed=4240
    )
    models = _new_classifiers()
    for estimator in models.values():
        estimator.fit(augmented_x, augmented_y)

    graph = build_facility() if data_domain == "synthetic_aps" else None
    original = [(f"{name} (Original)", estimator.predict(X_test).tolist())
                for name, estimator in reference_models.items()]
    robust = [(name, estimator.predict(X_test).tolist())
              for name, estimator in models.items()]
    predictions = [("Strongest sensor", _baseline_predict(testing)), *original, *robust]
    # Blind graph inference is always comparable: no privileged test metadata.
    if data_domain == "synthetic_aps":
        predictions.append((GRAPH_MODEL_NAME, _graph_test_predictions(testing)))
    # The METEC field sensor geometry is not APS's eight-room graph.
    # Never score blind graph inference against physically unrelated locations.

    truths = testing["true_source_node"].astype(str).tolist()
    results = []
    for model_name, guesses in predictions:
        for (_, record), truth, guess in zip(testing.iterrows(), truths, guesses):
            error = (
                np.nan if guess is None or graph is None
                else nx.shortest_path_length(graph, source=truth, target=str(guess))
            )
            results.append({
                "run_id": str(record["run_id"]),
                "scenario_type": str(record.get("scenario_type", "unknown")),
                "observed_sensors": sum(pd.notna(record[f"{z}_reading"]) for z in ZONES),
                "model": model_name,
                "true_source": truth,
                "predicted_source": guess,
                "correct": int(guess == truth),
                "graph_distance": error,
            })

    test_predictions = pd.DataFrame(results)
    scores = test_predictions.groupby("model", sort=False).agg(
        accuracy=("correct", "mean"),
        mean_graph_error=("graph_distance", "mean"),
        trials=("correct", "size"),
    ).reset_index()
    return ModelArtifacts(
        models=models,
        source_path=source_name,
        train_count=len(training),
        test_count=len(testing),
        scores=scores,
        test_predictions=test_predictions,
        augmented_train_count=len(augmented_x),
        reference_models=reference_models,
        data_domain=data_domain,
        independent_event_count=independent_event_count,
    )


def predict_models(
    artifacts: ModelArtifacts, readings: Mapping[str, float | None]
) -> pd.DataFrame:
    features = reading_features(readings)
    if features[[f"{zone}_missing" for zone in ZONES]].to_numpy().all():
        return pd.DataFrame([
            {
                "model": name,
                "predicted_source": None,
                "max_class_probability": np.nan,
            }
            for name in artifacts.models
        ])

    output = []
    for name, estimator in artifacts.models.items():
        probabilities = estimator.predict_proba(features)[0]
        index = int(np.argmax(probabilities))
        output.append({
            "model": name,
            "predicted_source": str(estimator.classes_[index]),
            "max_class_probability": float(probabilities[index]),
        })
    return pd.DataFrame(output)
