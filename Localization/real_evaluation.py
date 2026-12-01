"""Independent real-data diagnostics, historical replay and validation-only tuning.

Never import the synthetic facility or mutate shared dashboard state here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

from Localization.dataset_catalog import FEATURE_COLUMNS, ZONES, validate_dataset_frame
from Localization.ml_pipeline import _new_classifiers, reading_features
from Localization.robust_training import augment_sparse_training
from Localization.baselines import strongest_sensor


def real_partitions(frame):
    validate_dataset_frame(frame)
    if "data_domain" not in frame or set(frame["data_domain"]) != {"metec_real"}:
        raise ValueError("Real-data evaluation requires METEC-domain data.")
    if "group_id" not in frame:
        raise ValueError("Real-data evaluation requires independent release group IDs.")
    return tuple(frame.loc[frame["split"].eq(s)].copy()
                 for s in ("train", "validation", "test"))


def release_accuracy(truth, prediction, groups):
    records = pd.DataFrame({"correct": np.asarray(truth) == np.asarray(prediction),
                            "group": np.asarray(groups)})
    return float(records.groupby("group")["correct"].mean().mean())


def diagnostics(frame, artifacts):
    train, _, test = real_partitions(frame)
    metadata = test[["run_id", "group_id"]].copy()
    metadata["run_id"] = metadata["run_id"].astype(str)
    records = artifacts.test_predictions.merge(metadata, on="run_id", validate="many_to_one")
    majority = train["true_source_node"].value_counts().idxmax()
    truth = test["true_source_node"].to_numpy()
    majority_rows = pd.DataFrame({
        "run_id": test["run_id"].astype(str).to_numpy(),
        "group_id": test["group_id"].to_numpy(),
        "model": "Training-majority baseline",
        "true_source": truth,
        "predicted_source": majority,
        "correct": (truth == majority).astype(int),
    })
    records = pd.concat([records, majority_rows], ignore_index=True)
    summary = records.groupby("model", sort=False)["correct"].agg(["mean", "size"])
    summary.columns = ["Window accuracy", "Windows"]
    summary["Mean release accuracy"] = records.groupby(
        ["model", "group_id"])["correct"].mean().groupby("model").mean()
    classes = set(train["true_source_node"])
    random_expected = float(test["true_source_node"].isin(classes).mean() / len(classes))
    return records, summary.reset_index(), random_expected, majority


def recorded_readings(record):
    return {z: None if pd.isna(record[f"{z}_reading"]) else float(record[f"{z}_reading"])
            for z in ZONES}


def masked_readings(record, visible):
    original = recorded_readings(record)
    return {z: value if z in visible else None for z, value in original.items()}


def replay_predictions(artifacts, readings):
    observed = {z: v for z, v in readings.items() if v is not None}
    if not observed:
        raise ValueError("Reveal at least one recorded measurement.")
    features = reading_features(readings)
    output = [{"model": "Strongest sensor", "predicted_source": strongest_sensor(observed),
               "probability": np.nan}]
    estimators = [(f"{name} (Original)", est)
                  for name, est in (artifacts.reference_models or {}).items()]
    estimators += list(artifacts.models.items())
    for name, est in estimators:
        probs = est.predict_proba(features)[0]
        i = int(np.argmax(probs))
        output.append({"model": name, "predicted_source": str(est.classes_[i]),
                       "probability": float(probs[i])})
    return pd.DataFrame(output)


def _fit_pair(train):
    x = train.loc[:, FEATURE_COLUMNS]
    y = train["true_source_node"].astype(str)
    ax, ay = augment_sparse_training(x, y, seed=4240)
    models = {}
    for name, model in _new_classifiers().items():
        models[f"{name} (Original)"] = model.fit(x, y)
    for name, model in _new_classifiers().items():
        models[name] = model.fit(ax, ay)
    return models


def grouped_cv(frame):
    """Training-only leave-one-release-out; augmentation follows each fold split."""
    train, _, _ = real_partitions(frame)
    if train["group_id"].nunique() < 2:
        raise ValueError("Grouped CV requires at least two training releases.")
    rows = []
    for fit_idx, eval_idx in LeaveOneGroupOut().split(train, groups=train["group_id"]):
        fit, evaluate = train.iloc[fit_idx], train.iloc[eval_idx]
        if fit["true_source_node"].nunique() < 2:
            raise ValueError("A training fold has fewer than two source classes.")
        truth = evaluate["true_source_node"]
        unseen = sorted(set(truth) - set(fit["true_source_node"]))
        models = _fit_pair(fit)
        for name, model in models.items():
            pred = model.predict(evaluate.loc[:, FEATURE_COLUMNS])
            rows.append({"model": name, "release": str(evaluate["group_id"].iloc[0]),
                         "windows": len(evaluate), "accuracy": float(np.mean(pred == truth)),
                         "unseen_classes": ", ".join(unseen) or "None"})
    return pd.DataFrame(rows)


def tune_on_validation(frame):
    """Small prespecified robust-model grid; select on validation, not test.

    The chosen estimators stay trained on the original training partition, so
    the validation set is not silently added to the fit.
    """
    train, validation, test = real_partitions(frame)
    if validation.empty:
        raise ValueError("Tuning requires a separate validation partition.")
    x, y = augment_sparse_training(train.loc[:, FEATURE_COLUMNS],
                                   train["true_source_node"].astype(str), seed=4240)
    grids = {
        "Logistic Regression": [{"model__C": c} for c in (0.1, 1.0, 10.0)],
        "Random Forest": [{"model__max_depth": d, "model__min_samples_leaf": leaf}
                          for d in (4, 8, None) for leaf in (1, 3)],
    }
    trials, selected = [], []
    winners = {}
    for name, grid in grids.items():
        best_score = -1.0
        for params in grid:
            model = _new_classifiers()[name].set_params(**params).fit(x, y)
            pred = model.predict(validation.loc[:, FEATURE_COLUMNS])
            score = release_accuracy(validation["true_source_node"], pred, validation["group_id"])
            trials.append({"model": name, "parameters": str(params), "validation_release_accuracy": score})
            if score > best_score:
                best_score = score
                winners[name] = (model, params, score)
    # Only now evaluate the frozen validation-selected models on held-out data.
    for name, (model, params, score) in winners.items():
        pred = model.predict(test.loc[:, FEATURE_COLUMNS])
        selected.append({"model": name, "parameters": str(params),
                         "validation_release_accuracy": score,
                         "test_window_accuracy": float(np.mean(pred == test["true_source_node"])),
                         "test_release_accuracy": release_accuracy(
                             test["true_source_node"], pred, test["group_id"])})
    return pd.DataFrame(trials), pd.DataFrame(selected)
