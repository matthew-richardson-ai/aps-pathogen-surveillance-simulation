"""Regression coverage for the independent METEC research workflow."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Localization.dataset_catalog import read_dataset, ZONES
from Localization.ml_pipeline import train_models
from Localization.real_evaluation import (
    diagnostics, grouped_cv, masked_readings, real_partitions,
    recorded_readings, release_accuracy, replay_predictions, tune_on_validation,
)

DATASET = Path(__file__).resolve().parents[1] / "Data/External/metec_2022_methane_real_aps.csv"


@pytest.fixture(scope="module")
def frame():
    return read_dataset(dataset_path=DATASET)


@pytest.fixture(scope="module")
def artifacts():
    return train_models(dataset_path=DATASET)


def test_partitions_are_release_disjoint(frame):
    train, validation, test = real_partitions(frame)
    assert [len(x) for x in (train, validation, test)] == [96, 105, 85]
    assert [x.group_id.nunique() for x in (train, validation, test)] == [7, 5, 5]
    assert not set(train.group_id) & set(validation.group_id)
    assert not set(train.group_id) & set(test.group_id)
    assert not set(validation.group_id) & set(test.group_id)


def test_masked_replay_never_invents_readings_or_uses_source_label(frame, artifacts):
    record = frame.loc[frame.split.eq("test")].iloc[0].copy()
    observed = recorded_readings(record)
    available = [z for z, v in observed.items() if v is not None]
    mask = masked_readings(record, available[:1])
    assert set(mask) == set(ZONES)
    assert sum(v is not None for v in mask.values()) == 1
    assert mask[available[0]] == observed[available[0]]
    pred = replay_predictions(artifacts, mask)
    assert len(pred) == 5
    record["true_source_node"] = "zone_1"
    pd.testing.assert_frame_equal(pred, replay_predictions(artifacts, masked_readings(record, available[:1])))
    with pytest.raises(ValueError):
        replay_predictions(artifacts, masked_readings(record, []))


def test_unchanged_scores_and_extra_baseline(frame, artifacts):
    records, summary, random_expected, majority = diagnostics(frame, artifacts)
    assert len(records) == 6 * 85
    assert random_expected == pytest.approx(0.2)
    assert majority == "zone_2"
    scores = summary.set_index("model")
    for row in artifacts.scores.itertuples():
        assert scores.loc[row.model, "Window accuracy"] == pytest.approx(row.accuracy)
    assert scores.loc["Training-majority baseline", "Window accuracy"] == pytest.approx(11 / 85)


def test_release_accuracy_weights_groups_not_windows():
    assert release_accuracy(["a", "a", "a", "b"], ["a", "a", "a", "a"],
                            ["g1", "g1", "g1", "g2"]) == pytest.approx(0.5)


def test_cv_uses_training_releases_only(frame):
    train, _, _ = real_partitions(frame)
    folds = grouped_cv(frame)
    assert len(folds) == 4 * 7
    assert set(folds.release) == set(train.group_id)
    assert folds.accuracy.between(0, 1).all()
    assert folds.unseen_classes.ne("None").any()


def test_tuning_selects_by_validation_not_test(frame):
    trials, selected = tune_on_validation(frame)
    assert len(trials) == 9
    assert len(selected) == 2
    for row in selected.itertuples():
        choices = trials.loc[trials.model.eq(row.model)]
        assert row.validation_release_accuracy == pytest.approx(choices.validation_release_accuracy.max())
    assert selected.test_window_accuracy.between(0, 1).all()
    assert selected.test_release_accuracy.between(0, 1).all()
