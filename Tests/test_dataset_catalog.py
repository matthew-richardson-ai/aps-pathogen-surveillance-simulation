"""Dataset catalog, CSV compatibility, and session-only training checks."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Localization.dataset_catalog import (
    ZONES, bundled_dataset_paths, dataset_display_name, dataset_profile,
    read_dataset, validate_dataset_frame,
)
from Localization.ml_pipeline import default_dataset_path, train_models
from Simulation.facility import build_facility
from Simulation.outbreak import expected_signals
from Simulation.sensors import observe_signals


def sample_frame(rows=80):
    graph = build_facility()
    records = []
    for index in range(rows):
        truth = ZONES[index % len(ZONES)]
        readings = observe_signals(
            expected_signals(graph, truth),
            np.random.default_rng(1000 + index),
            noise_std=0.08,
            missing_rate=0.10,
        )
        record = {
            "run_id": f"unique_{index}",
            "group_id": f"group_{index}",
            "split": "train" if index < rows - 16 else "test",
            "true_source_node": truth,
            "scenario_type": "normal",
        }
        for zone in ZONES:
            record[f"{zone}_reading"] = readings[zone]
            record[f"{zone}_missing"] = int(readings[zone] is None)
        records.append(record)
    return pd.DataFrame(records)


def test_bundled_csv_catalog_orders_by_name(tmp_path):
    folder = tmp_path / "Justin" / "Data"
    folder.mkdir(parents=True)
    older = folder / "outbreak_dataset_20261031_001.csv"
    newer = folder / "outbreak_dataset_20261101_001.csv"
    older.write_text("run_id\n", encoding="utf-8")
    newer.write_text("run_id\n", encoding="utf-8")
    assert bundled_dataset_paths(tmp_path) == [newer, older]


def test_dataset_profile_counts_independent_splits():
    report = dataset_profile(sample_frame())
    assert report["rows"] == 80
    assert report["train"] == 64
    assert report["test"] == 16
    assert report["validation"] == 0
    assert report["source_zones"] == 8
    assert report["scenario_types"] == ["normal"]


def test_legacy_csv_without_train_test_split_is_rejected():
    frame = sample_frame().drop(columns=["split", "group_id"])
    with pytest.raises(ValueError, match="split"):
        validate_dataset_frame(frame)


def test_duplicate_events_and_cross_split_groups_are_rejected():
    frame = sample_frame()
    frame.loc[3, "run_id"] = frame.loc[0, "run_id"]
    with pytest.raises(ValueError, match="unique"):
        validate_dataset_frame(frame)
    frame = sample_frame()
    frame.loc[64, "group_id"] = frame.loc[0, "group_id"]
    with pytest.raises(ValueError, match="Group leakage"):
        validate_dataset_frame(frame)


def test_inconsistent_sensor_missing_flag_is_rejected():
    frame = sample_frame()
    frame.loc[0, "zone_1_reading"] = None
    frame.loc[0, "zone_1_missing"] = 0
    with pytest.raises(ValueError, match="disagree"):
        validate_dataset_frame(frame)


def test_upload_uses_same_split_validation_and_reports_name():
    csv_bytes = sample_frame().to_csv(index=False).encode("utf-8")
    parsed = read_dataset(dataset_bytes=csv_bytes)
    assert dataset_profile(parsed)["train"] == 64
    model = train_models(
        dataset_bytes=csv_bytes,
        dataset_name="Extra Noise Dataset",
        augmentation_copies=0,
    )
    assert model.source_path == "Extra Noise Dataset"
    assert model.train_count == 64
    assert model.test_count == 16
    assert model.augmented_train_count == 64


def test_upload_does_not_allow_arbitrary_or_empty_data(tmp_path):
    with pytest.raises(ValueError, match="between 1 byte"):
        read_dataset(dataset_bytes=b"")
    with pytest.raises(ValueError, match="not both"):
        read_dataset(dataset_path=tmp_path / "unused.csv", dataset_bytes=b"x")


def test_default_committed_dataset_has_compatible_schema_and_splits():
    """The dashboard default should be usable without uploading anything."""
    source = default_dataset_path()
    assert source.name == "outbreak_dataset_20261101_230700_744788.csv"
    details = dataset_profile(read_dataset(dataset_path=source))
    assert details["rows"] == 10_000
    assert 0 < details["train"] < details["rows"]
    assert 0 < details["test"] < details["rows"]
    assert details["source_zones"] == 8



def test_concise_dataset_display_names_preserve_underlying_csv_identity():
    """Display aliases must not change the file used by the training pipeline."""
    assert dataset_display_name(
        "Justin/Data/outbreak_dataset_20261101_230700_744788.csv"
    ) == "APS Synthetic Benchmark (10K)"
    assert dataset_display_name(
        "Justin/Data/outbreak_dataset_20261031_141822_467711.csv"
    ) == "Legacy Sensor Set A"
    assert dataset_display_name(
        "Justin/Data/outbreak_dataset_20261031_173409_899304.csv"
    ) == "Legacy Sensor Set B"
    assert dataset_display_name("Extra Noise Dataset") == "Extra Noise Dataset"
    assert default_dataset_path().name == "outbreak_dataset_20261101_230700_744788.csv"
