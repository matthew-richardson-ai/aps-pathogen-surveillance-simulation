"""Offline checks of committed real METEC methane measurements and model safety."""
from pathlib import Path

import pandas as pd

from Localization.dataset_catalog import bundled_dataset_paths, dataset_profile, read_dataset
from Localization.ml_pipeline import train_models
from Localization.graph_likelihood import GRAPH_MODEL_NAME


ROOT = Path(__file__).resolve().parents[1]
REAL_CSV = ROOT / "Data" / "External" / "metec_2022_methane_real_aps.csv"


def test_real_metec_csv_contains_recorded_windows_and_release_split():
    assert REAL_CSV.is_file()
    data = read_dataset(REAL_CSV)
    profile = dataset_profile(data)
    assert len(data) == 286
    assert profile["measurement_domain"] == "metec_real"
    assert profile["independent_events"] == 17
    assert (profile["train"], profile["validation"], profile["test"]) == (96, 105, 85)
    assert profile["source_zones"] == 5
    assert set(data["original_equipment_group"]) == {"4T", "4W", "5W", "4S", "5S"}
    assert set(data["true_source_node"]) == {
        "zone_2", "zone_3", "zone_5", "zone_7", "zone_8",
    }

    # Windows from the same real release cannot leak into another partition.
    split_count_by_release = data.groupby("group_id")["split"].nunique()
    assert split_count_by_release.eq(1).all()
    assert data.groupby("group_id")["original_release_id"].nunique().eq(1).all()
    assert data["run_id"].is_unique


def test_real_metec_is_available_as_named_dataset():
    assert REAL_CSV in bundled_dataset_paths(ROOT)


def test_real_data_training_uses_original_ml_models_but_not_wrong_graph():
    artifacts = train_models(REAL_CSV, augmentation_copies=0)
    assert artifacts.data_domain == "metec_real"
    assert artifacts.independent_event_count == 17
    assert artifacts.train_count == 96
    assert artifacts.test_count == 85
    assert GRAPH_MODEL_NAME not in artifacts.scores["model"].tolist()
    assert pd.isna(artifacts.test_predictions["graph_distance"]).all()
    assert {"Logistic Regression", "Random Forest"}.issubset(artifacts.models)
    assert {"Logistic Regression", "Random Forest"}.issubset(
        artifacts.reference_models
    )
