"""Catalog and validate APS eight-zone supervised training datasets.

User-supplied CSV files are kept in memory for this Streamlit session. The
current simulator expects sixteen reading/missingness features and a held-out
train/test split. Metadata and true labels never become prediction features.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd


ZONES = tuple(f"zone_{i}" for i in range(1, 9))
FEATURE_COLUMNS = tuple(
    field for zone in ZONES
    for field in (f"{zone}_reading", f"{zone}_missing")
)
REQUIRED_COLUMNS = set(FEATURE_COLUMNS) | {"run_id", "split", "true_source_node"}
VALID_SPLITS = {"train", "validation", "test"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

# Human-readable labels change the presentation only; paths remain unmodified.
DATASET_LABELS = {
    "outbreak_dataset_20261101_230700_744788.csv": "APS Synthetic Benchmark (10K)",
    "outbreak_dataset_20261031_141822_467711.csv": "Legacy Sensor Set A",
    "outbreak_dataset_20261031_173409_899304.csv": "Legacy Sensor Set B",
    "metec_2022_methane_real_aps.csv": "METEC Real Methane — Pilot",
}


def dataset_display_name(dataset_path: str | Path) -> str:
    """Show concise names while retaining unambiguous original CSV paths."""
    filename = Path(dataset_path).name
    return DATASET_LABELS.get(filename, filename)




def bundled_dataset_paths(root: Path) -> list[Path]:
    """Find the versioned CSVs shipped with APS without modifying the files."""
    paths = []
    for relative in ("Team/Justin/Data", "Justin/Data"):
        paths.extend((root / relative).glob("outbreak_dataset_*.csv"))
    paths.extend((root / "Data" / "External").glob("*_real_aps.csv"))
    return sorted(paths, key=lambda path: path.name, reverse=True)


def read_dataset(
    dataset_path: str | Path | None = None,
    *,
    dataset_bytes: bytes | None = None,
) -> pd.DataFrame:
    """Read either a checked-in CSV or a session-only uploaded CSV."""
    if dataset_bytes is not None:
        if dataset_path is not None:
            raise ValueError("Select a repository CSV or an uploaded CSV, not both")
        if not dataset_bytes or len(dataset_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError("Uploaded CSV must be between 1 byte and 20 MiB")
        return pd.read_csv(BytesIO(dataset_bytes))
    if dataset_path is None:
        raise ValueError("A dataset path or uploaded CSV is required")
    return pd.read_csv(dataset_path)


def validate_dataset_frame(frame: pd.DataFrame) -> None:
    """Reject incompatible CSVs or invalid training/test partitions early."""
    absent = REQUIRED_COLUMNS - set(frame.columns)
    if absent:
        raise ValueError("Dataset missing columns: " + ", ".join(sorted(absent)))
    if frame.empty:
        raise ValueError("Dataset contains no records")
    if "data_domain" in frame:
        domains = set(frame["data_domain"].dropna().astype(str))
        if len(domains) > 1 or (frame["data_domain"].isna().any()):
            raise ValueError("A dataset must describe a single measurement domain")
        if domains - {"synthetic_aps", "metec_real"}:
            raise ValueError("Unrecognized dataset measurement domain")
    if frame["run_id"].isna().any() or frame["run_id"].duplicated().any():
        raise ValueError("Each run_id must identify a unique simulated scenario")

    bad_splits = set(frame["split"].dropna()) - VALID_SPLITS
    if bad_splits or frame["split"].isna().any():
        raise ValueError("Dataset split must be train, validation, or test")
    if not {"train", "test"}.issubset(set(frame["split"])):
        raise ValueError("Dataset must have nonempty train and test partitions")

    bad_sources = set(frame["true_source_node"].dropna()) - set(ZONES)
    if bad_sources or frame["true_source_node"].isna().any():
        raise ValueError("Dataset has missing or invalid source labels")
    if frame.loc[frame["split"] == "train", "true_source_node"].nunique() < 2:
        raise ValueError("Training split must include at least two source zones")

    if "group_id" in frame:
        if frame["group_id"].isna().any():
            raise ValueError("Dataset group_id values may not be blank")
        groups = {
            split: set(frame.loc[frame["split"] == split, "group_id"])
            for split in VALID_SPLITS
        }
        if (groups["train"] & groups["test"]
            or groups["train"] & groups["validation"]
            or groups["validation"] & groups["test"]):
            raise ValueError("Group leakage between dataset partitions")

    for zone in ZONES:
        reading_col, missing_col = f"{zone}_reading", f"{zone}_missing"
        readings = pd.to_numeric(frame[reading_col], errors="coerce")
        flags = pd.to_numeric(frame[missing_col], errors="coerce")
        if (frame[reading_col].notna() & readings.isna()).any():
            raise ValueError(f"{reading_col} has nonnumeric values")
        if not (flags.isin((0, 1))).all():
            raise ValueError(f"{missing_col} must contain only 0 or 1")
        if not (readings.dropna().between(0, 1)).all():
            raise ValueError(f"{reading_col} values must be between 0 and 1")
        if not readings.isna().eq(flags.eq(1)).all():
            raise ValueError(f"{zone} readings and missingness indicators disagree")


def dataset_profile(frame: pd.DataFrame) -> dict:
    """Audience-facing factual summary of one compatible dataset."""
    validate_dataset_frame(frame)
    counts = frame["split"].value_counts()
    return {
        "rows": len(frame),
        "train": int(counts.get("train", 0)),
        "validation": int(counts.get("validation", 0)),
        "test": int(counts.get("test", 0)),
        "source_zones": int(frame["true_source_node"].nunique()),
        "measurement_domain": (
            frame["data_domain"].iloc[0]
            if "data_domain" in frame else "synthetic_aps"
        ),
        "independent_events": (
            int(frame["group_id"].nunique())
            if "group_id" in frame else len(frame)
        ),
        "scenario_types": sorted(frame["scenario_type"].dropna().astype(str).unique())
            if "scenario_type" in frame else [],
    }
