"""Rebuild the APS-ready pilot CSV from real METEC methane measurements.

Source: Daniels, Jia & Hammerling (2024), METEC ADED controlled releases.
Original files: https://github.com/wsdaniels/DLQ (MIT license).
This script downloads only the public source CSVs and writes a derived,
release-grouped APS input. It does not generate artificial sensor values.

Usage from APS root:
    python Scripts/import_metec_real_data.py
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
import math
import statistics
from urllib.request import urlopen

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "Data" / "External" / "metec_2022_methane_real_aps.csv"
UPSTREAM_COMMIT = "d289f32264d2d32045a1d486670af9a6dd136c80"
UPSTREAM = "https://raw.githubusercontent.com/wsdaniels/DLQ/" + UPSTREAM_COMMIT
OBSERVATIONS = UPSTREAM + "/input_data/ADED_data_clean_SAMPLE.csv"
RELEASES = UPSTREAM + "/input_data/leak_data.csv"

SENSORS = ("S", "NW", "SE", "E", "N", "W", "SW", "NE")
SOURCE_PROXY = {
    "4T": ("zone_5", "Tank"),
    "5W": ("zone_3", "Wellhead.East"),
    "4S": ("zone_7", "Separator.West"),
    "4W": ("zone_2", "Wellhead.West"),
    "5S": ("zone_8", "Separator.East"),
}
DATA_START = pd.Timestamp("2022-05-09", tz="UTC")
DATA_END = pd.Timestamp("2022-05-16", tz="UTC")
BACKGROUND_END = pd.Timestamp("2022-05-09 02:00", tz="UTC")
WINDOW_MINUTES = 15
WARMUP_MINUTES = 30
CONCENTRATION_SCALE_PPM = 10.0


def download_csv(url: str) -> pd.DataFrame:
    with urlopen(url, timeout=60) as response:
        data = response.read()
    return pd.read_csv(StringIO(data.decode("utf-8-sig")))


def create_training_csv(observations: pd.DataFrame, releases: pd.DataFrame) -> pd.DataFrame:
    """Each source-labeled window uses actual observed ppm, never simulated ppm."""
    required_obs = {"time", "name", "methane"}
    required_events = {
        "tc_EquipmentGroupID", "tc_ExperimentID",
        "tc_ExpStartDatetime", "tc_ExpEndDatetime",
    }
    if not required_obs.issubset(observations):
        raise ValueError("Observation CSV is missing sensor columns")
    if not required_events.issubset(releases):
        raise ValueError("Release CSV is missing ground-truth columns")

    observations = observations.copy()
    observations["time"] = pd.to_datetime(observations["time"], utc=True)
    observations["methane"] = pd.to_numeric(observations["methane"], errors="coerce")
    observations = observations[observations["name"].isin(SENSORS)]
    if observations.empty:
        raise ValueError("No recognized METEC sensor records")
    wide = observations.pivot_table(
        index="time", columns="name", values="methane",
        aggfunc="mean", dropna=False,
    ).sort_index()

    baseline = wide.loc[wide.index < BACKGROUND_END].median()
    if baseline.reindex(SENSORS).isna().any():
        raise ValueError("Missing clean pre-release sensor baseline")

    releases = releases.copy()
    releases["start"] = pd.to_datetime(releases["tc_ExpStartDatetime"], utc=True)
    releases["end"] = pd.to_datetime(releases["tc_ExpEndDatetime"], utc=True)
    selected = releases[
        (releases["end"] >= DATA_START)
        & (releases["start"] < DATA_END)
        & releases["tc_EquipmentGroupID"].isin(SOURCE_PROXY)
    ].copy()
    selected.sort_values("start", inplace=True)
    per_group = {
        group: group_events.sort_values("start")
        for group, group_events in selected.groupby("tc_EquipmentGroupID")
    }
    splits: dict[str, str] = {}
    for events in per_group.values():
        if len(events) < 3:
            raise ValueError("Insufficient independent release events for grouped evaluation")
        ids = events["tc_ExperimentID"].astype(str).tolist()
        for i, identifier in enumerate(ids):
            splits[identifier] = (
                "test" if i == len(ids) - 1
                else "validation" if i == len(ids) - 2
                else "train"
            )

    rows: list[dict] = []
    for _, event in selected.iterrows():
        event_id = str(event["tc_ExperimentID"])
        group = str(event["tc_EquipmentGroupID"])
        label, source_name = SOURCE_PROXY[group]
        start = (event["start"] + pd.Timedelta(minutes=WARMUP_MINUTES)).ceil("min")
        end = event["end"]
        window_number = 0
        while start + pd.Timedelta(minutes=WINDOW_MINUTES) <= end:
            frame = wide.loc[
                (wide.index >= start)
                & (wide.index < start + pd.Timedelta(minutes=WINDOW_MINUTES))
            ]
            readings = {}
            for sensor in SENSORS:
                points = frame[sensor].dropna() if sensor in frame else pd.Series(dtype=float)
                readings[sensor] = float(points.median()) if len(points) >= 8 else None
            if sum(value is not None for value in readings.values()) >= 4:
                window_number += 1
                row = {
                    "run_id": f"metec_{event_id}_{window_number:03d}",
                    "group_id": f"metec_release_{event_id}",
                    "split": splits[event_id],
                    "scenario_type": "controlled_methane",
                    "data_domain": "metec_real",
                    "true_source_node": label,
                }
                for i, sensor in enumerate(SENSORS, 1):
                    measured = readings[sensor]
                    if measured is None:
                        row[f"zone_{i}_reading"] = ""
                        row[f"zone_{i}_missing"] = 1
                    else:
                        enhancement = max(0.0, measured - float(baseline[sensor]))
                        normalized = min(
                            1.0,
                            math.log1p(enhancement) / math.log1p(CONCENTRATION_SCALE_PPM),
                        )
                        row[f"zone_{i}_reading"] = f"{normalized:.6f}"
                        row[f"zone_{i}_missing"] = 0
                row.update({
                    "original_release_id": event_id,
                    "original_equipment_group": group,
                    "original_source_name": source_name,
                    "window_start_utc": start.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                    "window_end_utc": (
                        start + pd.Timedelta(minutes=WINDOW_MINUTES)
                    ).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                    "source_sensor_proxy": label,
                })
                rows.append(row)
            start += pd.Timedelta(minutes=WINDOW_MINUTES)

    if not rows:
        raise ValueError("No matching sensor windows")
    frame = pd.DataFrame(rows)
    counts = frame["split"].value_counts().to_dict()
    if not {"train", "test", "validation"}.issubset(counts):
        raise ValueError("Missing one or more evaluation splits")
    return frame


def main() -> None:
    original = download_csv(OBSERVATIONS)
    releases = download_csv(RELEASES)
    result = create_training_csv(original, releases)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(result)} real measurement windows to {OUTPUT}")
    print(result["split"].value_counts().to_dict())
    print(f"Independent controlled releases: {result['group_id'].nunique()}")


if __name__ == "__main__":
    main()
