# METEC Real Methane Pilot: APS-compatible measurements

## Purpose and status

This is an exploratory **real-sensor source-location classification** experiment.
It is **not** a new synthetic dataset, not a pathogen-detection validation, and not
an eight-room APS building deployment.

The CSV `Data/External/metec_2022_methane_real_aps.csv` was derived directly
from **recorded methane concentrations** at eight spatially distributed
continuous-monitoring sensors at the Methane Emissions Technology Evaluation
Center (METEC), Fort Collins, Colorado. It uses controlled-release start/end
times and equipment IDs from independently recorded ground truth.

Source and credit: Daniels, W. S., Jia, M., and Hammerling, D. M. (2024),
"Detection, localization, and quantification of single-source methane emissions
on oil and gas production sites using point-in-space continuous monitoring
systems," *Elementa*, 12(1), 00110.
DOI: https://doi.org/10.1525/elementa.2023.00110

Upstream repository: https://github.com/wsdaniels/DLQ
Upstream commit: `d289f32264d2d32045a1d486670af9a6dd136c80`
Upstream files:
- `input_data/ADED_data_clean_SAMPLE.csv` (recorded sensor observations, 9–15 May 2022)
- `input_data/leak_data.csv` (controlled release event times and source groups)
- `input_data/sensor_locations.csv` and `input_data/source_locations.csv` (geometry)

Upstream publishes under the **MIT license**; attribution and license information
are at https://github.com/wsdaniels/DLQ/blob/main/LICENSE. This derived CSV
preserves the upstream sensor measurements through explicitly described
normalization and aggregation.

## How the CSV was prepared

The original observations are minute-level methane concentrations in ppm.
This project selects the **17 independently controlled, single-source release
events** overlapping the one-week sample. It deliberately does **not** label
background/no-release readings as a source event.

For every release:
1. Skip the first 30 minutes after release start to reduce initial plume
   transition effects.
2. Aggregate observations into non-overlapping 15-minute windows; require at
   least eight valid minute readings for an individual sensor to count as
   observed; retain windows with four or more observed sensors.
3. Compute each sensor's baseline from the median readings before the first
   controlled release (9 May 2022, before 02:00 UTC).
4. Convert median methane above baseline into a fixed 0-to-1 range:
   `min(1, log1p(max(0, measured_ppm - baseline_ppm)) / log1p(10))`.
   Values are capped at a 10-ppm enhancement. Missing readings stay missing.
5. Preserve the original `tc_ExperimentID` as `group_id`, so **every window
   from one physical release stays in one data partition**. Within each
   equipment group, chronologically assign the newest event to **test**,
   the second-newest to **validation**, and remaining events to **train**.

| Split | Controlled releases | Measurement windows |
|---|---:|---:|
| Train | 7 | 96 |
| Validation | 5 | 105 |
| Held-out test | 5 | 85 |
| **Total** | **17** | **286** |

**These are 286 correlated time windows, not 286 independent releases.**
Performance should be interpreted at the release-group level as well as the
row level. Five held-out releases make this a small pilot, not a reliable
estimate of deployed-system performance.

## Sensor and source proxy mapping

The eight measured sensor locations become the sixteen APS feature columns.
The first reading and missingness pair corresponds to the first named
real-world sensor, and so on:

| APS feature zone | Actual sensor identifier |
|---|---|
| `zone_1` | S |
| `zone_2` | NW |
| `zone_3` | SE |
| `zone_4` | E |
| `zone_5` | N |
| `zone_6` | W |
| `zone_7` | SW |
| `zone_8` | NE |

The original five equipment source groups are **not** APS's original
eight-zone building labels. For supervised training, each known release
group is mapped to the nearest of these eight sensor locations using
the **upstream canonical source-location coordinates**, not the emitted
methane readings:

| Original controlled source | METEC code | APS-compatible proxy class |
|---|---|---|
| Tanks | 4T | `zone_5` (N) |
| West wellhead | 4W | `zone_2` (NW) |
| East wellhead | 5W | `zone_3` (SE) |
| West separator | 4S | `zone_7` (SW) |
| East separator | 5S | `zone_8` (NE) |

The label means *source-group proxy near that monitoring position*,
**not that the leak actually occurred at the sensor or the APS room**.
The original release ID, equipment group, and source group name remain
in the CSV for auditing. No model receives them as prediction features.

## What is and is not comparable

- The existing **scikit-learn Logistic Regression and Random Forest** training
  pipeline can be fitted to these real measurement windows; original and
  training-augmented versions use exactly the same dataset partitions.
- The Argmax strongest-sensor baseline can be computed, but the closest
  sensor is not necessarily the actual emission origin because of wind,
  plume transport, instrument response, and site geometry.
- **Graph-Aware Bayesian Inference and APS information-gain sampling use an
  unrelated, synthetic eight-room graph**, so they are excluded from this
  real-data held-out score. Graph-distance error is **N/A** for METEC.
- A model trained on METEC sensor positions is **not** directly evaluated
  against APS's synthetic room scenarios. The dashboard guards against
  such cross-domain comparisons.
- The separate **Experiment Lab** still generates synthetic APS Argmax trials;
  it does not replay the METEC field events.

For a classroom demo use **APS Synthetic Benchmark (10K)** as the default.
To explore the pilot, select **METEC Real Methane — Pilot**, click
**Prepare ML Models**, then open **Model Comparison**. Treat results as
illustrative due to only 17 independent controlled releases.

## Regenerate or audit

The committed CSV is usable offline. To regenerate it from the original
public records when internet access is available, run:

```powershell
.\.venv\Scripts\python.exe Scripts\import_metec_real_data.py
```

It writes `Data/External/metec_2022_methane_real_aps.csv`. The upstream
source commit is pinned in the script. Compare the resulting CSV with the
committed copy before replacing it. **Do not change the group-split logic**
or infer true source positions from the sensor concentrations.
