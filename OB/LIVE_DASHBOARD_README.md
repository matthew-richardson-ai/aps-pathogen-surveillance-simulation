# APS Dashboard — Classroom Demonstration and Model Comparisons

The dashboard uses the real eight-zone APS NetworkX facility, synthetic source
signals, noise/missingness and one-step sampling engine. **It is an idealized
spatial snapshot, not a live biosensor system, airflow model, or clinical tool.**

## Short presentation route

The dashboard opens with the full name **Adaptive Pathogen Surveillance (APS)**.
The six navigation tabs now place **APS Demonstration** and **Experiment Lab**
first. Start by loading the **Missing Readings** preset, then select
**Prepare ML Models** below the scenario buttons. This fits the original
and robust Logistic Regression and Random Forest models using the committed
training data and caches them. The scenario controls are for testing and do
not change training data. Then show the facility's source predictions. If time permits, select one additional sensor
measurement and reveal the source. Switch to **Experiment Lab**, leave the
trial count at 100, and click **Run Argmax Trials**. The two charts show
predictions versus actual source zones and accuracy by missing-reading count.
The Experiment Lab slider creates 20 to 300 new seeded simulation events
for evaluating Argmax. It does not fit or retrain ML models.

Explanatory notes, previous-scenario comparisons, and saved multi-model
experiments are collapsed to reduce scrolling. The sidebar keeps routine
scenario settings visible and places detailed sensor parameters in the
**Advanced sensor and signal settings** expander.

The demo includes a visible five-step workflow and a concise expandable
**How training and evaluation differ** panel. The model-preparation button
fits both original and robust Logistic Regression / Random Forest classifiers
from the committed training split, then caches the fitted estimators.
Changing the selected simulation scenario does not retrain those models.
Argmax and Graph-Aware Bayesian Inference work without fitted ML models.
The source-reveal button is positioned at the end of the five-step workflow.

The Experiment Lab's 20 to 300 events are new seeded simulation trials, not
training examples. It randomizes the source for each trial, regardless of the
sidebar's fixed-source selection, while retaining the other scenario
parameters. The Run Argmax Trials button evaluates only the training-free
Argmax baseline and shows its accuracy, confusion matrix, graph error and
missingness breakdown. See the saved evaluation for all-model comparisons.

## Optional real field-data pilot

**METEC Real Methane — Pilot** is a bundled APS-formatted CSV derived from
the eight *actual* methane-monitoring sensors and known controlled-release
experiments at the METEC field facility in Colorado. It contains 286
non-overlapping 15-minute measurement windows from 17 independently
controlled releases, grouped to prevent training/test leakage. Five
release groups map to the nearest real sensor position as proxy source labels.

Select the real CSV in the **Choose, inspect, or add a training dataset**
dropdown and prepare the ML models. **Model Comparison** shows the
held-out accuracy of original and robust Logistic Regression and Random
Forest trained on real sensor measurements. APS's synthetic eight-room
graph does **not** represent the METEC site, so no graph likelihood,
graph-distance error or APS adaptive-sampling benchmark is claimed for
the real domain. The live APS Demonstration remains synthetic.

See `Docs/METEC_Real_Data_Pilot.md` for full experimental provenance,
source-zone mapping, release-level splits, limitations and regeneration
procedure. The committed derived CSV works without a network connection.

## Dataset selection and model provenance

The default training CSV is `Justin/Data/outbreak_dataset_20261101_230700_744788.csv`, generated from APS's synthetic eight-zone simulator, not real-world pathogen data. Each independent event contains eight sensor readings, eight missingness flags, a hidden source label and metadata. Related failure groups are kept in one train/validation/test split.

In **APS Demonstration**, open **Choose, inspect, or add a training dataset** to see the named file, event counts, partition sizes, and scenario categories. You can select another bundled CSV or **Upload your own APS CSV** and give it a display name. Uploaded files remain in the running Streamlit session, are never committed, and must be no larger than 20 MiB. They require `run_id`, `split`, `true_source_node`, and 16 zone reading/missing fields. Duplicate IDs, invalid labels, incorrect missing flags, and train/test group overlap are rejected. Historical CSVs without split labels cannot train the current pipeline.

**Prepare ML Models** fits separate original and augmented scikit-learn Logistic Regression and Random Forest estimators using the selected training split and evaluates them on held-out tests. Changing the CSV resets the ready state; changes to the simulated scenario do not retrain. The Experiment Lab's 20 to 300 baseline trials do not use the selected training dataset. Saved `Results/Demo` model/sampling charts belong to the default dataset and are labeled accordingly when a different CSV is selected.

The project uses existing supervised classifier architectures, with project-specific synthetic data generation, robust augmentation, graph-aware Bayesian inference, and active sampling logic.

The full model, sampling, and technical sections are available for questions.

## Start and verify on Windows

From the repository root, with the local virtual environment activated:

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python Scripts/prepare_demo_results.py
python -m streamlit run OB/live_dashboard.py
```

Run the experiment-preparation script after changing models or sampling logic,
**not on every Streamlit startup**. Results are saved under `Results/Demo`.
The dashboard uses these measured results; numbers are not hard-coded.

## Demonstration controls

- **APS Demonstration:** Fixed, repeatable Normal / Missing Readings / Combined
  Stress examples. Combined Stress fixes the source at Zone 6 and seed 81.
- **Generate New Scenario (Random Source):** Advances the seed and randomizes
  the source while retaining the chosen noise, coverage and decay settings.
  A random event can pick the same zone twice by chance.
- **3D Rooms / 2D Network:** Rotatable schematic eight-room view or graph view,
  built from the canonical NetworkX topology. Gray means no reading, not zero.
  Hover for observations, or use **Inspect a Room** to highlight a location.
- **Reveal True Source:** Hidden during inference. Once revealed, both the
  main prediction table and before/after table display **Correct?**, shortest-
  path **Graph Distance (edges)** and **Error Reduction (edges)**. These are
  calculated in a separate presentation-only scoring module, never by any
  predictor or sampling policy.
- **Adaptive Sensor Selection:** Choose a learned classifier or graph likelihood
  as the probability source. The entropy-based selector chooses one currently
  unobserved room. Random and information-gain policies each get one sample.
- **Reveal True Source controls:** The main reveal button is under the final
  step of the APS Demonstration. The facility checkbox is synchronized with
  it; revealing truth changes only scoring and visualization, not inference.
- **Within-event Quick Takeaway:** The adaptive-sampling before/after table
  automatically counts changed predictions; once revealed, it summarizes exact
  matches and graph-distance improvements or regressions.
- **Previous vs. Current Scenario:** Generating a new seed or loading another
  preset automatically preserves the *previous event* in Streamlit session
  state, including any extra sample collected there. A side-by-side table
  compares predictions and observed sensor coverage, with short takeaways.
  After reveal, it also compares exact matches and graph-distance errors for
  each event **against its own source**. This descriptive comparison is not
  evidence that changing the seed or sampling policy caused an improvement.
  Use **Clear Previous Comparison** to discard that saved snapshot; browser
  session restarts also clear it.

## Models and fair comparisons

| Method | Predictive evidence |
|---|---|
| **Argmax Baseline** | Picks the highest available observed sensor value; no fitting |
| **Logistic Regression (Original)** | Selected dataset's original training rows, eight readings + eight missingness flags |
| **Random Forest (Original)** | Selected dataset's original training rows and same 16 features |
| **Logistic Regression** | Original training rows plus three sparse/noisy *training-only* views per row |
| **Random Forest** | Same augmented training views, same 16 inputs |
| **Graph-Aware Bayesian Inference** | Observed readings, known graph topology and a fixed range of plausible (unknown) intensity/decay/noise values |

All source predictors are blind to the source label and actual per-event
signal/noise settings. The graph-aware method assumes the public graph and
exponential signal family and marginalizes over predefined physical parameter
ranges. It uses censored Gaussian likelihood for clipped sensor readings and
the fixed follow-up instrument noise SD 0.04. Missing observations provide no
evidence and all-missing scenarios abstain. The graph model still has stronger
structural assumptions than the data-only supervised classifiers.

Robust training is not guaranteed to help: both the original and augmented
classifiers are evaluated on the same held-out partition and remain visible
to reveal wins **and losses**. Test/validation examples are never augmented or
used to train the classifiers. See `Docs/APS_Robust_Localization_Methods.md`
for assumptions, pseudocode and evaluation constraints.

## Experimental results

- **Model Comparison:** Held-out exact-source accuracy, graph error, and
  condition-specific performance across original/augmented models. The graph
  method also runs on records without simulation-parameter metadata.
- **Adaptive Sampling:** Matched static/no-sample, one-random-sample, and
  one-information-gain-sample runs on identical seeded events. Compare
  exact-source accuracy, graph error, additional sample budget, and results when
  the true source's own initial sensor is missing.
- **Experiment Lab:** Independent Argmax-only repeated trials.
- **Research Method:** Algorithm names, training procedures and interpretation
  caveats, suitable for a student audience rather than a presenter checklist.

Saved final evaluation covers 100 independent events per condition: Normal,
High Noise, Missing Readings and Combined Stress. Check actual computed
metrics before describing gains. A single successful seed is not evidence of
aggregate superiority. Probability scores assume a model and are not universal
confidence guarantees. **Any Results/Demo files saved using the previous
Known Params graph method are outdated and must be regenerated before
quoting graph accuracy.**

## Test suites

```powershell
python -m pytest -q
python -m pytest Tests/test_robust_training.py Tests/test_graph_likelihood.py Tests/test_graph_sampling_integration.py Tests/test_ml_pipeline.py -q
```

Open `Docs/APS_Demo_Runbook.md` for the off-screen presentation sequence.
Keep the repository's original APS simulation modules and source datasets
intact; model improvements are layered on top, not substitutions for evidence.

## Owen dashboard integration (APS Part 2)

The Experiment Lab's Argmax trial results now include a prediction confusion
matrix (rows are actual source zones; columns are predicted zones plus an
explicit no-prediction category) and accuracy versus **observed missing-zone
count**, with sample counts shown. Both plots derive from the same seeded trials
and preserve abstentions as incorrect for accuracy.

In Live Facility, switch to **2D Network** and expand **Edit schematic facility
positions** to adjust zone coordinates. This is presentation-only: zone IDs,
connectivity, 3D geometry, source simulation, and inference are unchanged.
Positions remain local to the current Streamlit browser session.

These changes adapt the useful evaluation and layout ideas from
`OB/new-version/aps_dashboard.py` without replacing the integrated dashboard
or claiming that uploaded CSVs are live simulations.

Regression tests: `python -m pytest Tests/test_dashboard_diagnostics.py -q`.
