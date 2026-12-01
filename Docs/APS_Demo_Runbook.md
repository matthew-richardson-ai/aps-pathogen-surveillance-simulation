# APS Classroom Demonstration: Presenter Runbook

CSC 4240 | Adaptive Pathogen Surveillance | Simulation-only research project

## Purpose

Demonstrate the approved question: Can a machine-learning model infer the hidden source of a simulated contamination event from noisy, missing sensor readings, and can one strategically chosen additional sample improve the prediction?

Show an actual eight-zone NetworkX facility. No physical sensors, genomics, clinical conclusions, transport simulation, or real pathogen identification is implemented.

## Prepare the machine (at least one day before presenting)

From the repository root with the final demo branch checked out:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r OB/requirements.txt
python -m pytest -q
python Scripts/prepare_demo_results.py
python -m streamlit run OB/live_dashboard.py
```

The experiment script creates real computed files under `Results/Demo`:
- `heldout_model_summary.csv` and `heldout_model_predictions.csv`
- `sampling_summary.csv` and `sampling_runs.csv`
- `experiment_metadata.json`

These output files are *not automatically part of GitHub*. Review their values and submit/commit deliberately. Never state results from prior exploratory runs as though they came from these final experiments.

For a presentation on another computer, bring the exact code branch, Python environment instructions, and CSV files. Test the projector resolution and browser zoom, and launch Streamlit before the audience arrives. Keep the terminal minimized but running.

## Short classroom demonstration (two tabs, about three minutes)

The first two dashboard tabs are deliberately arranged for this sequence.
The APS Demonstration tab visibly labels five steps: choose conditions, prepare
supervised models once, compare predictions, request an additional reading,
then reveal and evaluate. Beneath the scenario controls, the dashboard shows
the exact selected CSV dataset name. Use **Choose, inspect, or add a training
dataset** to inspect the default bundled dataset
(`Justin/Data/outbreak_dataset_20261101_230700_744788.csv`), review its
training/validation/test split, or upload a compatible new CSV and give it a
display name. The upload is session-only and uses no real sensor data. For a
short classroom demo, leave the original default selected. The short **How training and evaluation differ**
expander provides a concise response if the audience asks why training and
simulation trials are separate. The final reveal button appears in step five.
There is no need to show every panel. Start Streamlit before presenting and,
if possible, generate the saved experiment CSV files in advance.

### 0:00 to 0:25 | Introduce APS (Matthew)

Explain that **Adaptive Pathogen Surveillance (APS)** is an eight-zone
simulation. It tests whether AI can infer a hidden contamination source from
noisy or missing sensor readings, and whether one intelligently selected
additional measurement helps. It is not a deployed pathogen detector.

### 0:25 to 1:05 | Show a simulated event (Emmanuel)

Stay on **APS Demonstration** and click **Load Missing Readings**.
Show the facility and explain the hidden source, graph connections, noise,
and missing sensor readings. Do not reveal the true source yet.

### 1:05 to 1:45 | Explain the predictions (Justin and Jimmy)

Point out **Argmax**, the rule-based strongest-sensor baseline.
Use **Prepare ML Models**, located just under the scenario presets. Prefer clicking it before the presentation. It fits the supervised classifiers on the committed synthetic training partition and caches them for the running application. Choosing a demo scenario does not affect model training.
Logistic Regression learns weighted relationships; Random Forest combines
120 decision trees; graph-aware Bayesian inference uses the known graph
and a range of plausible signal settings without seeing the event's true
configuration. The models use synthetic training data and are evaluated
against held-out examples, not training accuracy.

### 1:45 to 2:15 | Take one additional reading (Matthew)

In **APS Demonstration**, choose a sampling model and click
**Select and Measure Next Zone**. The selector considers unobserved zones
and estimates which reading would reduce uncertainty. Use the step-five **Reveal True Source and Score Predictions** button
afterward to explain exact correctness and graph-distance error.
One successful sample is not proof of a general improvement.

### 2:15 to 3:00 | Experiment Lab and conclusion (Owen / group)

Switch to **Experiment Lab**, leave the simulated event count at 100, and click
**Run Argmax Trials**. These 100 events evaluate the training-free Argmax baseline; they are not new training data. Show the accuracy score, confusion matrix, and
accuracy grouped by unavailable sensor count. These plots come from the
same new seeded simulations.

If the instructor asks whether the chosen sampling location is better
than random, open **Saved evaluation: model and sampling comparison** in
Experiment Lab. Both sampling policies receive one additional measurement;
the static control receives none. The final results do not establish that
information gain consistently beats random sampling.

Finish by identifying the main limit: APS is a reproducible spatial
simulation, not an airflow model or a physical sensor deployment.

## Additional explanations for questions

### Updated localization explanation

The dashboard compares the **Argmax Baseline**, robust and original
**Logistic Regression** and **Random Forest**, and **Graph-Aware Bayesian
Inference**. The trained models receive sixteen sensor reading/missingness
features, while the graph method assumes the known graph topology and a
family of exponential signal-decay relationships. It **does not** receive
the event's actual intensity, decay, noise, true source or ideal signals.

The graph estimator sums over plausible nuisance settings instead of being
told which settings the simulator actually used. For adaptive selection,
all methods rely on the observed readings and a predefined, parameter-blind
information-gain policy. The true source is only provided to the scoring
layer **after Reveal True Source**.

Once revealed, explain **Correct?** (exact match), **Graph Distance** (shortest
number of graph edges to the source), and **Error Reduction** (before minus
after; positive means closer). Never claim every individual extra reading
improves the result.

**Important historical-results warning:** Previous benchmarks for
"Graph-Aware Likelihood (Known Params)" used actual event signal/noise
settings. Their published percentages, including 36%→68% Combined Stress,
are valid only for that earlier method. Regenerate the Results/Demo outputs
for this blind version and report its *new* measured outcomes, whether
positive or negative.

## Presenter checklist

- [ ] Confirm the working local branch contains the reviewed dashboard and source data.
- [ ] All tests pass on the presentation machine.
- [ ] Train both original and robust ML variants at least once; confirm graph likelihood works without training.
- [ ] Run and inspect the four-condition experiment; save the CSV outputs.
- [ ] Check that labels use "Zone 1" rather than code identifiers and that all controls are legible on a projector.
- [ ] Prepare two deterministic seeds: one normal and one difficult. Confirm actual outcomes in advance and note the seeds.
- [ ] Avoid live dependency installation or training during the five-minute presentation.
- [ ] Open Streamlit before presenting and close unrelated windows/notifications.
- [ ] Have PDF/screenshot backups of the facility, model metrics, and adaptive comparison.
- [ ] Final report and demo use the same experiment definitions and numeric results.
- [ ] Verify all presenters can describe their own contribution and the full pipeline.

## If something fails live

- If model training is slow: use precomputed `heldout_model_summary.csv` and briefly describe the training inputs.
- If an adaptive run stalls: show the saved `sampling_summary.csv` and the explicit method instead of inventing an on-screen outcome.
- If the browser is unavailable: use prepared screenshots/PDFs and the CSVs, explaining that they were generated in advance by the same code.
- If any score is weaker than expected: report it as a limitation and discuss noise, missingness, and the mismatch between entropy reduction and classification accuracy.

## Questions the professor may ask

**What is the baseline algorithm?** The Maximum-Sensor-Reading (Argmax) heuristic: choose the observed zone with the largest sensor value. It is also known as a maximum-reading or winner-take-all decision rule; it is not a machine-learning classifier.

**Why use a baseline?** It tells us whether trained classifiers outperform a simple deterministic maximum-reading rule.

**What are the ML model inputs?** Eight readings plus eight missingness indicators; no true source or simulation metadata is an inference feature. Graph-aware Bayesian inference instead uses the observed readings and public graph, integrating over unknown intensity, decay, and noise rather than reading scenario settings.

**How is adaptive selection chosen?** Expected reduction in uncertainty about source location, estimated across possible next measurements using the assumed graph-distance signal model.

**Does adaptation always improve prediction accuracy?** No. Information gain and classification accuracy optimize different objectives; compare against random sampling with the same budget.

**Is this pathogen identification or disease detection?** No. The simulator models a hypothetical source and imperfect abstract readings, not a microorganism, diagnosis or measured outbreak.

**Does the map show contamination spreading over time?** No. Each event is a static spatial snapshot. Updating the controls generates a new snapshot.

**Why use the same random seed?** To make a particular scenario reproducible for evaluation and presentation. Aggregate results use many distinct seeds.
