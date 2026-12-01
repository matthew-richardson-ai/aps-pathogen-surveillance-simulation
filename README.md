# Adaptive Pathogen Surveillance (APS)

**CSC 4240 Artificial Intelligence | Tennessee Technological University**

**Team:** Emmanuel Zuniga, Justin Hortopanu, Jimmy Finnegan, Owen Brown, and Matthew Richardson.

APS is a Python project that tests how well existing AI methods can locate the source of a simulated contamination event when sensor readings are incomplete or noisy. It also asks whether choosing a useful place to take one more measurement improves the prediction.

The project uses an eight-zone facility simulation. It does not connect to physical sensors or diagnose real pathogens.

**For the instructor or TA:** The fastest way to review the project is to follow **Run the project** below, then open the Streamlit dashboard. The full evaluation script generates the results displayed in the repeated-trial comparison. You can also run the automated tests to check the code.

## Get the project

**Completed project branch:** [feature/demo-ready-aps](https://github.com/matthew-richardson-ai/aps-pathogen-surveillance-simulation/tree/feature/demo-ready-aps)

The repository is public. The finished dashboard and evaluation code are on this branch, which is not yet merged into the default `main` branch.

If you're using **the course submission ZIP**, extract it and open a terminal in the folder containing this `README.md` and `requirements.txt`. You can skip cloning.

If you're downloading directly from GitHub, clone the completed branch:

```bash
git clone --branch feature/demo-ready-aps --single-branch https://github.com/matthew-richardson-ai/aps-pathogen-surveillance-simulation.git
cd aps-pathogen-surveillance-simulation
```

All remaining commands should be run from that project folder.

## Run the project

You'll need **Python 3.11**. Git is only needed if you are cloning the repository. An internet connection is needed to install Python packages.

### Windows (PowerShell)

**1. Create and activate a virtual environment.**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If the `py` launcher is unavailable, use `python -m venv .venv` after checking that `python --version` reports Python 3.11. If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and try the activation command again. This changes the policy only for that terminal session.

If activation or the launcher is unavailable but Python is installed, use the full path to its executable to create the environment (adjust the path for your installation):

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
```

You can then run every project command without activation by using `.\.venv\Scripts\python.exe` in place of `python`. Python 3.11 is the tested project target; other Python versions are not guaranteed to reproduce the same results.

Virtual environments are machine-specific. If the project is stored in OneDrive, keep the virtual environment outside the synchronized folder when possible. Do not copy a virtual environment between computers. A missing base Python executable requires recreating the environment with an installed Python interpreter, not changing the simulation source code.

**2. Install the dependencies.**

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

This one requirements file installs everything needed for the simulator, AI models, dashboard, experiment scripts, and tests. The separate `OB/requirements.txt` is kept for older dashboard-only workflows, but you do not need to install it again.

**3. Run the tests.**

```powershell
python -m pytest -q
```

Run the command above to see the current test count. GitHub Actions runs the same automated Python suite for the completed project branch.

**4. Generate the saved experiment results.**

```powershell
python Scripts/prepare_demo_results.py
```

This step trains and evaluates the models, and creates the CSV files used for the dashboard's repeated-trial charts. It may take longer than the other steps. The dashboard can still launch without these files, but that saved-results section will be empty until this command finishes.

**5. Start the dashboard.**

```powershell
python -m streamlit run OB/live_dashboard.py
```

Open the local URL shown by Streamlit, normally [http://localhost:8501](http://localhost:8501). The first load may take a moment while the models train. Leave the terminal open while using the dashboard. Press `Ctrl+C` in that terminal to stop it.

### macOS or Linux

Use a terminal in the project folder after cloning or extracting the ZIP:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python Scripts/prepare_demo_results.py
python -m streamlit run OB/live_dashboard.py
```

Open the Streamlit URL printed in the terminal. Press `Ctrl+C` to stop the application.

## What to explore in the dashboard

The dashboard contains six tabs. The first two are arranged for a short classroom presentation:

1. **APS Demonstration:** Load a repeatable event, inspect the eight-zone facility, compare source predictions, request one additional reading, and reveal the hidden source.
2. **Experiment Lab:** Run a batch of baseline trials and immediately view accuracy, confusion matrix, and accuracy by missing-reading count. Saved four-condition model comparisons are available in an optional expander.
3. **Model Comparison:** Compare the strongest-sensor baseline, Logistic Regression, Random Forest, and graph-aware Bayesian inference.
4. **Adaptive Sampling:** Compare random sampling with information-gain sampling using the same extra-measurement budget.
5. **Live Facility:** Inspect sensor readings and optional visualization or manual sampling controls.
6. **Research Method:** Read about the AI methods and experimental design.

**Quick presentation route:** Open **APS Demonstration**, select **Load Missing Readings**, and click **Prepare ML Models** near the top (ideally before the presentation starts). This fits the original and robust Logistic Regression and Random Forest models using the committed training dataset, then caches them for reuse. The chosen demo scenario is not used for training. Show the facility and source predictions, take one additional reading if time allows, and reveal the true source. Then open **Experiment Lab** and click **Run Argmax Trials**. The 20 to 300 trials are new simulated events used to evaluate Argmax, not additional training examples. The other four tabs are optional for questions.

The demonstration now displays a five-step walkthrough and offers an expandable **How training and evaluation differ** explanation. This clarifies that Logistic Regression and Random Forest are fitted from committed training data, scored on untouched held-out events, and cached during use. Argmax and Graph-Aware Bayesian Inference require no fitted classifier. **Experiment Lab** evaluates new seeded events using Argmax only; the number-of-events slider is not a training-data control. Even if a fixed source is selected in the sidebar, Experiment Lab assigns a random source in every trial. The existing saved multi-model and adaptive-sampling evaluations remain available for deeper comparison.

The dashboard uses synthetic observations generated by the project. Some comparisons are interactive, and others use the saved outputs from the evaluation script.

## How the AI methods work

The strongest-sensor rule is our simple baseline. Logistic Regression learns weighted relationships between sensor readings and possible source zones. The integrated Random Forest combines **120 decision trees** to capture more complex patterns. Both classifiers are evaluated with their original training data and with extra noisy or incomplete training views.

Graph-Aware Bayesian Inference uses the facility connections and plausible signal patterns to compare possible source locations. It does not receive the true source or the hidden signal settings for an event. For follow-up sampling, we compare a random location with a location selected to reduce expected uncertainty.

The project tests these methods rather than assuming one approach must always win. We measure exact-source accuracy and graph-distance error, including under high noise, missing readings, and combined stress.

## Real-world field-data pilot (optional)

The dataset dropdown also offers **METEC Real Methane — Pilot**, a small
APS-compatible CSV derived from real measurements at eight field sensors.
It contains **286 time windows from 17 independent controlled methane releases**,
with chronological, event-separated train/validation/test windows
(**96 / 105 / 85**). It uses five *proxy* source-location labels, each mapped
to the real monitoring sensor nearest a documented METEC source group.
These are not the same eight rooms as APS's synthetic building.

To test the ML architectures on real readings, open **APS Demonstration**,
select **METEC Real Methane — Pilot** under the dataset selector, click
**Prepare ML Models**, then open **Model Comparison**. The same supervised
Logistic Regression and Random Forest algorithms train on real readings and
are scored on held-out release events. Graph-Aware Bayesian Inference, APS
graph distance, and synthetic adaptive sampling are not valid for the
field-site geometry and are excluded from real-data benchmarking. The five-step
live facility simulation still uses synthetic scenarios; do not mix its metrics
with the real pilot. Experiment Lab remains synthetic and Argmax-only.

For exact upstream citation, sensor positions, label mapping, normalization,
independent event splits, and limitations, see
[METEC Real Methane Pilot](Docs/METEC_Real_Data_Pilot.md). The original
datasets are credited to Daniels, Jia and Hammerling (2024) from
[wsdaniels/DLQ](https://github.com/wsdaniels/DLQ); the required MIT notice
is retained under `Data/External/METEC_UPSTREAM_LICENSE.txt`.
The prepared CSV is committed, so the pilot works **offline** after pulling.
To rebuild it from pinned original public CSV sources using an internet
connection, run `python Scripts/import_metec_real_data.py`.

## Data and experiment outputs

The default model-training dataset is **`Justin/Data/outbreak_dataset_20261101_230700_744788.csv`**. It was generated by `Justin/generate_dataset.py` from the project's eight-zone synthetic facility and signal/noise simulator. It is **not** a downloaded pathogen dataset or real sensor observations. Each `run_id` identifies a simulated event with a hidden `true_source_node`, eight sensor readings, eight corresponding missingness flags, and scenario metadata.

The generator assigns train/validation/test partitions (approximately 70/15/15, keeping related failure groups in the same split). **Logistic Regression and Random Forest are standard scikit-learn classifiers**, fitted separately to original training rows and training rows with three additional sparse/noisy *views*. These augmented views are not independently generated events. Only the 16 sensor reading/missingness features enter model predictions; the true source is a training target and later an evaluation label. The graph-aware Bayesian estimator and information-gain sampling planner are custom model-based components, not new neural-network architectures.

**Presentation-friendly dataset labels:** The current CSV appears as **APS Synthetic Benchmark (10K)**, while the two October CSVs appear as **Legacy Sensor Set A** and **Legacy Sensor Set B**. These are display aliases only. The original CSV paths and Git history are unchanged, and the full filenames remain visible inside the expanded dataset details.

**To choose or add a dataset:** In APS Demonstration, open **Choose, inspect, or add a training dataset**. You can select a named bundled CSV, inspect its train/validation/test sizes, or upload and name another compatible CSV for the current Streamlit session (up to 20 MiB). Uploads are not written to GitHub. The two older October CSVs lack the split fields required by the current model pipeline and will be flagged as incompatible. Changing the dataset requires model preparation again; changing the simulation conditions does not.

A compatible dataset needs `run_id`, `split`, `true_source_node`, and each `zone_1` through `zone_8` reading/missing pair. Labels must use valid source zones, event IDs must be unique, and failure groups must not cross data partitions. Unrelated public datasets require conversion into this labeled eight-zone schema. Experiment Lab's 20 to 300 baseline trials do not retrain the supervised models. Saved `Results/Demo` model comparisons were generated using the default bundled dataset, even if another CSV is selected in the dashboard.

The loader also recognizes `Team/Justin/Data/` for earlier repository layouts. **Keep the dataset folder** when exporting or submitting APS. No real pathogen data or physical sensors are required.

To generate the results again:

```bash
python Scripts/prepare_demo_results.py
```

The script writes five files to `Results/Demo/`:

- `heldout_model_summary.csv`: accuracy and graph error on the untouched test split
- `heldout_model_predictions.csv`: held-out predictions for inspection
- `sampling_summary.csv`: accuracy and sample budget by model, policy, and condition
- `sampling_runs.csv`: individual matched trial records
- `experiment_metadata.json`: settings and evaluation details

These files are generated locally and are intentionally excluded from Git by `.gitignore`. If reviewing a submitted ZIP, use the included copies if present or run the script above to recreate them.

The current evaluation uses 1,500 held-out test cases and 100 fresh simulated events in each of four conditions. Random sampling and information-gain sampling are given one extra measurement each. Static sampling gets none.

### Selected results from the final evaluation

| Method | Held-out exact-source accuracy |
|---|---:|
| Strongest-sensor baseline | 86.20% |
| Logistic Regression (Original) | 92.00% |
| Logistic Regression (Robust) | 92.47% |
| Random Forest (Original) | 92.93% |
| Random Forest (Robust) | 93.00% |
| Graph-Aware Bayesian Inference | 91.47% |

With missing readings, robust Logistic Regression reached 73% accuracy without another sample, 94% with a random sample, and 100% with an information-gain sample in that 100-trial condition. In combined stress, the graph-aware model reached 57% with information-gain sampling.

These are results from a controlled simulation, not a real-world detection system. The additional measurement uses a fixed, cleaner noise setting (standard deviation 0.04). A better result than static sampling does not, by itself, establish that choosing a location intelligently is consistently better than choosing one at random. The comparisons and limitations are discussed in [the final results document](Docs/APS_Final_Results.md).

## Other ways to check the code

Run a single baseline simulation and inspect the printed source, readings, prediction, and graph error:

```bash
python Scripts/run_pipeline.py
```

Run the full test suite again:

```bash
python -m pytest -q
```

If something does not start:

- **"No APS training dataset found":** Check that the CSV files in `Justin/Data/` or `Team/Justin/Data/` were included.
- **"No module named streamlit", "No module named plotly", or another missing package:** Confirm that you are using the completed branch and its root `requirements.txt`. On Windows, run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`, then `.\.venv\Scripts\python.exe -m pip check`. On macOS or Linux, use the activated environment and `python -m pip install -r requirements.txt` followed by `python -m pip check`. Relaunch the dashboard using the same environment.
- **Repeated-trial results are unavailable in the dashboard:** Run `python Scripts/prepare_demo_results.py` from the project root and reload the page.
- **The browser does not open automatically:** Use the local URL printed by Streamlit.

## Project files and further reading

| Location | Purpose |
|---|---|
| `Simulation/` | Facility, source signals, and sensor behavior |
| `Localization/` | Baseline, supervised ML, and Bayesian source estimation |
| `Adaptive/` | Information-gain sampling |
| `OB/` | Streamlit dashboard and sampling experiments |
| `Evaluation/` | Evaluation metrics |
| `Scripts/` | Simulation and experiment entry points |
| `Tests/` | Automated tests |
| `Justin/Data/` | Committed synthetic training data |
| `Docs/` | Methods, results, and presentation notes |

For dashboard controls, see [the dashboard guide](OB/LIVE_DASHBOARD_README.md). For model assumptions, see [the methods document](Docs/APS_Robust_Localization_Methods.md). The older [benchmark findings](Docs/APS_Benchmark_Findings.md) describe a previous graph model that used true event parameters; those older graph-model figures should not be confused with the current blind Bayesian evaluation.

APS was built for CSC 4240 to explore how existing AI techniques can help with a source-localization problem. Its scope is limited to reproducible spatial simulations; a practical monitoring system would require real sensors, validated data, and a much more detailed physical model.
