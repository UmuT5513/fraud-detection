# Credit Card Fraud Detection: Data Mining Term Project

**Group 9 | Topic 1 | SEED = 5009**

Imbalanced binary classification on the Kaggle "Credit Card Fraud Detection" (ULB) dataset.
Each team member tries their own model(s). This repository provides the **shared
infrastructure**, so that every model is trained and evaluated on exactly the same data
sample, train/test split, cross-validation folds, preprocessing and metrics.

## Presentation and report

<table>
  <tr>
    <th width="62%">Slides (12 pages)</th>
    <th width="38%">Report (11 pages, IEEE two-column)</th>
  </tr>
  <tr>
    <td>
      <a href="G9_final/G9_slides.pdf"><img src="docs/preview/slide-01.png" alt="Title slide: research questions RQ1–RQ3"></a>
    </td>
    <td rowspan="2" valign="top">
      <a href="G9_final/G9_report.pdf"><img src="docs/preview/report-p1.png" alt="First page of the report"></a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="G9_final/G9_slides.pdf"><b>Slides (PDF)</b></a> ·
      <a href="G9_final/G9_slides.pptx">PowerPoint</a>
      &nbsp;|&nbsp;
      <a href="G9_final/G9_report.pdf"><b>Report (PDF)</b></a> ·
      <a href="G9_final/G9_report_html/report_EN.html">HTML source</a>
    </td>
  </tr>
</table>

<details>
<summary><b>Selected slides</b> (click to expand)</summary>
<br>

| | |
|---|---|
| ![Accuracy misleads, so we use PR-AUC](docs/preview/slide-05.png) | ![The top three models are close](docs/preview/slide-06.png) |
| ![Imbalance handling depends on the model](docs/preview/slide-07.png) | ![Final model: 13 of 18 frauds, one false alarm](docs/preview/slide-08.png) |
| ![Cost-based thresholds beat 0.5 for GNB and IF](docs/preview/slide-11.png) | |

</details>

## Team

| Name | Student number | Model file | Model(s) |
|------|----------------|------------|----------|
| Yunus Emre Tanrıverdi | 221015009 | `src/models/yunus.py`, `src/models/baseline.py` | Logistic Regression, DummyClassifier baseline |
| Umut Ağrıman | 221015040 | `src/models/umut.py` | Gaussian Naive Bayes, Isolation Forest |
| Mehmet Kağıtlı | 221015024 | `src/models/mehmet.py` | Decision Tree |
| Fatma Betül Denizli | 220105032 | `src/models/betul.py` | HistGradientBoosting (4 variants, tuning, ablation) |
| Ömer Faruk Kanat | 221015042 | `src/models/omer.py` | Random Forest, Gradient Boosting |

- **Report:** [`G9_final/G9_report.pdf`](G9_final/G9_report.pdf) (English, IEEE two-column;
  source `G9_final/G9_report_html/report_EN.html`).
- **Slides:** [`G9_final/G9_slides.pdf`](G9_final/G9_slides.pdf) (also as `G9_final/G9_slides.pptx`).
- **Everything in one place:** `notebooks/final_project.ipynb` reproduces the work of all five
  members end to end (EDA, CV of all models, tuning results, ablations, cost analysis, final test
  evaluation, error analysis, time-based split) in about 6–8 minutes (measured: 5.6 and 7.8 min). The exploratory
  LazyPredict scan (~17 min, would exceed the 30-minute limit) is kept only as commented-out code
  and its saved result is loaded; re-tuning is switched off by the `RUN_TUNING` flag at the top.

## Research questions

1. How can the class imbalance problem of the dataset be handled?
2. How misleading is accuracy on this dataset compared with PR-AUC, recall and F1?
3. Does a random train/test split show higher performance than it really is, compared with a
   time-based split?

## Main results

### Cross-validation (model selection)

Best variant per model family, 5-fold CV on the train set (from `results/cv_results.csv`),
sorted by PR-AUC. Recall and F1 are at the default 0.5 threshold.

| Model | Member | Variant | PR-AUC (mean ± std) | Recall | F1 |
|-------|--------|---------|---------------------|--------|----|
| HistGradientBoosting_tuned_smote (lr 0.3, 300 iter, 15 leaves, L2 1) | Betül | smote | **0.820 ± 0.029** | 0.838 | 0.795 |
| HistGradientBoosting (default) | Betül | smote | 0.808 ± 0.055 | 0.851 | 0.809 |
| RandomForest (default) | Ömer | none | 0.801 ± 0.024 | 0.730 | 0.794 |
| LogisticRegression_tuned_none (C=0.1, L1) | Yunus | none | 0.769 ± 0.038 | 0.569 | 0.680 |
| GaussianNB_tuned (var_smoothing 100) | Umut | smote | 0.740 ± 0.060 | 0.407 | 0.537 |
| DecisionTree_mehmet_tuned_none (entropy, depth 5, leaf 5) | Mehmet | none | 0.724 ± 0.082 | 0.702 | 0.776 |
| GradientBoosting (default) | Ömer | smote | 0.712 ± 0.054 | 0.809 | 0.536 |
| IsolationForest_normal_only_tuned | Umut | none | 0.415 ± 0.077 | 0.663 | 0.331 |
| DummyClassifier (baseline) | Yunus | none | 0.002 ± 0.000 | 0.000 | 0.000 |

The top three differ by less than one standard deviation (only 74 frauds, 14–15 per fold).

### Final model and test set

**Final model: `HistGradientBoosting_tuned_smote`**, chosen on CV before looking at the test
set (highest mean PR-AUC; Random Forest, the runner-up, has the lowest std). On the held-out test set (10,000 rows, 18 frauds, threshold
0.5) it reaches PR-AUC 0.738, precision 0.93, recall 0.72 (13 of 18 frauds, 1 false alarm).
Cost (missed fraud amount + 5 per false alarm) falls from 2,765 (flag nothing) to 288 (−90 %).
The best model of every member on the test set is in `results/final_test_results.csv`.

### Main findings

- The effect of imbalance handling depends on the model: SMOTE is essential for boosting
  (HGB 0.293 → 0.808) but lowers PR-AUC for Random Forest and Logistic Regression. Random
  undersampling was the weakest variant for every model.
- Accuracy is misleading: a model that never flags fraud gets 99.82 % accuracy.
- The default 0.5 threshold is not cost-optimal for any model; a cost-based threshold cut the
  cost of the tuned GaussianNB by 74 % (honest, out-of-fold estimate).
- In this sample a time-based split did not lower test PR-AUC compared with a random split.

## Who did what

All five members contributed equally (20 % each; the signed contribution table is in the report).

- **Yunus Emre Tanrıverdi:** shared infrastructure (data download and sampling, stratified
  split and CV folds, leakage-free preprocessing and imbalance pipeline, evaluation and OOF
  export, model registry and `run_all.py`, tuning helper `src/tune.py`, baseline), Logistic
  Regression with hyperparameter tuning (`src/models/yunus.py`,
  `report/notes_logistic_regression.md`).
- **Umut Ağrıman:** Gaussian Naive Bayes and Isolation Forest models with hyperparameter tuning
  (`src/models/umut.py`, `results/tuning/`), and the cost / threshold analysis
  (`notebooks/umut_cost_threshold.ipynb`, `report/figures/umut_*.png`, `results/umut_thresholds.csv`).
- **Mehmet Kağıtlı:** Decision Tree with the four imbalance variants and hyperparameter tuning of
  `criterion`, `max_depth` and `min_samples_leaf` (`src/models/mehmet.py`,
  `results/tuning/DecisionTree_mehmet_*.csv`, `report/notes_decision_tree.md`).
- **Fatma Betül Denizli:** HistGradientBoosting with the four imbalance variants and
  hyperparameter tuning (`src/models/betul.py`, `results/tuning/HistGradientBoosting_smote.csv`),
  ablation study of the pipeline steps (`notebooks/betul_ablation.py`,
  `results/betul_ablation.csv`), `report/notes_gradient_boosting.md`. Her model is the final model.
- **Ömer Faruk Kanat:** exploratory data analysis and figures, LazyPredict scan, Decision Tree /
  Random Forest / Logistic Regression / Gradient Boosting experiments, GridSearchCV for RF and GB,
  KNN and undersampling experiments, RF/LR ablation, time-based vs random split, error and
  overfitting analysis (`notebooks/omer.ipynb`, `results/omer_*.csv`, `report/figures/omer_*.png`);
  Random Forest and Gradient Boosting in the shared pipeline (`src/models/omer.py`); final
  test-set evaluation of every member's best model (`results/final_test_results.csv`); report.

## Dataset

| | |
|---|---|
| Name | Credit Card Fraud Detection (Machine Learning Group, ULB) |
| Source | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| kagglehub id | `mlg-ulb/creditcardfraud` (dataset version 3) |
| Downloaded on | 2026-11-26 |
| Size | 284,807 transactions, 492 frauds (0.172%), 31 columns, ~144 MB |
| License | Open Data Commons Database Contents License (DbCL) v1.0, http://opendatacommons.org/licenses/dbcl/1.0/ |
| Suggested citation | See [References and data license](#references-and-data-license) |

Columns: `Time` (seconds since the first transaction), `V1`–`V28` (PCA components,
already anonymised), `Amount` (transaction amount), `Class` (1 = fraud, 0 = normal).

The raw CSV is **not** committed (`data/` is git-ignored). Every member downloads it locally.

## Setup (Windows + VS Code)

Requires Python 3.10 or newer (developed with Python 3.13).

```powershell
py -3.13 -m venv .venv                     # or any installed Python >= 3.10
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

An Anaconda base environment with the same package versions also works (scikit-learn 1.6.1,
imbalanced-learn 0.13.0), e.g. `& "$env:USERPROFILE\anaconda3\python.exe" run_all.py`.

If PowerShell refuses to run `Activate.ps1`, either run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or skip activation and call
the interpreter directly, e.g. `.venv\Scripts\python.exe run_all.py`.

In VS Code: `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`. Notebooks in
`notebooks/` use the same `.venv` kernel (`ipykernel` is included in the requirements).

All package versions are pinned in `requirements.txt`. Do not upgrade them on your own;
different versions can give different results.

## Download the data

```powershell
python -m src.download_data
```

This downloads the dataset with `kagglehub` and copies `creditcard.csv` to `data/`, then
checks that it has 284,807 rows and the expected 31 columns. If the download fails (no
internet, Kaggle problem), the script prints manual instructions: download the zip from the
Kaggle page, unzip it and put `creditcard.csv` into `data/`, then run the command again
to validate the file.

## Run

```powershell
python -m src.data                 # class-balance check of sample, split and CV folds
python run_all.py                  # cross-validate all registered models
python run_all.py --only baseline  # only the models in src/models/baseline.py
```

`run_all.py` prints the metrics of every model/variant and the total run time. The full run
(21 specs, 41 model/variant jobs) takes about 5–7 minutes on a 20-core laptop (about 20 minutes
of total fit time, folds run in parallel); the slowest job is `GradientBoosting` with SMOTE
(~95 s per fold).

Other analyses (not part of `run_all.py`):

```powershell
python notebooks/betul_ablation.py   # HGB ablation -> results/betul_ablation.csv (1-2 min)
```

- `notebooks/umut_cost_threshold.ipynb`: cost / threshold analysis on the OOF predictions
  (run `python run_all.py --only umut` first so the OOF files exist).
- `notebooks/omer.ipynb`: EDA, LazyPredict, RF/GB/LR/DT experiments, ablation, time-based
  split, error analysis, final test evaluation and report figures. The LazyPredict cell alone
  takes about 17 minutes (LabelSpreading and LabelPropagation); skip it to run the rest in a
  few minutes.

## Reproducibility: SEED = 5009

`SEED = 5009` in `src/config.py` is the **only** source of randomness in the project. It
controls:

- the 50,000-row sample drawn from the full dataset,
- the 80/20 stratified train/test split,
- the 5-fold stratified CV folds,
- SMOTE and random undersampling,
- every model: `build_pipeline()` automatically sets each unset `random_state`
  (also in nested estimators) to `SEED`.

Rules:

- **Never hard-code `random_state` anywhere.** Leave it unset (it is filled with `SEED`), or
  import `SEED` from `src.config` if you need it explicitly.
- Changing `SEED` changes the sample, the split and the folds, so **all** results must be
  regenerated with `python run_all.py`.

## Experimental setup

| Step | Setting |
|------|---------|
| Sample | 50,000 random rows (`df.sample(n=50000, random_state=SEED)`), 92 frauds |
| Train / test | 80% / 20%, stratified: 40,000 rows (74 frauds) / 10,000 rows (18 frauds) |
| Model selection | 5-fold stratified CV on the **train** set only (14–15 frauds per validation fold) |
| Test set | Held out; used only once for the final evaluation, never for model selection |

Each validation fold has only 14–15 frauds, so missing a single fraud changes recall by
~7 points. **Always look at the std as well as the mean** when comparing models.

## Pipeline and imbalance variants

`build_pipeline(model, variant)` in `src/pipeline.py` wraps any scikit-learn classifier in an
imbalanced-learn `Pipeline`:

```
preprocess (RobustScaler on Time and Amount, V1–V28 unchanged) -> [sampler] -> model
```

| Variant | What it does |
|---------|--------------|
| `none` | No imbalance handling |
| `class_weight` | Sets `class_weight="balanced"` on the model (error if the model has no such parameter) |
| `smote` | SMOTE oversampling of the minority class |
| `undersample` | Random undersampling of the majority class |

The scaler and the sampler live **inside** the pipeline. During cross-validation they are
fit only on the training part of each fold, and samplers are applied only during fit, never
to validation or test data. This prevents data leakage.

## Metrics and outputs

`src/evaluate.py` evaluates on the shared CV folds:

- `average_precision` (PR-AUC): the **main metric**, suited to heavy class imbalance,
- `recall`, `precision`, `f1`: computed from `predict()`, i.e. at the model's default
  threshold (0.5 for probabilistic models),
- `roc_auc`.

| File | Content | In git? |
|------|---------|---------|
| `results/cv_results.csv` | One row per model + variant: mean and std of each metric | Yes (see workflow below) |
| `results/timings.csv` | Fit time per model + variant (varies between runs and machines) | No |
| `results/oof/<model>_<variant>.csv` | Out-of-fold predictions, only for specs with `save_oof=True` | No |
| `results/tuning/<model>_<variant>.csv` | Grid-search results: PR-AUC mean and std of every combination (see [Hyperparameter tuning](#hyperparameter-tuning)) | Yes |

Re-running a model replaces its existing row; it is never added twice.

OOF files have the columns `index` (row index in `creditcard.csv`), `y_true`, `y_proba` and
`Amount` (raw, unscaled). They are meant for threshold / cost analysis and PR curves.
`FP_COST = 5` in `src/config.py` is the cost of one false alarm for that analysis. If a
model has no `predict_proba`, `y_proba` holds `decision_function` scores, which are not
probabilities: they are fine for PR curves and ranking, but a 0.5 threshold is meaningless.

## Adding your model

1. Create `src/models/<your_name>.py` (lowercase ASCII letters, digits and underscores).
2. Define a `SPECS` list:

   ```python
   from sklearn.linear_model import LogisticRegression

   from src.models import ModelSpec

   SPECS = [
       ModelSpec(
           name="LogisticRegression",          # must be unique across the whole team
           model=LogisticRegression(max_iter=1000),
           variants=["none", "class_weight", "smote", "undersample"],
           save_oof=True,                      # optional, default False
       ),
   ]
   ```

3. Run only your file while developing: `python run_all.py --only <your_name>`.

`run_all.py` finds every module in `src/models/` automatically; you never need to edit it.
Files whose names start with `_` are skipped, so they can hold shared helper code. Two specs
with the same `name` raise an error. `save_oof=True` trains every fold a second time, so
turn it on only for the models you will analyse.

**Time budget:** the full `python run_all.py` must finish in under 30 minutes on a 16 GB
laptop without a GPU. Watch out for `smote`, which doubles the training data (~80k rows),
and for slow models (SVM with an RBF kernel, kNN). Check `results/timings.csv`.

## Hyperparameter tuning

`src/tune.py` grid-searches model parameters on the **same** CV folds and with the same main
metric as `run_all.py`: `GridSearchCV` on `build_pipeline(model, variant)` with `cv=get_cv()`,
`scoring="average_precision"` (PR-AUC) and `n_jobs=N_JOBS`. The test set is not used.

1. In your model file, add an optional `GRIDS` dict next to `SPECS`:
   `{"<spec name>": {"<variant>": {param grid}}}`. Use plain parameter names (`"C"`, not
   `"model__C"`); the `model__` prefix the pipeline needs is added automatically. Each variant
   gets its own grid, so a slow value can be dropped for one variant only.
2. Run it:

   ```powershell
   python -m src.tune <your_name>      # e.g. python -m src.tune yunus
   ```

   For every spec/variant this prints the best parameters with their PR-AUC mean ± std and
   writes all combinations, ranked, to `results/tuning/<spec name>_<variant>.csv`. Commit these
   CSVs; they document how the parameters were chosen. Tuning times are only printed, not saved.
3. Copy the best parameters into a **new, fixed `ModelSpec`** (e.g. `LogisticRegression_tuned`)
   and run `python run_all.py --only <your_name>`. Keep the default spec, so default and tuned
   rows can be compared in `results/cv_results.csv`.

Why a separate fixed spec: `run_all.py` must stay fast and deterministic and only evaluate.
If it re-tuned on every run, the full run would multiply in time and the 30-minute budget would
break. A spec has one model object, so if the best parameters differ between variants, give each
variant its own spec (e.g. `LogisticRegression_tuned_none`, `LogisticRegression_tuned_class_weight`).

**Selection bias:** the best parameters are selected on the same CV folds that then report
their score, so a tuned model's CV PR-AUC is slightly optimistic. The default parameters are
usually inside the grid, so "tuned ≥ default" is expected and does not mean the improvement is
real. Compare the gain with the std and state this bias in the report. The only unbiased
estimate is the single final evaluation on the held-out test set.

Example, from `src/models/yunus.py`:

```python
SPECS = [
    ModelSpec("LogisticRegression", LogisticRegression(max_iter=1000, solver="liblinear"),
              ["none", "class_weight", "smote", "undersample"]),
    # Best parameters from python -m src.tune yunus, written here as fixed values.
    ModelSpec("LogisticRegression_tuned_none",
              LogisticRegression(max_iter=1000, solver="liblinear", C=0.1, penalty="l1"),
              ["none"]),
    ModelSpec("LogisticRegression_tuned_class_weight",
              LogisticRegression(max_iter=1000, solver="liblinear", C=0.01, penalty="l2"),
              ["class_weight"]),
]

_LR_GRID = {"C": [0.001, 0.01, 0.1, 1, 10], "penalty": ["l1", "l2"]}
GRIDS = {
    "LogisticRegression": {
        "none": _LR_GRID,
        # C=10 dropped: too slow with class_weight="balanced" (liblinear).
        "class_weight": {"C": [0.001, 0.01, 0.1, 1], "penalty": ["l1", "l2"]},
    },
}
```

Each grid combination costs 5 fits, so keep grids small and check the printed tuning time.

## Team workflow

1. Work on your own branch and change **only** `src/models/<your_name>.py`:

   ```powershell
   git checkout main
   git pull
   git checkout -b <your_name>
   ```

2. While developing, run `python run_all.py --only <your_name>`.
3. **Do not commit `results/cv_results.csv` from your branch.** Running the script changes it
   locally; discard that change before committing, to avoid merge conflicts:

   ```powershell
   git restore results/cv_results.csv
   git add src/models/<your_name>.py
   git commit -m "Add <model> models"
   git push -u origin <your_name>
   ```

4. Open a pull request and merge it into `main`.
5. After the merge, one person runs the full pipeline on `main` and commits the results:

   ```powershell
   git checkout main
   git pull
   python run_all.py
   git add results/cv_results.csv
   git commit -m "Update CV results"
   git push
   ```

Add a short weekly group summary to `JOURNAL.md`.

## Project structure

```
.
├── data/                   # creditcard.csv (git-ignored, downloaded locally)
├── notebooks/
│   ├── final_project.ipynb # all members' work end to end (start here)
│   ├── omer.ipynb          # EDA, experiments, final test evaluation, report figures
│   ├── umut_cost_threshold.ipynb  # cost / threshold analysis
│   └── betul_ablation.py   # HistGradientBoosting ablation study
├── G9_final/
│   ├── G9_report.pdf       # final report (English, IEEE two-column)
│   ├── G9_report_html/     # report source (report_EN.html) and all report figures
│   └── G9_slides.pdf, G9_slides.pptx   # presentation slides
├── docs/preview/           # slide and report page previews shown in this README
├── results/
│   ├── cv_results.csv      # CV metrics, one row per model + variant (committed)
│   ├── final_test_results.csv  # single test-set evaluation of each member's best model
│   ├── betul_ablation.csv, omer_*.csv  # ablation, notebook CV/test results
│   ├── umut_thresholds.csv # cost-optimal thresholds
│   ├── timings.csv         # fit times (git-ignored)
│   ├── tuning/             # grid-search results per model + variant (committed)
│   └── oof/                # out-of-fold predictions (git-ignored)
├── src/
│   ├── config.py           # SEED, paths, constants (FP_COST, sample size, ...)
│   ├── download_data.py    # download and validate creditcard.csv
│   ├── data.py             # load_data(), get_train_test(), get_cv()
│   ├── pipeline.py         # build_pipeline(model, variant)
│   ├── evaluate.py         # evaluate(), save_oof_predictions()
│   ├── tune.py             # tune(), python -m src.tune <module> (runs GRIDS)
│   └── models/
│       ├── __init__.py     # ModelSpec
│       ├── baseline.py     # DummyClassifier baseline
│       ├── betul.py        # HistGradientBoosting
│       ├── mehmet.py       # Decision Tree
│       ├── omer.py         # Random Forest, Gradient Boosting
│       ├── umut.py         # Gaussian Naive Bayes, Isolation Forest
│       └── yunus.py        # Logistic Regression
├── run_all.py              # discovers src/models/* and runs CV for every spec
├── requirements.txt        # pinned package versions
├── JOURNAL.md              # weekly group log
└── README.md
```

## References and data license

**License:** Open Data Commons Database Contents License (DbCL) v1.0
(http://opendatacommons.org/licenses/dbcl/1.0/), as stated on the Kaggle page
(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

**Citation:** the dataset page asks users to cite the ULB papers on this dataset, e.g.

> A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, "Calibrating probability with
> undersampling for unbalanced classification," in *Proc. IEEE Symposium Series on Computational
> Intelligence (SSCI)*, 2015, pp. 159–166, doi: 10.1109/SSCI.2015.33.

The full reference list of the project is in the report.
