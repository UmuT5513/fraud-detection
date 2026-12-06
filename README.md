# Credit Card Fraud Detection: Data Mining Term Project

**Group TODO | SEED = 5009**

Imbalanced binary classification on the Kaggle "Credit Card Fraud Detection" (ULB) dataset.
Each team member tries their own model(s). This repository provides the **shared
infrastructure**, so that every model is trained and evaluated on exactly the same data
sample, train/test split, cross-validation folds, preprocessing and metrics.

## Team

| Name | Student number | Model file | Model(s) |
|------|----------------|------------|----------|
| Umut Ağrıman | TODO | `src/models/umut.py` | Gaussian Naive Bayes, Isolation Forest |
| Yunus Emre Tanrıverdi | TODO | `src/models/yunus.py` | Logistic Regression |
| Mehmet Kağıtlı | 221015024 | `src/models/mehmet.py` | Decision Tree |
| TODO | TODO | `src/models/TODO.py` | TODO |
| TODO | TODO | `src/models/TODO.py` | TODO |

## Research questions

1. How can the class imbalance problem of the dataset be handled?
2. How misleading is accuracy on this dataset compared with PR-AUC, recall and F1?
3. Does a random train/test split show higher performance than it really is, compared with a
   time-based split?

## Main results

Best variant per model family, 5-fold CV on the train set (from `results/cv_results.csv`),
sorted by PR-AUC. Recall and F1 are at the default 0.5 threshold. TODO: add the tree models
and the final test-set result.

| Model | Variant | PR-AUC (mean ± std) | Recall | F1 |
|-------|---------|---------------------|--------|----|
| LogisticRegression_tuned_none (C=0.1, L1) | none | 0.769 ± 0.038 | 0.569 | 0.680 |
| GaussianNB_tuned | smote | 0.740 ± 0.060 | 0.407 | 0.537 |
| DecisionTree_mehmet_tuned_none (entropy, depth 5, leaf 5) | none | 0.724 ± 0.082 | 0.702 | 0.776 |
| IsolationForest_normal_only_tuned | none | 0.415 ± 0.077 | 0.663 | 0.331 |
| TODO: Random Forest / Gradient Boosting | TODO | TODO | TODO | TODO |
| DummyClassifier (baseline) | none | 0.002 ± 0.000 | 0.000 | 0.000 |

## Who did what

TODO: one line per member (the signed contribution table is in the report).

- **Umut Ağrıman:** Gaussian Naive Bayes and Isolation Forest models with hyperparameter tuning
  (`src/models/umut.py`, `results/tuning/`), and the cost / threshold analysis
  (`notebooks/umut_cost_threshold.ipynb`, `report/figures/umut_*.png`, `results/umut_thresholds.csv`).
- **Yunus Emre Tanrıverdi:** shared infrastructure (data download and sampling, stratified
  split and CV folds, leakage-free preprocessing and imbalance pipeline, evaluation and OOF
  export, model registry and `run_all.py`, tuning helper `src/tune.py`, baseline), Logistic
  Regression with hyperparameter tuning (`src/models/yunus.py`,
  `report/notes_logistic_regression.md`).
- **Mehmet Kağıtlı:** Decision Tree with the four imbalance variants and hyperparameter tuning of
  `criterion`, `max_depth` and `min_samples_leaf` (`src/models/mehmet.py`,
  `results/tuning/DecisionTree_mehmet_*.csv`, `report/notes_decision_tree.md`).

## Dataset

| | |
|---|---|
| Name | Credit Card Fraud Detection (Machine Learning Group, ULB) |
| Source | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| kagglehub id | `mlg-ulb/creditcardfraud` (dataset version 3) |
| Downloaded on | 2026-11-26 |
| Size | 284,807 transactions, 492 frauds (0.172%), 31 columns, ~144 MB |
| License | See [References and data license](#references-and-data-license) |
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

`run_all.py` prints the metrics of every model/variant and the total run time.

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
├── notebooks/              # exploration and analysis notebooks
├── report/                 # final report and figures
├── results/
│   ├── cv_results.csv      # CV metrics, one row per model + variant (committed)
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
│       ├── mehmet.py       # Decision Tree
│       └── umut.py         # Gaussian Naive Bayes, Isolation Forest
├── run_all.py              # discovers src/models/* and runs CV for every spec
├── requirements.txt        # pinned package versions
├── JOURNAL.md              # weekly group log
└── README.md
```

## References and data license

TODO: dataset license and the suggested citation, both taken from the Kaggle page
(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
