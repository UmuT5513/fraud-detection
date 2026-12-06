"""Ablation study for the Gradient Boosting model (Betul).

Question: which step of the pipeline actually matters for HistGradientBoosting?
Starting from the full pipeline (RobustScaler on Time/Amount -> [SMOTE] -> model), one step
is removed at a time and the model is cross-validated again on the shared folds
(same SEED, same 5 folds, same metrics as run_all.py). The test set is not used.

Run from the repository root (takes about 1-2 minutes):
    python notebooks/betul_ablation.py

Output: results/betul_ablation.csv (one row per experiment, PR-AUC etc. as mean and std).
It does not touch results/cv_results.csv.
"""

import sys
from pathlib import Path

# Make "src" importable when the script is run as "python notebooks/betul_ablation.py".
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from imblearn.over_sampling import SMOTE  # noqa: E402
from imblearn.pipeline import Pipeline  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.model_selection import cross_validate  # noqa: E402
from sklearn.preprocessing import RobustScaler  # noqa: E402

from src.config import N_JOBS, RESULTS_DIR, SCALE_COLS, SEED  # noqa: E402
from src.data import get_cv, get_train_test, load_data  # noqa: E402
from src.evaluate import SCORING  # noqa: E402

OUT_PATH = RESULTS_DIR / "betul_ablation.csv"


def make_pipeline(model, scale=True, smote=False, drop=()):
    """Same steps as src/pipeline.py, but each step can be switched off.

    scale=False -> Time and Amount are left unscaled
    smote=False -> no oversampling
    drop        -> columns removed before the model (feature ablation)
    """
    transformers = []
    scale_cols = [c for c in SCALE_COLS if c not in drop]
    if scale_cols:
        # Without scaling the columns are passed through in the SAME position, so only the
        # scaling changes (a different column order alone can change tree results).
        transformers.append(("robust", RobustScaler() if scale else "passthrough", scale_cols))
    if drop:
        transformers.append(("drop", "drop", list(drop)))
    steps = [("preprocess", ColumnTransformer(transformers, remainder="passthrough"))]
    if smote:
        steps.append(("sampler", SMOTE(random_state=SEED)))
    steps.append(("model", model))
    return Pipeline(steps)


def hgb(**kwargs):
    return HistGradientBoostingClassifier(random_state=SEED, **kwargs)


# (model, experiment, pipeline). The first row is the full pipeline.
EXPERIMENTS = [
    ("HistGradientBoosting", "full (scaler + SMOTE)", make_pipeline(hgb(), smote=True)),
    ("HistGradientBoosting", "without scaler", make_pipeline(hgb(), scale=False, smote=True)),
    ("HistGradientBoosting", "without SMOTE", make_pipeline(hgb())),
    # Hypothesis for the unstable "without SMOTE" result: HGB turns on early stopping
    # automatically for more than 10,000 rows and keeps 10% of the fold for it, which holds
    # only about 6 frauds. Switching early stopping off tests this.
    ("HistGradientBoosting", "without SMOTE, early_stopping=False",
     make_pipeline(hgb(early_stopping=False))),
    ("HistGradientBoosting", "without Time feature", make_pipeline(hgb(), smote=True, drop=["Time"])),
    ("HistGradientBoosting", "without Amount feature", make_pipeline(hgb(), smote=True, drop=["Amount"])),
    # class_weight instead of SMOTE, also without early stopping.
    ("HistGradientBoosting", "class_weight instead of SMOTE",
     make_pipeline(hgb(class_weight="balanced"))),
    ("HistGradientBoosting", "class_weight, early_stopping=False",
     make_pipeline(hgb(class_weight="balanced", early_stopping=False))),
]


def main():
    X_train, _, y_train, _ = get_train_test(load_data())  # test set stays unused
    rows = []
    for i, (model_name, experiment, pipe) in enumerate(EXPERIMENTS, start=1):
        cv = cross_validate(pipe, X_train, y_train, cv=get_cv(), scoring=SCORING,
                            n_jobs=N_JOBS, error_score="raise")
        row = {"model": model_name, "experiment": experiment}
        for metric in SCORING:
            row[f"{metric}_mean"] = round(float(cv[f"test_{metric}"].mean()), 4)
            row[f"{metric}_std"] = round(float(cv[f"test_{metric}"].std()), 4)
        rows.append(row)
        print(f"[{i}/{len(EXPERIMENTS)}] {model_name:<22} {experiment:<38} "
              f"PR-AUC {row['average_precision_mean']:.4f} +/- {row['average_precision_std']:.4f}")

    table = pd.DataFrame(rows)
    # Change against the full pipeline of the same model (negative = the step helped).
    full = table.groupby("model")["average_precision_mean"].transform("first")
    table["pr_auc_change"] = (table["average_precision_mean"] - full).round(4)
    table.to_csv(OUT_PATH, index=False)
    print(f"\nSaved -> {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
