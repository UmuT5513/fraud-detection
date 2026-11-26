"""Shared cross-validation evaluation and out-of-fold (OOF) prediction export.

evaluate()             -> one summary row per (model, variant) in results/cv_results.csv
save_oof_predictions() -> results/oof/<model>_<variant>.csv for threshold / cost analysis

Both use exactly the same folds from get_cv(), so results are comparable across models.
"""

import re

import pandas as pd
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import cross_val_predict, cross_validate

from src.config import CV_RESULTS_PATH, N_JOBS, OOF_DIR, SEED
from src.data import get_cv

# zero_division=0 avoids warnings/NaN for models that never predict fraud (e.g. Dummy).
SCORING = {
    "average_precision": "average_precision",  # PR-AUC, the main metric for this project
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
}
KEY_COLS = ["model", "variant"]


def _upsert_row(row: dict) -> pd.DataFrame:
    """Add a row to the results CSV, replacing any existing row with the same model+variant."""
    new = pd.DataFrame([row])
    if CV_RESULTS_PATH.is_file():
        old = pd.read_csv(CV_RESULTS_PATH)
        same = (old["model"] == row["model"]) & (old["variant"] == row["variant"])
        new = pd.concat([old[~same], new], ignore_index=True)
    # Sorted output keeps the file order stable, so git diffs stay small.
    new = new.sort_values(KEY_COLS).reset_index(drop=True)
    CV_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(CV_RESULTS_PATH, index=False)
    return new


def evaluate(pipeline, model_name: str, variant: str, X_train, y_train) -> dict:
    """Cross-validate a pipeline on the shared folds and store mean/std of each metric."""
    cv = cross_validate(
        pipeline, X_train, y_train,
        cv=get_cv(), scoring=SCORING, n_jobs=N_JOBS, error_score="raise",
    )

    row = {
        "model": model_name,
        "variant": variant,
        "seed": SEED,
        "n_train": len(y_train),
        "n_fraud_train": int(y_train.sum()),
    }
    for metric in SCORING:
        scores = cv[f"test_{metric}"]
        row[f"{metric}_mean"] = round(float(scores.mean()), 6)
        row[f"{metric}_std"] = round(float(scores.std()), 6)
    row["fit_time_mean"] = round(float(cv["fit_time"].mean()), 3)
    row["fit_time_total"] = round(float(cv["fit_time"].sum()), 3)

    _upsert_row(row)

    print(f"{model_name} [{variant}]  (fit time total {row['fit_time_total']:.1f}s)")
    for metric in SCORING:
        print(f"  {metric:<18} {row[f'{metric}_mean']:.4f} +/- {row[f'{metric}_std']:.4f}")
    return row


def _safe_name(text: str) -> str:
    """Make a string safe to use in a file name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def save_oof_predictions(pipeline, model_name: str, variant: str, X_train, y_train) -> pd.DataFrame:
    """Save out-of-fold fraud scores for every training row (same folds as evaluate()).

    Uses predict_proba when available; otherwise falls back to decision_function
    (then y_proba is an unbounded score, which is still fine for PR curves and ranking).
    """
    if hasattr(pipeline, "predict_proba"):
        method = "predict_proba"
    elif hasattr(pipeline, "decision_function"):
        method = "decision_function"
        print(f"  NOTE: {model_name} has no predict_proba; y_proba holds decision_function scores.")
    else:
        raise ValueError(f"{model_name} supports neither predict_proba nor decision_function.")

    scores = cross_val_predict(pipeline, X_train, y_train, cv=get_cv(), method=method, n_jobs=N_JOBS)
    if method == "predict_proba":
        scores = scores[:, 1]  # probability of class 1 (fraud)

    oof = pd.DataFrame({
        "index": X_train.index,         # original row index in creditcard.csv
        "y_true": y_train.to_numpy(),
        "y_proba": scores,
        "Amount": X_train["Amount"].to_numpy(),  # raw (unscaled) amount for cost analysis
    })

    OOF_DIR.mkdir(parents=True, exist_ok=True)
    path = OOF_DIR / f"{_safe_name(model_name)}_{_safe_name(variant)}.csv"
    oof.to_csv(path, index=False)
    print(f"  OOF predictions ({method}) saved to {path.relative_to(OOF_DIR.parent.parent)}")
    return oof
