"""Logistic Regression models (Yunus).

Do not set random_state yourself: build_pipeline() fills it with SEED.
"""

from sklearn.linear_model import LogisticRegression

from src.models import ModelSpec

SPECS = [
    ModelSpec(
        name="LogisticRegression",
        model=LogisticRegression(max_iter=1000, solver="liblinear"),
        variants=["none", "class_weight", "smote", "undersample"],
        save_oof=False,
    ),
    # Tuned with "python -m src.tune yunus" (GRIDS below); parameters are fixed here so
    # run_all.py does not re-tune. The best parameters differ per variant, so each tuned
    # variant has its own spec. Their CV scores are slightly optimistic (selected on the
    # same folds).
    ModelSpec(
        name="LogisticRegression_tuned_none",  # results/tuning/LogisticRegression_none.csv
        model=LogisticRegression(max_iter=1000, solver="liblinear", C=0.1, penalty="l1"),
        variants=["none"],
        save_oof=False,
    ),
    ModelSpec(
        name="LogisticRegression_tuned_class_weight",  # results/tuning/LogisticRegression_class_weight.csv
        model=LogisticRegression(max_iter=1000, solver="liblinear", C=0.01, penalty="l2"),
        variants=["class_weight"],
        save_oof=False,
    ),
]

# Tuning grids for the 2 variants with the best default PR-AUC (python -m src.tune yunus).
# Results: results/tuning/LogisticRegression_<variant>.csv
_LR_GRID = {"C": [0.001, 0.01, 0.1, 1, 10], "penalty": ["l1", "l2"]}
GRIDS = {
    "LogisticRegression": {
        "none": _LR_GRID,
        # C=10 removed: with class_weight="balanced", liblinear converged extremely slowly
        # (the full grid did not finish in >10 min, vs ~1 min for "none").
        "class_weight": {"C": [0.001, 0.01, 0.1, 1], "penalty": ["l1", "l2"]},
    },
}
