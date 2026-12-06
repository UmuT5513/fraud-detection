"""Gradient Boosting model (Betul): HistGradientBoostingClassifier.

Gradient boosting builds shallow trees one after another; every new tree is fitted to the
errors (loss gradients) of the trees before it, and the predictions of all trees are added up.

HistGradientBoostingClassifier is scikit-learn's histogram-based implementation (LightGBM-style):
every feature is binned into at most 255 bins before training, which makes it much faster than
GradientBoostingClassifier on 40k rows (~80k with SMOTE). It also supports class_weight, so all
4 imbalance variants of the shared pipeline can be compared.

Do not set random_state yourself: build_pipeline() fills it with SEED.
"""

from sklearn.ensemble import HistGradientBoostingClassifier

from src.models import ModelSpec

SPECS = [
    ModelSpec(
        name="HistGradientBoosting",
        model=HistGradientBoostingClassifier(),
        variants=["none", "class_weight", "smote", "undersample"],
    ),
    # Best parameters from "python -m src.tune betul" (results/tuning/HistGradientBoosting_smote.csv),
    # written here as fixed values so run_all.py does not re-tune. Its CV score is slightly
    # optimistic (selected on the same folds).
    ModelSpec(
        name="HistGradientBoosting_tuned_smote",
        model=HistGradientBoostingClassifier(
            learning_rate=0.3, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0,
        ),
        variants=["smote"],
    ),
]

# Grid for python -m src.tune betul (PR-AUC on the shared CV folds).
# Only smote, the variant with the best default PR-AUC (0.808), is tuned.
GRIDS = {
    "HistGradientBoosting": {
        "smote": {
            "learning_rate": [0.03, 0.1, 0.3],
            "max_iter": [100, 300],
            "max_leaf_nodes": [15, 31],
            "l2_regularization": [0.0, 1.0],
        },
    },
}
