"""Tree-based models (Betul): Decision Tree, Random Forest, Gradient Boosting.

DecisionTree
    A single CART tree. Easy to interpret, but a fully grown tree overfits the few frauds
    (only 74 in the train set), so max_depth / min_samples_leaf are tuned.

RandomForest
    Many decorrelated trees on bootstrap samples; averaging reduces the variance of a
    single tree. Supports class_weight, so all 4 imbalance variants are used.

HistGradientBoosting
    scikit-learn's histogram-based gradient boosting (LightGBM-style). Chosen instead of
    GradientBoostingClassifier because it is much faster on 40k rows (and ~80k with SMOTE)
    and it supports class_weight, so all 4 imbalance variants can be compared.

Do not set random_state yourself: build_pipeline() fills it with SEED.
"""

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from src.models import ModelSpec

ALL_VARIANTS = ["none", "class_weight", "smote", "undersample"]

SPECS = [
    ModelSpec(
        name="DecisionTree",
        model=DecisionTreeClassifier(),
        variants=ALL_VARIANTS,
    ),
    ModelSpec(
        name="RandomForest",
        # n_jobs not set: the CV folds already run in parallel (N_JOBS=-1 in config.py),
        # a second level of parallelism only oversubscribes the CPU and slows things down.
        model=RandomForestClassifier(n_estimators=100),
        variants=ALL_VARIANTS,
    ),
    ModelSpec(
        name="HistGradientBoosting",
        model=HistGradientBoostingClassifier(),
        variants=ALL_VARIANTS,
    ),
]

# Grids for python -m src.tune betul (PR-AUC on the shared CV folds).
# Only the best default variant of each model is tuned (default CV PR-AUC in brackets):
#   DecisionTree [class_weight] 0.513, RandomForest [none] 0.801,
#   HistGradientBoosting [smote] 0.808.
GRIDS = {
    "DecisionTree": {
        "class_weight": {
            "max_depth": [3, 5, 8, 12, None],
            "min_samples_leaf": [1, 5, 20, 50],
            "criterion": ["gini", "entropy"],
        },
    },
    "RandomForest": {
        "none": {
            "n_estimators": [100, 300],
            "max_depth": [None, 10, 20],
            "min_samples_leaf": [1, 3],
        },
    },
    "HistGradientBoosting": {
        "smote": {
            "learning_rate": [0.03, 0.1, 0.3],
            "max_iter": [100, 300],
            "max_leaf_nodes": [15, 31],
            "l2_regularization": [0.0, 1.0],
        },
    },
}
