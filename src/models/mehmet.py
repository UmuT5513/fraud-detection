"""Decision Tree models (mehmet).

DecisionTreeClassifier
    A single CART tree. It splits the data with simple if/else rules on one feature at a
    time, so the result is easy to read and explain. Trees do not need feature scaling;
    the shared RobustScaler on Time/Amount does not change the splits.

    Why the default tree is expected to be weak on PR-AUC:
      - With no depth limit, the tree grows until almost every leaf is pure, so it overfits
        the ~60 frauds of each training fold.
      - predict_proba of a tree is the fraud rate inside the leaf. In a fully grown tree the
        leaves are pure, so the scores are almost only 0 or 1. PR-AUC needs a ranking of the
        transactions; with only two score values the ranking is very coarse.
    Limiting the tree (max_depth, min_samples_leaf) makes leaves larger, gives more
    distinct probability values and reduces overfitting. These are tuned in GRIDS below.

    Imbalance handling:
      - "class_weight": class_weight="balanced" makes one fraud count as much as ~540
        normal transactions in the split criterion (gini / entropy).
      - "smote" / "undersample": change the training data instead of the criterion.

Do not set random_state yourself: build_pipeline() fills it with SEED.
"""

from sklearn.tree import DecisionTreeClassifier

from src.models import ModelSpec

SPECS = [
    # Default, fully grown tree, with all four imbalance variants.
    # Named "DecisionTree_mehmet" because src/models/betul.py already has a "DecisionTree" spec
    # (spec names must be unique across the team).
    ModelSpec(
        name="DecisionTree_mehmet",
        model=DecisionTreeClassifier(),
        variants=["none", "class_weight", "smote", "undersample"],
        save_oof=False,
    ),
    # Tuned with "python -m src.tune mehmet" (GRIDS below); parameters are fixed here so
    # run_all.py does not re-tune. The best parameters differ per variant, so each tuned
    # variant has its own spec. Their CV scores are slightly optimistic (selected on the
    # same folds).
    ModelSpec(
        name="DecisionTree_mehmet_tuned_none",  # results/tuning/DecisionTree_mehmet_none.csv
        model=DecisionTreeClassifier(criterion="entropy", max_depth=5, min_samples_leaf=5),
        variants=["none"],
        save_oof=False,
    ),
    ModelSpec(
        name="DecisionTree_mehmet_tuned_class_weight",  # results/tuning/DecisionTree_mehmet_class_weight.csv
        model=DecisionTreeClassifier(criterion="entropy", max_depth=8, min_samples_leaf=5),
        variants=["class_weight"],
        save_oof=False,
    ),
    ModelSpec(
        name="DecisionTree_mehmet_tuned_smote",  # results/tuning/DecisionTree_mehmet_smote.csv
        model=DecisionTreeClassifier(criterion="entropy", max_depth=5, min_samples_leaf=200),
        variants=["smote"],
        save_oof=False,
    ),
]

# Grids for python -m src.tune mehmet (PR-AUC on the shared CV folds).
# 2 x 5 x 4 = 40 combinations x 5 folds = 200 fits per variant. A single tree on ~32k rows
# fits in about a second, so this stays well inside the time budget.
# undersample is not tuned: only ~120 training rows remain per fold, so the scores are too noisy.
_DT_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [3, 5, 8, 12, None],
    "min_samples_leaf": [1, 5, 20, 50],
}
# smote: in the first run the best min_samples_leaf (50) was the largest value in the grid,
# so the optimum may lie beyond it. SMOTE doubles the training rows (~64k), so larger leaves
# are reasonable. 2 x 5 x 6 = 60 combinations.
_DT_GRID_SMOTE = {**_DT_GRID, "min_samples_leaf": [1, 5, 20, 50, 100, 200]}
GRIDS = {
    "DecisionTree_mehmet": {
        "none": _DT_GRID,
        "class_weight": _DT_GRID,
        "smote": _DT_GRID_SMOTE,
    },
}
