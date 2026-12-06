"""Random Forest and Gradient Boosting models (omer).

Moved from notebooks/omer.ipynb into the shared pipeline, so they are evaluated on the same
folds and with the same metrics as every other model.

RandomForestClassifier
    Bagging of decision trees: every tree is trained on a bootstrap sample with a random
    subset of features at each split; the forest averages the trees, which lowers variance.
    Trees do not need scaling, so the RobustScaler on Time/Amount does not change the splits.

GradientBoostingClassifier
    Classic (non-histogram) gradient boosting: shallow trees are added one after another,
    each fitted to the errors of the previous ones. It has no class_weight parameter, so the
    "class_weight" variant cannot be used. HistGradientBoosting is in src/models/betul.py.

Tuning in the notebook (GridSearchCV, scored on F1, not PR-AUC):
    RF best: n_estimators=100, max_depth=None, min_samples_split=5 (CV F1 0.829)
    GB best: n_estimators=200, max_depth=7, learning_rate=0.2 (CV F1 0.788)
    The tuned GB is not added here: with SMOTE (~64k rows) it takes several minutes per fold.

Do not set random_state yourself: build_pipeline() fills it with SEED.
"""

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

from src.models import ModelSpec

SPECS = [
    ModelSpec(
        name="RandomForest",
        model=RandomForestClassifier(n_estimators=100),
        variants=["none", "class_weight", "smote", "undersample"],
    ),
    # Best parameters from the notebook grid search (scored on F1), fixed here.
    ModelSpec(
        name="RandomForest_tuned_smote",
        model=RandomForestClassifier(n_estimators=100, min_samples_split=5),
        variants=["smote"],
    ),
    ModelSpec(
        name="GradientBoosting",
        model=GradientBoostingClassifier(n_estimators=100),
        variants=["none", "smote", "undersample"],
    ),
]