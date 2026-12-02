"""Shared preprocessing + imbalance-handling pipeline.

build_pipeline(model, variant) wraps any scikit-learn classifier as:
    preprocess (RobustScaler on Time/Amount) -> [optional sampler] -> model

Scaler and sampler live INSIDE the pipeline, so during cross-validation they are
fit only on the training part of each fold (no data leakage). Samplers are applied
only during fit, never when predicting on validation/test data.
"""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler

from src.config import SCALE_COLS, SEED

VARIANTS = ("none", "class_weight", "smote", "undersample")


def build_preprocessor() -> ColumnTransformer:
    """RobustScaler on Time and Amount; all other columns (V1-V28) pass through unchanged."""
    return ColumnTransformer(
        transformers=[("robust", RobustScaler(), SCALE_COLS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def _set_seed(model):
    """Set every unset random_state (also in nested estimators) to SEED."""
    seed_params = {
        name: SEED
        for name, value in model.get_params(deep=True).items()
        if name.endswith("random_state") and value is None
    }
    return model.set_params(**seed_params)


def build_pipeline(model, variant: str) -> Pipeline:
    """Return an imblearn Pipeline for the given model and imbalance variant.

    variant:
        "none"         - no imbalance handling
        "class_weight" - sets model's class_weight="balanced" (error if unsupported)
        "smote"        - SMOTE oversampling of the training folds
        "undersample"  - random undersampling of the majority class
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Choose one of {VARIANTS}.")

    # Work on an unfitted copy so the caller's model object is never modified.
    model = _set_seed(clone(model))

    if variant == "class_weight":
        if "class_weight" not in model.get_params():
            raise ValueError(
                f"{type(model).__name__} has no 'class_weight' parameter, so the "
                f"'class_weight' variant cannot be used. Use 'smote' or 'undersample' instead."
            )
        model.set_params(class_weight="balanced")

    steps = [("preprocess", build_preprocessor())]
    if variant == "smote":
        steps.append(("sampler", SMOTE(random_state=SEED)))
    elif variant == "undersample":
        steps.append(("sampler", RandomUnderSampler(random_state=SEED)))
    steps.append(("model", model))

    return Pipeline(steps)
