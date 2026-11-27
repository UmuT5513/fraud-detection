"""Naive Bayes and Isolation Forest models (umut).

GaussianNB
    A simple probabilistic baseline: it assumes the features are independent and normally
    distributed within each class. V1-V28 are PCA components, so they are uncorrelated
    overall, which partly fits the independence assumption.
    GaussianNB has no class_weight parameter, so the "class_weight" variant cannot be used.
    Its stand-in is the "GaussianNB_equal_priors" spec: priors=[0.5, 0.5] has the same
    effect as balanced class weights on the decision (both classes count equally).

IsolationForest
    An unsupervised anomaly detector: frauds are expected to be rare and different, so
    random trees isolate them in fewer splits. IsolationForest is not a classifier
    (predict returns -1/1 and there is no predict_proba), so IsolationForestClassifier
    below wraps it for the shared pipeline and metrics:
      - predict_proba[:, 1] = anomaly score s in (0, 1] from the original paper
        (Liu et al. 2008), i.e. -score_samples(X). Higher = more anomalous. It is a
        ranking score, not a calibrated probability.
      - predict = 1 (fraud) if the sample is an outlier according to `contamination`.
    `contamination` only moves the predict() threshold; it does not change the ranking,
    so it has no effect on PR-AUC / ROC-AUC (only on recall, precision, F1). That is why
    it is not tuned on PR-AUC; the threshold is chosen in the cost / threshold analysis
    on the OOF predictions instead.
    `train_on="normal"` fits the forest only on the normal transactions of the training
    fold (semi-supervised novelty detection). The default "all" ignores the labels.
    The "class_weight" variant is not used: an unsupervised model has no class weights.

Do not set random_state: build_pipeline() fills it with SEED.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import IsolationForest
from sklearn.naive_bayes import GaussianNB
from sklearn.utils.validation import check_is_fitted

from src.models import ModelSpec


class IsolationForestClassifier(ClassifierMixin, BaseEstimator):
    """IsolationForest with a classifier interface (classes 0 = normal, 1 = fraud)."""

    def __init__(self, n_estimators=100, max_samples="auto", max_features=1.0,
                 contamination="auto", train_on="all", random_state=None):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.contamination = contamination
        self.train_on = train_on
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if self.train_on not in ("all", "normal"):
            raise ValueError(f"train_on must be 'all' or 'normal', got {self.train_on!r}.")
        self.classes_ = np.array([0, 1])
        X_fit = X[y == 0] if self.train_on == "normal" else X
        self.forest_ = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            max_features=self.max_features,
            contamination=self.contamination,
            random_state=self.random_state,
        ).fit(X_fit)
        return self

    def _anomaly_score(self, X):
        check_is_fitted(self, "forest_")
        return -self.forest_.score_samples(np.asarray(X))  # in (0, 1], higher = more anomalous

    def predict_proba(self, X):
        s = self._anomaly_score(X)
        return np.column_stack([1 - s, s])

    def decision_function(self, X):
        # Positive = outlier (fraud), so the sign matches the classifier convention.
        return -self.forest_.decision_function(np.asarray(X))

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


SPECS = [
    # --- Gaussian Naive Bayes -------------------------------------------------------------
    ModelSpec("GaussianNB", GaussianNB(), ["none", "smote", "undersample"], save_oof=True),
    # Stand-in for the "class_weight" variant (GaussianNB has no class_weight parameter).
    ModelSpec("GaussianNB_equal_priors", GaussianNB(priors=[0.5, 0.5]), ["none"], save_oof=True),

    # --- Isolation Forest -----------------------------------------------------------------
    ModelSpec("IsolationForest", IsolationForestClassifier(),
              ["none", "smote", "undersample"], save_oof=True),
    ModelSpec("IsolationForest_normal_only", IsolationForestClassifier(train_on="normal"),
              ["none"], save_oof=True),

    # --- Tuned (best parameters from python -m src.tune umut, written as fixed values) ----
    # var_smoothing=100 was best for every variant. The PR-AUC curve is flat from 10 to 100
    # (within the std). Amount has the largest variance (~11.5 after scaling), so ~1150 is
    # added to every variance: the per-class variances become almost equal and GaussianNB
    # behaves like a nearest-class-mean classifier. The raw per-class variance estimates
    # (heavy-tailed features, only ~60 frauds per fold) hurt the ranking.
    ModelSpec("GaussianNB_tuned", GaussianNB(var_smoothing=100.0),
              ["none", "smote", "undersample"], save_oof=True),
    ModelSpec("GaussianNB_equal_priors_tuned", GaussianNB(priors=[0.5, 0.5], var_smoothing=100.0),
              ["none"], save_oof=True),
    ModelSpec("IsolationForest_tuned",
              IsolationForestClassifier(n_estimators=300, max_samples=8192, max_features=0.5),
              ["none"], save_oof=True),
    ModelSpec("IsolationForest_normal_only_tuned",
              IsolationForestClassifier(n_estimators=300, max_samples=1.0, max_features=1.0,
                                        train_on="normal"),
              ["none"], save_oof=True),
]

# Grids for python -m src.tune umut (PR-AUC on the shared CV folds).
_NB_GRID = {"var_smoothing": [1e-9, 1e-5, 1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]}
# contamination is not tuned: it does not change the score ranking (see module docstring).
_IF_GRID = {
    "n_estimators": [100, 300],
    "max_samples": ["auto", 1024, 4096, 8192, 16384, 1.0],
    "max_features": [0.5, 1.0],
}
GRIDS = {
    "GaussianNB": {"none": _NB_GRID, "smote": _NB_GRID, "undersample": _NB_GRID},
    "GaussianNB_equal_priors": {"none": _NB_GRID},
    "IsolationForest": {"none": _IF_GRID},
    "IsolationForest_normal_only": {"none": _IF_GRID},
}
