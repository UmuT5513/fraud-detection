"""Baseline models every real model must beat.

DummyClassifier(strategy="prior") always predicts the training fraud rate, so its
PR-AUC equals the fraud rate (~0.0019) and its ROC-AUC is 0.5.

Template for your own file (src/models/<your_name>.py):

    from sklearn.linear_model import LogisticRegression
    from src.models import ModelSpec

    SPECS = [
        ModelSpec("LogisticRegression", LogisticRegression(max_iter=1000),
                  ["none", "class_weight", "smote", "undersample"], save_oof=True),
    ]

Do not set random_state yourself: build_pipeline() fills it with SEED.
"""

from sklearn.dummy import DummyClassifier

from src.models import ModelSpec

SPECS = [
    ModelSpec("DummyClassifier", DummyClassifier(strategy="prior"), ["none"]),
]
