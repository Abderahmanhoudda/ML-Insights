"""Model definitions and training helpers."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from . import config
from .preprocessing import make_pipeline


def candidate_models() -> dict:
    """Three interpretable classifiers with fixed seeds and balanced weights."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
    }


def train_models(X_train, y_train, numeric_features, categorical_features) -> dict:
    """Fit each candidate inside its own leakage-safe pipeline."""
    trained = {}
    for name, estimator in candidate_models().items():
        pipeline = make_pipeline(estimator, numeric_features, categorical_features)
        pipeline.fit(X_train, y_train)
        trained[name] = pipeline
    return trained


def select_best(results: dict) -> str:
    """Select by ROC-AUC, which is more informative than accuracy here."""
    return max(results, key=lambda name: results[name]["metrics"]["roc_auc"])
