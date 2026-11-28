"""Evaluation metrics for binary classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_model(model, X_test, y_test) -> dict:
    """Compute metrics and the data needed for charts."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }
    matrix = confusion_matrix(y_test, predictions)
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    return {
        "metrics": metrics,
        "confusion_matrix": matrix.tolist(),
        "roc_curve": {
            "fpr": fpr[:: max(1, len(fpr) // 300)].tolist(),
            "tpr": tpr[:: max(1, len(tpr) // 300)].tolist(),
        },
        "predictions": predictions.tolist(),
        "probabilities": probabilities.tolist(),
    }


def compare_models(results: dict) -> pd.DataFrame:
    """Return a sorted model comparison table."""
    rows = [
        {"model": name, **result["metrics"]}
        for name, result in results.items()
    ]
    frame = pd.DataFrame(rows).set_index("model")
    return frame.sort_values("roc_auc", ascending=False)


METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def comparison_format_map() -> dict[str, str]:
    """Format only numeric metric columns, never the model-name column."""
    return {column: "{:.3f}" for column in METRIC_COLUMNS}


def majority_baseline_accuracy(y) -> float:
    """Accuracy from always predicting the majority class."""
    return float(max(np.mean(y == 0), np.mean(y == 1)))
