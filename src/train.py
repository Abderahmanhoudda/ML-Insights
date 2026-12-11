"""Train, evaluate and persist all ML Insights artifacts.

Run: .venv/bin/python src/train.py
Every result written by this script is computed from the real dataset.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib

from . import config
from .data import clean_data, dataset_overview, feature_lists, load_raw_data
from .evaluation import compare_models, evaluate_model, majority_baseline_accuracy
from .models import select_best, train_models
from .preprocessing import split_data
from .visualization import (
    compute_feature_importance,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_numeric_distributions,
    plot_roc_curve,
    plot_target_distribution,
)


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialise {type(value)}")


def main(data_path: str | None = None) -> dict:
    raw = load_raw_data(data_path)
    frame, cleaning_report = clean_data(raw)
    overview = dataset_overview(frame)

    numeric_features, categorical_features = feature_lists(frame)

    X = frame[numeric_features + categorical_features]
    y = frame[config.TARGET]
    X_train, X_test, y_train, y_test = split_data(X, y)

    models = train_models(X_train, y_train, numeric_features, categorical_features)
    results = {name: evaluate_model(model, X_test, y_test) for name, model in models.items()}
    comparison = compare_models(results)
    best_name = select_best(results)
    best_model = models[best_name]
    best_result = results[best_name]

    importances = compute_feature_importance(best_model, X_test, y_test)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, config.MODEL_PATH)
    comparison.to_csv(config.METRICS_PATH)

    plot_target_distribution(y, config.FIGURE_DIR / "target_distribution.png")
    plot_numeric_distributions(X, config.FIGURE_DIR / "numeric_distributions.png")
    plot_model_comparison(comparison, config.FIGURE_DIR / "model_comparison.png")
    plot_confusion_matrix(
        best_result["confusion_matrix"], config.FIGURE_DIR / "confusion_matrix.png"
    )
    plot_roc_curve(best_result["roc_curve"], config.FIGURE_DIR / "roc_curve.png")
    plot_feature_importance(importances, config.FIGURE_DIR / "feature_importance.png")

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "UCI Bank Marketing (bank-full.csv)",
        "source": "https://archive.ics.uci.edu/dataset/222/bank+marketing",
        "license": "CC BY 4.0",
        "target": config.TARGET,
        "positive_label": config.POSITIVE_LABEL,
        "random_state": config.RANDOM_STATE,
        "test_size": config.TEST_SIZE,
        "dropped_leakage_columns": config.LEAKAGE_COLUMNS,
        "best_model": best_name,
        "selection_metric": "roc_auc",
        "feature_order": numeric_features + categorical_features,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    dashboard_data = {
        "generated_at": metadata["trained_at"],
        "overview": overview,
        "cleaning": cleaning_report,
        "baseline_accuracy": majority_baseline_accuracy(y),
        "model_comparison": [
            {
                "model": name,
                **{key: float(value) for key, value in row.items()},
            }
            for name, row in comparison.iterrows()
        ],
        "best_model": best_name,
        "best_metrics": best_result["metrics"],
        "confusion_matrix": best_result["confusion_matrix"],
        "roc_curve": best_result["roc_curve"],
        "feature_importance": importances,
        "metadata": metadata,
        "limitations": [
            "Accuracy is misleading: the positive class is a minority.",
            "duration was excluded because it is only known after a call ends.",
            "Predictions are associations learned from historical data, not causal effects.",
            "The model may reflect biases present in the historical dataset.",
            "No model is validated for real financial decision-making.",
        ],
    }
    config.DASHBOARD_DATA_PATH.write_text(
        json.dumps(dashboard_data, indent=2, default=_json_default), encoding="utf-8"
    )

    print(f"Rows: {overview['rows']} | positive rate: {overview['target_rate']:.3f}")
    print(f"Baseline accuracy: {dashboard_data['baseline_accuracy']:.3f}")
    print(comparison.to_string(float_format=lambda value: f"{value:.3f}"))
    print(f"Best model: {best_name} (ROC-AUC {best_result['metrics']['roc_auc']:.3f})")
    print(f"Artifacts written to {config.MODEL_DIR} and {config.REPORT_DIR}")
    return dashboard_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ML Insights models")
    parser.add_argument("--data", help="Optional path to the raw CSV")
    arguments = parser.parse_args()
    main(arguments.data)
