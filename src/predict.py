"""Prediction helpers shared by tests and the Streamlit dashboard."""

from __future__ import annotations

import json
import math
import pandas as pd
import joblib

from . import config


def load_artifacts():
    """Load the saved model, metadata and computed dashboard data."""
    if not config.MODEL_PATH.exists() or not config.DASHBOARD_DATA_PATH.exists():
        raise FileNotFoundError(
            "Artifacts not found. Run `.venv/bin/python -m src.train` first."
        )
    model = joblib.load(config.MODEL_PATH)
    metadata = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    dashboard_data = json.loads(config.DASHBOARD_DATA_PATH.read_text(encoding="utf-8"))
    return model, metadata, dashboard_data


def validate_payload(values: dict, metadata: dict, dashboard_data: dict) -> dict:
    """Validate a single prediction input against the training schema."""
    overview = dashboard_data["overview"]
    numeric = metadata["numeric_features"]
    categorical = metadata["categorical_features"]
    required = set(numeric + categorical)

    missing = required - set(values)
    extra = set(values) - required
    if missing or extra:
        raise ValueError(
            f"Invalid fields. Missing: {sorted(missing)}; unexpected: {sorted(extra)}"
        )

    cleaned: dict = {}
    for column in numeric:
        try:
            number = float(values[column])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{column} must be numeric") from exc
        if not math.isfinite(number):
            raise ValueError(f"{column} must be finite")
        lower, upper = overview["numeric_ranges"][column]
        if number < lower or number > upper:
            raise ValueError(f"{column} must be between {lower} and {upper}")
        cleaned[column] = number

    for column in categorical:
        level = str(values[column])
        allowed = overview["categorical_levels"][column]
        if level not in allowed:
            raise ValueError(f"{column} must be one of: {', '.join(allowed)}")
        cleaned[column] = level

    return cleaned


def predict_single(values: dict) -> dict:
    """Return a probability and label for one validated client record."""
    model, metadata, dashboard_data = load_artifacts()
    cleaned = validate_payload(values, metadata, dashboard_data)
    row = pd.DataFrame([cleaned])[metadata["feature_order"]]
    probability = float(model.predict_proba(row)[0, 1])
    return {
        "probability": probability,
        "label": "yes" if probability >= 0.5 else "no",
        "model": metadata["best_model"],
        "warning": "Historical associations only — not a causal or financial decision.",
    }
