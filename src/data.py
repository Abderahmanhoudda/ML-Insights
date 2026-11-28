"""Data loading, validation and honest dataset summaries."""

from __future__ import annotations

import pandas as pd

from . import config


def _jsonable(value):
    """Convert numpy/pandas scalars into JSON-safe Python values."""
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
    except ImportError:
        pass
    if pd.isna(value):
        return None
    return value


def load_raw_data(path: str | None = None) -> pd.DataFrame:
    csv_path = config.DATA_PATH if path is None else path
    frame = pd.read_csv(csv_path, sep=";")
    missing = set(config.EXPECTED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    return frame


def clean_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate, de-duplicate and encode the target.

    Returns the cleaned frame plus a simple report. Leakage columns are removed
    here so every downstream step uses the same, honest feature set.
    """
    if config.TARGET not in frame.columns:
        raise ValueError("Target column is missing")

    report: dict = {
        "rows_before": int(len(frame)),
        "duplicate_rows": int(frame.duplicated().sum()),
        "dropped_columns": list(config.LEAKAGE_COLUMNS),
    }

    cleaned = frame.drop_duplicates().drop(
        columns=[col for col in config.LEAKAGE_COLUMNS if col in frame.columns]
    )
    report["rows_after"] = int(len(cleaned))

    targets = cleaned[config.TARGET].astype(str).str.strip().str.lower()
    unexpected = set(targets.unique()) - {"yes", "no"}
    if unexpected:
        raise ValueError(f"Unexpected target values: {sorted(unexpected)}")
    cleaned[config.TARGET] = targets.map({"yes": 1, "no": 0}).astype(int)
    report["positive_count"] = int(cleaned[config.TARGET].sum())
    report["negative_count"] = int(len(cleaned) - cleaned[config.TARGET].sum())
    return cleaned.reset_index(drop=True), report


def feature_lists(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_features, categorical_features) after excluding target."""
    features = frame.drop(columns=[config.TARGET], errors="ignore")
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in features.columns if column not in numeric]
    return numeric, categorical


def overview_table(metadata: dict, data: dict) -> pd.DataFrame:
    """Dashboard-safe overview rows with a single string value type."""
    return pd.DataFrame(
        [
            {"Metric": "Rows", "Value": data["overview"]["rows"]},
            {"Metric": "Columns", "Value": data["overview"]["columns"]},
            {"Metric": "Duplicate rows detected", "Value": data["cleaning"]["duplicate_rows"]},
            {
                "Metric": "Dropped leakage columns",
                "Value": ", ".join(metadata["dropped_leakage_columns"]),
            },
            {"Metric": "Missing values", "Value": sum(data["overview"]["missing_values"].values())},
        ]
    ).astype(str)


def dataset_overview(frame: pd.DataFrame) -> dict:
    """Compute actual summary values used by reports and the dashboard."""
    numeric, categorical = feature_lists(frame)
    target = frame[config.TARGET]
    description = frame[numeric].describe().T
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_values": {
            column: int(count) for column, count in frame.isna().sum().items() if count
        },
        "duplicate_rows": int(frame.duplicated().sum()),
        "target_counts": {
            "no": int((target == 0).sum()),
            "yes": int((target == 1).sum()),
        },
        "target_rate": float(target.mean()),
        "numeric_summary": {
            column: {
                "mean": _jsonable(description.loc[column, "mean"]),
                "std": _jsonable(description.loc[column, "std"]),
                "min": _jsonable(description.loc[column, "min"]),
                "50%": _jsonable(description.loc[column, "50%"]),
                "max": _jsonable(description.loc[column, "max"]),
            }
            for column in numeric
        },
        "categorical_levels": {
            column: sorted(frame[column].astype(str).unique().tolist())
            for column in categorical
        },
        "numeric_ranges": {
            column: [
                _jsonable(frame[column].min()),
                _jsonable(frame[column].max()),
            ]
            for column in numeric
        },
    }
