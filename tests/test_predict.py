import pytest

from src import config
from src.predict import load_artifacts, predict_single, validate_payload


@pytest.fixture(scope="module")
def artifacts():
    if not config.MODEL_PATH.exists() or not config.DASHBOARD_DATA_PATH.exists():
        pytest.skip("Run `.venv/bin/python -m src.train` to generate artifacts first")
    return load_artifacts()


def sample_payload(dashboard_data):
    overview = dashboard_data["overview"]
    values = {}
    for column in overview["numeric_features"]:
        values[column] = float(overview["numeric_summary"][column]["50%"])
    for column in overview["categorical_features"]:
        values[column] = overview["categorical_levels"][column][0]
    return values


def test_artifacts_match_saved_metadata(artifacts):
    _, metadata, data = artifacts
    assert metadata["best_model"] == data["best_model"]
    assert "duration" in metadata["dropped_leakage_columns"]
    assert metadata["random_state"] == config.RANDOM_STATE


def test_validation_rejects_unknown_fields_and_values(artifacts):
    _, metadata, data = artifacts
    values = sample_payload(data)

    bad = dict(values)
    bad.pop("age")
    with pytest.raises(ValueError, match="Missing"):
        validate_payload(bad, metadata, data)

    bad = dict(values)
    bad["job"] = "not-a-real-job"
    with pytest.raises(ValueError, match="job"):
        validate_payload(bad, metadata, data)

    bad = dict(values)
    bad["age"] = 9999
    with pytest.raises(ValueError, match="age"):
        validate_payload(bad, metadata, data)


def test_predict_single_returns_real_probability(artifacts):
    _, _, data = artifacts
    values = sample_payload(data)
    result = predict_single(values)
    assert result["label"] in {"yes", "no"}
    assert 0 <= result["probability"] <= 1
    assert result["model"] == data["best_model"]


def test_dashboard_metrics_are_saved_not_hardcoded(artifacts):
    _, _, data = artifacts
    assert data["best_metrics"]["roc_auc"] > 0.5
    assert len(data["model_comparison"]) == 3
    assert data["baseline_accuracy"] > data["best_metrics"]["accuracy"]
