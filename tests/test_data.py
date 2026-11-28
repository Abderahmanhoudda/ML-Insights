import pandas as pd
import pytest

from src import config
from src.data import clean_data, dataset_overview, feature_lists, overview_table


def test_raw_dataset_shape_and_columns(raw_frame):
    assert len(raw_frame) == 45211
    assert set(config.EXPECTED_COLUMNS).issubset(raw_frame.columns)
    assert raw_frame[config.TARGET].unique().tolist() == ["no", "yes"]


def test_cleaning_drops_leakage_and_encodes_target(raw_frame):
    frame, report = clean_data(raw_frame)
    assert "duration" not in frame.columns
    assert set(frame[config.TARGET].unique()) == {0, 1}
    assert report["dropped_columns"] == ["duration"]
    assert report["rows_after"] <= report["rows_before"]


def test_cleaning_rejects_bad_target():
    bad = pd.DataFrame(
        {
            "age": [30],
            "job": ["management"],
            "marital": ["single"],
            "education": ["tertiary"],
            "default": ["no"],
            "balance": [100],
            "housing": ["no"],
            "loan": ["no"],
            "contact": ["cellular"],
            "day": [5],
            "month": ["may"],
            "duration": [100],
            "campaign": [1],
            "pdays": [-1],
            "previous": [0],
            "poutcome": ["unknown"],
            "y": ["maybe"],
        }
    )
    with pytest.raises(ValueError, match="Unexpected target values"):
        clean_data(bad)


def test_overview_table_is_arrow_safe():
    metadata = {"dropped_leakage_columns": ["duration"]}
    data = {
        "overview": {"rows": 10, "columns": 5, "missing_values": {"age": 1}},
        "cleaning": {"duplicate_rows": 2},
    }
    table = overview_table(metadata, data)
    assert len(table) == 5
    assert all(isinstance(value, str) for value in table["Value"])
    assert "duration" in table.loc[3, "Value"]


def test_overview_reports_real_values(clean_frame):
    frame, _ = clean_frame
    overview = dataset_overview(frame)
    numeric, categorical = feature_lists(frame)
    assert overview["rows"] == len(frame)
    assert overview["target_counts"]["yes"] == int(frame[config.TARGET].sum())
    assert 0 < overview["target_rate"] < 0.5
    assert "duration" not in numeric + categorical
    assert "age" in numeric and "job" in categorical
