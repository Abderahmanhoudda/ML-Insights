"""Shared test fixtures for ML Insights."""

import pytest

from src.data import clean_data, load_raw_data


@pytest.fixture(scope="session")
def raw_frame():
    return load_raw_data()


@pytest.fixture(scope="session")
def clean_frame(raw_frame):
    frame, report = clean_data(raw_frame)
    return frame, report
