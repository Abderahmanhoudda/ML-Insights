"""Paths and reproducibility settings for ML Insights."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/bank-full.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

MODEL_PATH = MODEL_DIR / "best_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
DASHBOARD_DATA_PATH = REPORT_DIR / "dashboard_data.json"
METRICS_PATH = REPORT_DIR / "model_metrics.csv"

TARGET = "y"
RANDOM_STATE = 42
TEST_SIZE = 0.2
POSITIVE_LABEL = "yes"

# Post-outcome information: excluded to prevent target leakage.
LEAKAGE_COLUMNS = ["duration"]

# Values using the literal token "unknown" are treated as a real category.
UNKNOWN_TOKEN = "unknown"

EXPECTED_COLUMNS = [
    "age", "job", "marital", "education", "default", "balance", "housing",
    "loan", "contact", "day", "month", "duration", "campaign", "pdays",
    "previous", "poutcome", "y",
]
