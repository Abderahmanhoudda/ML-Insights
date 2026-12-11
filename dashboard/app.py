"""ML Insights Streamlit dashboard — all metrics come from saved training artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config
from src.data import overview_table
from src.evaluation import comparison_format_map
from src.predict import load_artifacts, predict_single, validate_payload

st.set_page_config(
    page_title="ML Insights — Bank Marketing Model",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 3.4rem; max-width: 1200px; }
      .hero-title {
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.15;
        color: #F1F5F9;
        margin: 0 0 0.25rem 0;
      }
      .kpi {
        background: #131F32;
        border: 1px solid #24324A;
        border-radius: 12px;
        padding: 14px 16px;
      }
      .kpi-label {
        font-size: 0.85rem;
        font-weight: 500;
        color: #94A3B8;
        margin-bottom: 4px;
      }
      .kpi-value {
        font-size: 1.5rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        color: #34D399;
      }
      .stSidebar { background-color: #0F1A2C; }
      div[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def cached_artifacts():
    return load_artifacts()


try:
    model, metadata, data = cached_artifacts()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

overview = data["overview"]
best_metrics = data["best_metrics"]
baseline = data["baseline_accuracy"]

st.sidebar.markdown("## ML Insights")
st.sidebar.caption("Reproducible classification experiments")
sections = [
    "Overview",
    "Data exploration",
    "Models",
    "Evaluation",
    "Prediction demo",
    "Limitations",
]
section_param = st.query_params.get("section")
if isinstance(section_param, list):
    section_param = section_param[0]
default_index = sections.index(section_param) if section_param in sections else 0
section = st.sidebar.radio("Navigate", sections, index=default_index)

st.markdown('<h1 class="hero-title">Bank Marketing — term deposit prediction</h1>', unsafe_allow_html=True)
st.caption(
    f"UCI Bank Marketing · {overview['rows']:,} rows · best model: {data['best_model']} · "
    f"trained {data['generated_at']}"
)

if section == "Overview":
    col1, col2, col3, col4 = st.columns(4)
    for column, label, value in [
        (col1, "Rows", f"{overview['rows']:,}"),
        (col2, "Positive rate", f"{overview['target_rate']:.1%}"),
        (col3, "Majority baseline", f"{baseline:.3f}"),
        (col4, "Best ROC-AUC", f"{best_metrics['roc_auc']:.3f}"),
    ]:
        with column:
            st.markdown(
                f'<div class="kpi"><div class="kpi-label">{label}</div>'
                f'<div class="kpi-value">{value}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### What this project does")
    st.markdown(
        """
        - Compares Logistic Regression, Decision Tree and Random Forest on a real, licensed dataset.
        - Uses stratified splitting and sklearn pipelines so preprocessing cannot leak test information.
        - Reports precision, recall, F1 and ROC-AUC because the positive class is a minority.
        - Explains predictions with permutation importance, without claiming causality.
        """
    )
    st.info(
        f"Accuracy alone is misleading here: always predicting 'no' scores {baseline:.1%}, "
        "yet it finds no potential subscribers."
    )
    st.image(str(config.FIGURE_DIR / "target_distribution.png"), caption="Actual target distribution")

elif section == "Data exploration":
    st.markdown("### Dataset overview")
    st.dataframe(overview_table(metadata, data), width="stretch", hide_index=True)
    st.image(str(config.FIGURE_DIR / "numeric_distributions.png"), caption="Numeric feature distributions")
    st.markdown("### Target counts")
    st.dataframe(
        pd.DataFrame(
            [
                {"Class": "no", "Count": overview["target_counts"]["no"]},
                {"Class": "yes", "Count": overview["target_counts"]["yes"]},
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    st.markdown("### Data types")
    st.dataframe(
        pd.DataFrame(
            [{"Feature": key, "Type": value} for key, value in overview["dtypes"].items()]
        ),
        width="stretch",
        hide_index=True,
    )

elif section == "Models":
    comparison = pd.DataFrame(data["model_comparison"])
    st.markdown("### Model comparison (computed on the held-out test set)")
    st.dataframe(
        comparison.style.format(comparison_format_map()),
        width="stretch",
        hide_index=True,
    )
    model_chart_path = config.FIGURE_DIR / "model_comparison.png"
    if model_chart_path.exists():
        st.image(str(model_chart_path), caption="Precision, recall, F1 and ROC-AUC across models")
    else:
        chart_data = comparison.set_index("model")[["precision", "recall", "f1", "roc_auc"]]
        st.bar_chart(chart_data, height=360)
    st.markdown(
        f"**Selected model:** `{data['best_model']}` — chosen by ROC-AUC, "
        "not by accuracy, because of class imbalance."
    )

elif section == "Evaluation":
    st.markdown(f"### Evaluation — {data['best_model']}")
    metric_cols = st.columns(5)
    for column, key in zip(metric_cols, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
        column.metric(key.upper(), f"{best_metrics[key]:.3f}")
    left, right = st.columns(2)
    with left:
        st.image(str(config.FIGURE_DIR / "confusion_matrix.png"), caption="Confusion matrix")
    with right:
        st.image(str(config.FIGURE_DIR / "roc_curve.png"), caption="ROC curve")
    st.image(
        str(config.FIGURE_DIR / "feature_importance.png"),
        caption="Permutation importance (association, not causation)",
    )
    st.dataframe(
        pd.DataFrame(data["feature_importance"]), width="stretch", hide_index=True
    )

elif section == "Prediction demo":
    st.markdown("### Predict one client (validation required)")
    st.caption("Inputs are constrained to ranges observed in the training data.")

    numeric = metadata["numeric_features"]
    categorical = metadata["categorical_features"]
    values: dict = {}

    with st.form("prediction_form"):
        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown("#### Numeric attributes")
            for column in numeric:
                lower, upper = overview["numeric_ranges"][column]
                default = float(overview["numeric_summary"][column]["50%"])
                values[column] = st.number_input(
                    column, min_value=float(lower), max_value=float(upper), value=default
                )
        with right_col:
            st.markdown("#### Categorical attributes")
            for column in categorical:
                levels = overview["categorical_levels"][column]
                values[column] = st.selectbox(column, levels, index=0)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        try:
            cleaned = validate_payload(values, metadata, data)
            result = predict_single(cleaned)
            st.success(f"Prediction: **{result['label']}**")
            st.progress(result["probability"])
            st.metric("Probability of subscription", f"{result['probability']:.1%}")
            st.caption(result["warning"])
        except ValueError as exc:
            st.error(f"Invalid input: {exc}")

elif section == "Limitations":
    st.markdown("### Honest limitations")
    for item in data["limitations"]:
        st.markdown(f"- {item}")
    st.markdown(
        """
        #### Methodology notes
        - `duration` was removed because it is only known after a call finishes.
        - Missing values are imputed and categories encoded inside the fitted pipeline.
        - Permutation importance describes model reliance, not causal influence.
        - No real customer data or secrets are stored; the dataset is anonymised and public.
        """
    )
    st.markdown("#### Training artifact summary")
    summary_rows = [
        {"Field": "Dataset", "Value": str(metadata.get("dataset", ""))},
        {"Field": "License", "Value": str(metadata.get("license", ""))},
        {"Field": "Target", "Value": str(metadata.get("target", ""))},
        {"Field": "Selection metric", "Value": str(metadata.get("selection_metric", ""))},
        {
            "Field": "Excluded leakage columns",
            "Value": ", ".join(metadata.get("dropped_leakage_columns", [])),
        },
        {"Field": "Trained at", "Value": str(metadata.get("trained_at", ""))},
    ]
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
