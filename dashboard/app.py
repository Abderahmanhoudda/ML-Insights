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
    page_title="ML Insights: Bank Marketing Model",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Geist+Mono:wght@400;500;600&family=Geist:wght@400;500;600;700&display=swap');
      html, body, [class*="css"] { font-family: 'Geist', system-ui, -apple-system, sans-serif; }
      ::selection { background: rgba(79, 70, 229, 0.16); color: #111827; }
      .block-container { padding-top: 2.5rem; max-width: 1200px; }
      .hero-title {
        font-size: 2.25rem;
        font-weight: 600;
        letter-spacing: -0.025em;
        line-height: 1.11;
        text-wrap: balance;
        background: linear-gradient(90deg, #111827 0%, #4B5563 100%);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        margin: 0 0 0.25rem 0;
      }
      .kpi {
        background: #FFFFFF;
        border: 1px solid #EAEAED;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 2px 10px rgba(14, 14, 14, 0.04);
      }
      .kpi-label {
        font-size: 0.875rem;
        font-weight: 500;
        color: #737374;
        margin-bottom: 4px;
      }
      .kpi-value {
        font-family: 'Geist Mono', ui-monospace, monospace;
        font-size: 1.5rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        color: #0E0E0E;
      }
      .form-section-title {
        font-size: 1rem;
        font-weight: 600;
        color: #374151;
        margin: 1rem 0 0.5rem 0;
        padding-bottom: 0.25rem;
        border-bottom: 1px solid #E5E7EB;
      }
      .prediction-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 16px;
        margin-top: 1rem;
      }
      .prediction-verdict {
        font-size: 1.25rem;
        font-weight: 600;
        margin-bottom: 4px;
      }
      .prediction-verdict--yes { color: #047857; }
      .prediction-verdict--no { color: #4F46E5; }
      .stSidebar { background-color: #FFFFFF; border-right: 1px solid #E5E7EB; }
      div[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
      [data-testid="stFormSubmitButton"] button,
      button[kind="primary"] {
        background-color: #047857 !important;
        border-color: #047857 !important;
        color: #FFFFFF !important;
      }
      [data-testid="stFormSubmitButton"] button:hover,
      button[kind="primary"]:hover {
        background-color: #065F46 !important;
        border-color: #065F46 !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# Human-readable labels & field guidance so internal dataset columns
# never leak raw schema jargon into the prediction UI.
FIELD_META: dict[str, tuple[str, str]] = {
    "age": ("Client age (years)", "Age of the bank client at the time of contact."),
    "job": ("Occupation category", "Client employment sector."),
    "marital": ("Marital status", "Current marital status."),
    "education": ("Education level", "Highest completed education tier."),
    "default": ("Has credit in default?", "Whether the client currently has credit in default."),
    "balance": ("Average yearly balance (EUR)", "Average annual account balance in euros."),
    "housing": ("Has housing loan?", "Whether the client holds a housing mortgage."),
    "loan": ("Has personal loan?", "Whether the client holds an active personal loan."),
    "contact": ("Contact channel", "Communication method used in this campaign."),
    "day": ("Day of month contacted", "Last contact day of the month (1–31)."),
    "month": ("Month contacted", "Last contact month of the year."),
    "campaign": ("Contacts in this campaign", "Total outreach attempts made during this campaign."),
    "pdays": (
        "Days since prior campaign contact",
        "Days elapsed since a previous campaign (-1 means not previously contacted).",
    ),
    "previous": ("Contacts before this campaign", "Number of contacts made in earlier campaigns."),
    "poutcome": ("Previous campaign outcome", "Result from the earlier marketing campaign."),
}

CLIENT_GROUPS: list[tuple[str, list[str]]] = [
    ("Client profile", ["age", "job", "marital", "education"]),
    ("Financial status", ["balance", "default", "housing", "loan"]),
    ("Campaign contact history", ["contact", "month", "day", "campaign", "pdays", "previous", "poutcome"]),
]

EVAL_LABELS: dict[str, str] = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 score",
    "roc_auc": "ROC-AUC",
}


@st.cache_resource(show_spinner=False)
def cached_artifacts():
    return load_artifacts()


def _pick_level(levels: dict, col: str, preferred: str, fallback: str) -> str:
    return preferred if preferred in levels.get(col, []) else fallback


def build_presets(overview: dict) -> dict[str, dict]:
    levels = overview["categorical_levels"]
    median_profile: dict = {}
    for col in overview["numeric_features"]:
        median_profile[col] = int(round(float(overview["numeric_summary"][col]["50%"])))
    for col in overview["categorical_features"]:
        median_profile[col] = levels[col][0]

    higher_propensity = dict(median_profile)
    higher_propensity.update(
        {
            "age": 34,
            "balance": 2400,
            "job": _pick_level(levels, "job", "management", median_profile["job"]),
            "marital": _pick_level(levels, "marital", "single", median_profile["marital"]),
            "education": _pick_level(levels, "education", "tertiary", median_profile["education"]),
            "housing": "no",
            "loan": "no",
            "contact": _pick_level(levels, "contact", "cellular", median_profile["contact"]),
            "month": _pick_level(levels, "month", "mar", median_profile["month"]),
            "campaign": 1,
            "pdays": 95,
            "previous": 2,
            "poutcome": _pick_level(levels, "poutcome", "success", median_profile["poutcome"]),
        }
    )

    prior_contact = dict(median_profile)
    prior_contact.update(
        {
            "age": 48,
            "balance": 650,
            "housing": "yes",
            "contact": _pick_level(levels, "contact", "cellular", median_profile["contact"]),
            "month": _pick_level(levels, "month", "may", median_profile["month"]),
            "campaign": 3,
            "pdays": 180,
            "previous": 1,
            "poutcome": _pick_level(levels, "poutcome", "failure", median_profile["poutcome"]),
        }
    )

    return {
        "Median client": median_profile,
        "Higher propensity": higher_propensity,
        "Prior contact": prior_contact,
    }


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
if st.query_params.get("section") != section:
    st.query_params["section"] = section

st.markdown('<h1 class="hero-title">Term deposit prediction</h1>', unsafe_allow_html=True)
st.caption(
    f"UCI Bank Marketing · {overview['rows']:,} rows · Best model: {data['best_model']} · "
    f"Trained {data['generated_at']}"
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

    st.markdown("### Scope and pipeline")
    st.markdown(
        """
        - Compares Logistic Regression, Decision Tree, and Random Forest on the public UCI Bank Marketing dataset.
        - Uses stratified splitting and scikit-learn pipelines so preprocessing never leaks held-out test data.
        - Evaluates Precision, Recall, F1 score, and ROC-AUC because subscribers represent only 11.7% of records.
        - Explains model reliance via permutation importance without claiming causal effect.
        """
    )
    st.info(
        f"Accuracy alone is misleading here: always predicting 'no' scores {baseline:.1%}, "
        "yet finds zero potential subscribers."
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
    st.markdown("### Feature types")
    st.dataframe(
        pd.DataFrame(
            [{"Feature": key, "Type": value} for key, value in overview["dtypes"].items()]
        ),
        width="stretch",
        hide_index=True,
    )

elif section == "Models":
    comparison = pd.DataFrame(data["model_comparison"])
    st.markdown("### Model comparison on the held-out test set")
    st.dataframe(
        comparison.style.format(comparison_format_map()),
        width="stretch",
        hide_index=True,
    )
    model_chart_path = config.FIGURE_DIR / "model_comparison.png"
    if model_chart_path.exists():
        st.image(str(model_chart_path), caption="Precision, recall, F1 score, and ROC-AUC across models")
    else:
        chart_data = comparison.set_index("model")[["precision", "recall", "f1", "roc_auc"]]
        st.bar_chart(chart_data, height=360)
    st.markdown(
        f"**Selected model:** `{data['best_model']}` (chosen by ROC-AUC rather than accuracy due to class imbalance)."
    )

elif section == "Evaluation":
    st.markdown(f"### Evaluation: {data['best_model']}")
    metric_cols = st.columns(5)
    for column, key in zip(metric_cols, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
        column.metric(EVAL_LABELS[key], f"{best_metrics[key]:.3f}")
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
    st.markdown("### Score a single client profile")
    st.caption(
        "All inputs are validated against observed training ranges. Choose a preset profile or adjust fields below."
    )

    numeric_set = set(metadata["numeric_features"])
    categorical_set = set(metadata["categorical_features"])
    presets = build_presets(overview)

    # Initialize widget state once with median defaults
    for col, val in presets["Median client"].items():
        key = f"pred_{col}"
        if key not in st.session_state:
            st.session_state[key] = val

    preset_cols = st.columns(len(presets))
    for btn_col, (preset_name, preset_vals) in zip(preset_cols, presets.items()):
        if btn_col.button(f"Load: {preset_name}", use_container_width=True):
            for col, val in preset_vals.items():
                st.session_state[f"pred_{col}"] = val

    values: dict = {}
    with st.form("prediction_form"):
        for group_title, columns in CLIENT_GROUPS:
            st.markdown(f'<div class="form-section-title">{group_title}</div>', unsafe_allow_html=True)
            for column in columns:
                label, help_text = FIELD_META.get(column, (column, ""))
                widget_key = f"pred_{column}"
                if column in numeric_set:
                    lower, upper = overview["numeric_ranges"][column]
                    values[column] = st.number_input(
                        label,
                        min_value=int(lower),
                        max_value=int(upper),
                        step=1,
                        format="%d",
                        help=help_text,
                        key=widget_key,
                    )
                elif column in categorical_set:
                    levels = overview["categorical_levels"][column]
                    values[column] = st.selectbox(
                        label,
                        levels,
                        help=help_text,
                        key=widget_key,
                    )
        submitted = st.form_submit_button("Predict subscription likelihood", type="primary")

    if submitted:
        try:
            cleaned = validate_payload(values, metadata, data)
            result = predict_single(cleaned)
            prob = result["probability"]
            verdict_class = "prediction-verdict--yes" if result["label"] == "yes" else "prediction-verdict--no"
            verdict_text = "Likely subscriber (yes)" if result["label"] == "yes" else "Unlikely subscriber (no)"
            lift = prob / overview["target_rate"] if overview["target_rate"] > 0 else 1.0

            baseline_rate = overview["target_rate"]
            st.markdown(
                f"""
                <div class="prediction-card">
                  <div class="prediction-verdict {verdict_class}">{verdict_text}</div>
                  <div>
                    Estimated probability: <strong>{prob:.1%}</strong>
                    ({lift:.1f}× the {baseline_rate:.1%} dataset baseline)
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(prob)
            st.caption(f"Model: {result['model']} · {result['warning']}")
        except ValueError as exc:
            st.error(
                f"Validation failed: {exc}. "
                "Adjust the highlighted value so it falls within observed bounds and retry."
            )

elif section == "Limitations":
    st.markdown("### Honest limitations")
    for item in data["limitations"]:
        st.markdown(f"- {item}")
    st.markdown(
        """
        #### Methodology notes
        - `duration` was excluded before training because call duration is unknown before a call finishes.
        - Missing values and categorical encodings are fitted inside the scikit-learn pipeline on training splits only.
        - Permutation importance measures model reliance on held-out features, not causal impact.
        - All records come from an anonymised public dataset; no private user data is stored.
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
