# ML Insights — Design System & Architecture

> This documents the identity and architecture that are actually shipped.
> ui-ux-pro-max research suggested a data-dense dashboard with Fira fonts; the
> direction was adapted into a dark analytical console to remain distinct from
> TaskFlow (dark glassmorphism) and SmartCV AI (light technical workspace).

## Product

A reproducible classification project for the UCI Bank Marketing dataset:
exploratory analysis, leakage-safe preprocessing, model comparison,
interpretation, and a Streamlit dashboard driven by saved artifacts.

## Design direction

- **Style:** Data-dense analytical console.
- **Dials:** variance 5/10, motion 2/10, density 8/10.
- **Layout:** wide Streamlit canvas, fixed dark sidebar, dense KPI rows,
  chart cards and compact tables. No decorative gradients or glow.
- **Motion:** only Streamlit's default minimal interactions; no custom animation.

## Color tokens (actual)

Source: `.streamlit/config.toml` and `dashboard/app.py`.

| Role | Hex | Where |
|---|---|---|
| Canvas | `#0B1220` | Streamlit `backgroundColor` |
| Sidebar / panel | `#131F32` | `secondaryBackgroundColor`, `.kpi` |
| Sidebar rail | `#0F1A2C` | `.stSidebar` |
| Border | `#24324A` | `.kpi` border |
| Text | `#E5EEF7` | Streamlit `textColor` |
| Muted text | `#94A3B8` | monospace labels |
| Accent / KPI | `#34D399` | `primaryColor`, `.kpi-value` |
| Information | `#93C5FD` | Streamlit info banners |
| Chart blue | `#1E40AF` | generated matplotlib figures |
| Chart amber | `#D97706` | feature-importance bars |

Accent on canvas exceeds 4.5:1. Charts use light backgrounds inside dark cards
so printed/exported figures remain legible.

## Typography

- UI: Streamlit default sans-serif.
- KPI labels and metadata: `ui-monospace, monospace`.
- Figures: matplotlib default sans-serif with seaborn `whitegrid` theme.
- No external web font is required for the dashboard to work offline.

## Component patterns

- **Sidebar** — title, tagline and six radio sections. `?section=...` query
  parameters allow deep links for screenshots.
- **KPI cards** — `<div class="kpi">` with uppercase mono label and mint value.
- **Data tables** — Streamlit `st.dataframe`, compact and scrollable.
- **Charts** — saved PNG figures from `reports/figures/` plus Altair bar chart.
- **Prediction form** — numeric inputs constrained to observed ranges and
  categorical selects constrained to observed levels; invalid input shows `st.error`.
- **Limitations panel** — explicit list loaded from `dashboard_data.json`.

## Accessibility

- Visible focus via browser/Streamlit defaults; no focus styles removed.
- Every input has a label; errors are text, not colour-only.
- Charts have captions; confusion matrix axes are labelled.
- Dark theme has high-contrast text; no information conveyed by colour alone.
- Streamlit handles keyboard navigation of form controls.

## Anti-patterns

- No hardcoded metrics in the dashboard.
- No glassmorphism, neon glow, emoji-as-icon, or decorative animation.
- No unvalidated free-text input in the prediction form.
- No causal claims from feature importance.

---

## Architecture

```
ml-insights/
├── dashboard/app.py          Streamlit UI (reads artifacts only)
├── data/raw/                 UCI CSV + archives
├── models/                   best_model.joblib + model_metadata.json
├── reports/                  dashboard_data.json, metrics CSV, figures
├── notebooks/                executed EDA notebook
├── src/
│   ├── config.py             paths, seed, target, leakage columns
│   ├── data.py               loading, validation, cleaning, summaries
│   ├── preprocessing.py      ColumnTransformer pipelines + stratified split
│   ├── models.py             three candidates and ROC-AUC selection
│   ├── evaluation.py         metrics, comparison, chart data
│   ├── visualization.py      figures + permutation importance
│   ├── predict.py            validation and single-record prediction
│   └── train.py              reproducible end-to-end training
└── tests/                    pytest suite
```

### Data flow

1. `data.load_raw_data()` reads `data/raw/bank-full.csv` (45,211 rows).
2. `data.clean_data()` drops duplicates, removes `duration`, maps `yes/no → 1/0`.
3. `data.dataset_overview()` computes actual summary values.
4. `preprocessing.split_data()` makes a stratified 80/20 split (seed 42).
5. `models.train_models()` fits three pipelines; preprocessing lives **inside**
   each pipeline, so imputation/scaling/encoding never see test rows.
6. `evaluation.evaluate_model()` computes accuracy, precision, recall, F1,
   ROC-AUC, confusion matrix and ROC points on the untouched test set.
7. `models.select_best()` chooses the highest ROC-AUC (Random Forest in the
   saved run).
8. `visualization.compute_feature_importance()` runs permutation importance on
   a 1,500-row test sample (3 repeats, seed 42).
9. `train.py` writes the model, metadata, metrics CSV, figures and
   `reports/dashboard_data.json`.
10. `dashboard/app.py` loads those artifacts; no metric is typed by hand.

### Reproducibility

- Fixed `RANDOM_STATE = 42`, stratified split, seeded estimators.
- `.venv/bin/python -m src.train` regenerates every artifact deterministically.
- Tests use the real cleaned dataset for summaries and a small stratified
  sample for model-training checks.
