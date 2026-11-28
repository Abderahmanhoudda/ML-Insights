# ML Insights

A reproducible machine-learning and data-analysis project built around a real
bank marketing classification dataset. It demonstrates practical Python,
pandas, scikit-learn, visualization, model interpretation, automated testing,
and an interactive Streamlit dashboard.

The dashboard uses **actual computed artifacts** from the training run — no
hardcoded metrics or invented results.

---

## Screenshots

Genuine screenshots captured from the running Streamlit dashboard:

| File | View |
|------|------|
| [`01-overview.png`](screenshots/01-overview.png) | KPI cards and target distribution |
| [`02-models.png`](screenshots/02-models.png) | Model comparison table and chart |
| [`03-prediction.png`](screenshots/03-prediction.png) | Validated prediction form |
| [`04-evaluation.png`](screenshots/04-evaluation.png) | Confusion matrix, ROC curve and feature importance |
| [`05-data-exploration.png`](screenshots/05-data-exploration.png) | Dataset overview and EDA |

---

## Dataset

- **Source:** [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **File:** `data/raw/bank-full.csv` (45,211 rows)
- **License:** CC BY 4.0
- **Target:** `y` — whether a client subscribes to a term deposit (`yes` → 1)
- **Full attribution and feature meanings:** [DATASET.md](DATASET.md)

The dataset contains no names, emails or account identifiers. **`duration` is
deliberately dropped** because call duration is only known after a call ends;
using it would leak post-outcome information and inflate performance.

---

## Features

### Data exploration
- Dataset shape, dtypes, missing values and duplicate detection.
- Descriptive statistics and target distribution.
- Histograms for numeric features and categorical cardinality review.
- Executed Jupyter notebook: [`notebooks/01_exploration.ipynb`](notebooks/01_exploration.ipynb).

### Preprocessing
- Median imputation for numeric features; constant `unknown` imputation for categories.
- One-hot encoding and standard scaling inside sklearn `Pipeline` objects.
- Stratified 80/20 train/test split with `random_state=42`.
- All preprocessing is fitted on training data only — no target leakage.

### Models
Three interpretable classifiers are trained and compared:

1. Logistic Regression (balanced class weights)
2. Decision Tree (depth 5, balanced)
3. Random Forest (150 trees, balanced subsample)

Metrics: accuracy, precision, recall, F1, ROC-AUC, confusion matrix and ROC curve.

### Interpretation
- Permutation importance on a held-out sample (association, not causation).
- Clear discussion of imbalance, overfitting and model limitations.
- Best model saved with `joblib`; metadata records the schema and seed.

### Dashboard
- Overview, Data exploration, Models, Evaluation, Prediction demo, Limitations.
- Input validation constrains every value to ranges/levels seen during training.
- All charts and metrics are loaded from `reports/dashboard_data.json`.

---

## Technology

| Layer | Choice |
|-------|--------|
| Language | Python 3.14 (works with 3.12+) |
| Data | pandas, NumPy |
| Visualization | matplotlib, seaborn |
| ML | scikit-learn |
| Dashboard | Streamlit |
| Notebooks | Jupyter / nbconvert |
| Tests | pytest |
| Static checks | ruff |

---

## Installation

```bash
cd ml-insights
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Running

```bash
# Train models and regenerate every report/artifact
.venv/bin/python -m src.train

# Start the dashboard
.venv/bin/python -m streamlit run dashboard/app.py

# Run the executed notebook again (optional)
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploration.ipynb
```

Interactive API-style docs are not used here; the dashboard is the UI.

### Tests and checks

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests dashboard
```

---

## Project structure

```
ml-insights/
├── dashboard/app.py          Streamlit dashboard
├── data/raw/                 Original UCI CSV and archives
├── design-system/            MASTER.md (actual design + architecture)
├── models/                   best_model.joblib + metadata
├── notebooks/                Executed EDA notebook
├── reports/                  metrics CSV, dashboard JSON, figures
├── screenshots/              Actual dashboard screenshots
├── src/
│   ├── config.py             Paths, seeds, leakage columns
│   ├── data.py               Loading, validation, summaries
│   ├── preprocessing.py      Pipelines and stratified split
│   ├── models.py             Candidate models and selection
│   ├── evaluation.py         Metrics and chart data
│   ├── visualization.py      Figures and permutation importance
│   ├── predict.py            Validation and single prediction
│   └── train.py              End-to-end reproducible training
└── tests/                    pytest suite
```

---

## Results (actual training run)

Dataset: **45,211 rows**, positive rate **11.7%**.
Majority-class baseline accuracy: **0.883**.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.827 | 0.358 | 0.600 | 0.448 | **0.800** |
| Logistic Regression | 0.755 | 0.266 | 0.624 | 0.373 | 0.772 |
| Decision Tree | 0.796 | 0.300 | 0.561 | 0.391 | 0.745 |

Selected model: **Random Forest**, chosen by ROC-AUC.

**Why accuracy alone is misleading:** always predicting `no` achieves 0.883
accuracy but has 0 recall — it finds no subscribers. The balanced models trade
raw accuracy for useful recall. Precision remains modest, meaning many predicted
positives are false alarms; this is expected for an imbalanced marketing problem.

Full machine-readable results: [`reports/dashboard_data.json`](reports/dashboard_data.json).

---

## Model interpretation

Permutation importance on the test set (stored in `reports/`) identifies which
features the model relies on most. The strongest signals in the saved run are
`contact`, `month`, `housing`, `poutcome`, `loan`, `day` and `pdays`.

These are **associations learned from historical data**, not causal effects. For
example, `contact` being important may reflect how clients were reached in that
campaign, not that the channel itself causes subscription.

Overfitting controls: limited tree depth, minimum leaf sizes, balanced class
weights, and evaluation only on the untouched test set. Random Forest remains the
best ROC-AUC but is less directly interpretable than Logistic Regression.

### Reloading the model

```python
import joblib
model = joblib.load("models/best_model.joblib")
# model is a Pipeline; pass a DataFrame with the columns in
# models/model_metadata.json -> feature_order
```

---

## Known limitations

- Results are specific to this historical Portuguese bank marketing dataset.
- `duration` was excluded; remaining signals produce moderate discrimination.
- Precision is low, so predictions should not be used for real financial decisions.
- No calibration analysis, threshold tuning or cost-sensitive optimisation.
- No external deployment, API or live data connection.
- The dashboard is a demonstration of local, reproducible ML — not a production system.

---

## Verification status

| Check | Result |
|-------|--------|
| pytest | **16 passed** |
| ruff | All checks passed |
| Full training run | Completed; all three models evaluated |
| Notebook execution | Completed with outputs |
| Dashboard smoke test | Health OK; screenshots captured from all sections |

## License

No `LICENSE` file is included. The dataset license is documented in [DATASET.md](DATASET.md); contact the repository owner for code reuse terms.
