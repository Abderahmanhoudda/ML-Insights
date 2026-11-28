import pandas as pd

from src import config
from src.data import feature_lists
from src.evaluation import (
    compare_models,
    comparison_format_map,
    evaluate_model,
    majority_baseline_accuracy,
)
from src.models import candidate_models, select_best, train_models
from src.preprocessing import split_data


def test_candidate_models_have_fixed_seeds():
    models = candidate_models()
    assert set(models) == {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
    }
    assert all(model.random_state == config.RANDOM_STATE for model in models.values())


def test_training_and_evaluation_on_sample(clean_frame):
    frame, _ = clean_frame
    numeric, categorical = feature_lists(frame)
    sample = frame.groupby(config.TARGET, group_keys=False).head(200)
    X = sample[numeric + categorical]
    y = sample[config.TARGET]
    X_train, X_test, y_train, y_test = split_data(X, y)

    models = train_models(X_train, y_train, numeric, categorical)
    assert len(models) == 3
    results = {name: evaluate_model(model, X_test, y_test) for name, model in models.items()}

    for result in results.values():
        metrics = result["metrics"]
        assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
        assert all(0 <= value <= 1 for value in metrics.values())
        assert len(result["confusion_matrix"]) == 2
        assert len(result["roc_curve"]["fpr"]) == len(result["roc_curve"]["tpr"])

    comparison = compare_models(results)
    assert isinstance(comparison, pd.DataFrame)
    assert comparison["roc_auc"].is_monotonic_decreasing
    assert select_best(results) == comparison.index[0]


def test_comparison_format_ignores_model_name():
    formatter = comparison_format_map()
    assert "model" not in formatter
    assert set(formatter) == {"accuracy", "precision", "recall", "f1", "roc_auc"}


def test_baseline_accuracy_is_real():
    y = pd.Series([0] * 89 + [1] * 11)
    assert abs(majority_baseline_accuracy(y) - 0.89) < 1e-9
