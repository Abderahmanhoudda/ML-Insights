import numpy as np

from src import config
from src.data import feature_lists
from src.preprocessing import build_preprocessor, make_pipeline, split_data


def test_split_is_deterministic_and_stratified(clean_frame):
    frame, _ = clean_frame
    numeric, categorical = feature_lists(frame)
    X = frame[numeric + categorical]
    y = frame[config.TARGET]
    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_train) + len(X_test) == len(X)
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    X_train_again, _, y_train_again, _ = split_data(X, y)
    assert X_train.index.equals(X_train_again.index)
    assert y_train.equals(y_train_again)


def test_preprocessor_handles_unknown_and_missing(clean_frame):
    frame, _ = clean_frame
    numeric, categorical = feature_lists(frame)
    sample = frame[numeric + categorical].head(200).copy()
    sample.loc[sample.index[0], "job"] = "unseen-job"
    sample.loc[sample.index[1], "balance"] = np.nan

    transformer = build_preprocessor(numeric, categorical)
    transformed = transformer.fit_transform(sample)
    assert transformed.shape[0] == len(sample)
    assert np.isfinite(transformed).all()


def test_pipeline_contains_preprocessing_before_model(clean_frame):
    from sklearn.linear_model import LogisticRegression

    frame, _ = clean_frame
    numeric, categorical = feature_lists(frame)
    pipeline = make_pipeline(LogisticRegression(), numeric, categorical)
    assert [name for name, _ in pipeline.steps] == ["preprocess", "model"]
