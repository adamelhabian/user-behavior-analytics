"""
Tests for model training and evaluation.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.evaluation import evaluate_model, generate_classification_report
from src.model_training import (
    MODEL_REGISTRY,
    save_model,
    select_best_model,
    split_data,
    train_model,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_data() -> tuple[pd.DataFrame, pd.Series]:
    """Generate a small synthetic binary classification dataset."""
    X, y = make_classification(
        n_samples=200, n_features=10, n_informative=6,
        random_state=42,
    )
    X_df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")
    return X_df, y_series


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSplitData:
    """Tests for split_data()."""

    def test_split_sizes(self, synthetic_data) -> None:
        X, y = synthetic_data
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
        assert len(X_train) == 160
        assert len(X_test) == 40

    def test_stratification(self, synthetic_data) -> None:
        X, y = synthetic_data
        _, _, y_train, y_test = split_data(X, y, test_size=0.2)
        # Class proportions should be roughly preserved
        train_ratio = y_train.mean()
        test_ratio = y_test.mean()
        assert abs(train_ratio - test_ratio) < 0.1


class TestTrainModel:
    """Tests for train_model()."""

    def test_all_model_types_train(self, synthetic_data) -> None:
        X, y = synthetic_data
        for model_type in MODEL_REGISTRY:
            model = train_model(X, y, model_type=model_type)
            assert hasattr(model, "predict")

    def test_invalid_model_type(self, synthetic_data) -> None:
        X, y = synthetic_data
        with pytest.raises(ValueError, match="Unknown model_type"):
            train_model(X, y, model_type="nonexistent")

    def test_predictions_shape(self, synthetic_data) -> None:
        X, y = synthetic_data
        model = train_model(X, y, model_type="logistic_regression")
        preds = model.predict(X)
        assert preds.shape == (len(X),)


class TestEvaluateModel:
    """Tests for evaluate_model()."""

    def test_returns_expected_metrics(self, synthetic_data) -> None:
        X, y = synthetic_data
        model = train_model(X, y, model_type="random_forest")
        metrics = evaluate_model(model, X, y)
        assert set(metrics.keys()) == {"accuracy", "precision", "recall", "f1_score"}

    def test_metric_ranges(self, synthetic_data) -> None:
        X, y = synthetic_data
        model = train_model(X, y, model_type="random_forest")
        metrics = evaluate_model(model, X, y)
        for val in metrics.values():
            assert 0.0 <= val <= 1.0


class TestClassificationReport:
    """Tests for generate_classification_report()."""

    def test_returns_string(self, synthetic_data) -> None:
        X, y = synthetic_data
        model = train_model(X, y, model_type="logistic_regression")
        y_pred = model.predict(X)
        report = generate_classification_report(y, y_pred)
        assert isinstance(report, str)
        assert "precision" in report.lower()


class TestSaveModel:
    """Tests for save_model()."""

    def test_save_creates_file(self, synthetic_data, tmp_path) -> None:
        X, y = synthetic_data
        model = train_model(X, y, model_type="decision_tree")
        path = tmp_path / "test_model.joblib"
        result = save_model(model, path)
        assert result.exists()
