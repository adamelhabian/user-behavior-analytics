"""
Model training module for the User Behavior Analytics project.

Trains, compares, and persists classification models for predicting
e-commerce user purchase behaviour.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.evaluation import evaluate_model
from src.utils import (
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    ensure_directory,
    setup_logger,
)

logger = setup_logger(__name__)

# ---------------------------------------------------------------------------
# Available model catalogue
# ---------------------------------------------------------------------------

MODEL_REGISTRY: dict[str, Any] = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE,
    ),
    "decision_tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE,
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1,
    ),
}


# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into train / test sets.

    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Fraction of data reserved for testing.
        random_state: Seed for reproducibility.

    Returns:
        ``(X_train, X_test, y_train, y_test)``
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )
    logger.info(
        "Split data — train: %d, test: %d (test_size=%.0f%%).",
        len(X_train), len(X_test), test_size * 100,
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "random_forest",
) -> Any:
    """Train a single classification model.

    Args:
        X_train: Training features.
        y_train: Training labels.
        model_type: Key from :data:`MODEL_REGISTRY`.

    Returns:
        Fitted scikit-learn estimator.

    Raises:
        ValueError: If *model_type* is not in the registry.
    """
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_type '{model_type}'. "
            f"Choose from: {list(MODEL_REGISTRY.keys())}"
        )

    model = MODEL_REGISTRY[model_type]
    logger.info("Training '%s' …", model_type)
    model.fit(X_train, y_train)
    logger.info("Training complete for '%s'.", model_type)
    return model


# ---------------------------------------------------------------------------
# Compare all models
# ---------------------------------------------------------------------------


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, Any]]:
    """Train every model in the registry and evaluate each one.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.

    Returns:
        Dictionary mapping model name → evaluation metrics dict.
    """
    results: dict[str, dict[str, Any]] = {}

    for name in MODEL_REGISTRY:
        model = train_model(X_train, y_train, model_type=name)
        metrics = evaluate_model(model, X_test, y_test)
        results[name] = {"model": model, "metrics": metrics}

        logger.info(
            "[%s] Accuracy=%.4f  Precision=%.4f  Recall=%.4f  F1=%.4f",
            name,
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1_score"],
        )

    return results


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_model(model: Any, path: str | Path | None = None) -> Path:
    """Serialize a trained model to disk with Joblib.

    Args:
        model: Fitted scikit-learn estimator.
        path: Destination file path.  Defaults to
            ``models/model.joblib``.

    Returns:
        The :class:`Path` where the model was saved.
    """
    save_path = Path(path) if path else MODELS_DIR / "model.joblib"
    ensure_directory(save_path.parent)
    joblib.dump(model, save_path)
    logger.info("Model saved to %s", save_path)
    return save_path


def select_best_model(
    results: dict[str, dict[str, Any]],
    metric: str = "f1_score",
) -> tuple[str, Any]:
    """Pick the best model from :func:`compare_models` results.

    Args:
        results: Output of :func:`compare_models`.
        metric: Metric name to maximise.

    Returns:
        Tuple of (best model name, fitted estimator).
    """
    best_name = max(results, key=lambda n: results[n]["metrics"][metric])
    best_model = results[best_name]["model"]
    best_score = results[best_name]["metrics"][metric]

    logger.info(
        "Best model: '%s' with %s=%.4f", best_name, metric, best_score,
    )
    return best_name, best_model
