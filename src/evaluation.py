"""
Model evaluation module for the User Behavior Analytics project.

Provides functions to calculate classification metrics and
generate visual evaluation artefacts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")          # non-interactive backend for servers

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.utils import ensure_directory, setup_logger

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def evaluate_model(
    model: Any,
    X_test: Any,
    y_test: Any,
) -> dict[str, float]:
    """Compute classification metrics for a fitted model.

    Args:
        model: Trained scikit-learn estimator with a ``predict`` method.
        X_test: Test feature matrix.
        y_test: True test labels.

    Returns:
        Dictionary with keys ``accuracy``, ``precision``, ``recall``,
        and ``f1_score``.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
    }

    logger.info(
        "Evaluation — Acc: %.4f | Prec: %.4f | Rec: %.4f | F1: %.4f",
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1_score"],
    )
    return metrics


# ---------------------------------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------------------------------


def plot_confusion_matrix(
    y_true: Any,
    y_pred: Any,
    labels: list[str] | None = None,
    save_path: str | Path | None = None,
    title: str = "Confusion Matrix",
) -> None:
    """Plot and optionally save a confusion matrix heatmap.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        labels: Class labels for axes.
        save_path: File path to save the figure.  If ``None`` the
            figure is shown interactively.
        title: Plot title.
    """
    cm = confusion_matrix(y_true, y_pred)
    labels = labels or ["Not Purchased", "Purchased"]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        ensure_directory(Path(save_path).parent)
        fig.savefig(save_path, dpi=150)
        logger.info("Confusion matrix saved to %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Classification Report
# ---------------------------------------------------------------------------


def generate_classification_report(
    y_true: Any,
    y_pred: Any,
    target_names: list[str] | None = None,
) -> str:
    """Generate a text classification report.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        target_names: Display names for each class.

    Returns:
        Formatted classification report string.
    """
    target_names = target_names or ["Not Purchased", "Purchased"]
    report = classification_report(y_true, y_pred, target_names=target_names)
    logger.info("Classification Report:\n%s", report)
    return report


# ---------------------------------------------------------------------------
# Model Comparison Chart
# ---------------------------------------------------------------------------


def plot_model_comparison(
    results: dict[str, dict[str, float]],
    save_path: str | Path | None = None,
) -> None:
    """Bar chart comparing models across evaluation metrics.

    Args:
        results: Output from :func:`compare_models`, mapping model
            name → ``{"metrics": {…}}``.
        save_path: File path to save the figure.
    """
    model_names = list(results.keys())
    metrics_names = ["accuracy", "precision", "recall", "f1_score"]
    pretty_names = ["Accuracy", "Precision", "Recall", "F1 Score"]

    x = np.arange(len(model_names))
    width = 0.18

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (metric, pretty) in enumerate(zip(metrics_names, pretty_names)):
        values = [results[m]["metrics"][metric] for m in model_names]
        bars = ax.bar(x + i * width, values, width, label=pretty)
        # Add value labels on top
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8,
            )

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([n.replace("_", " ").title() for n in model_names])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison", fontsize=14)
    ax.legend()
    plt.tight_layout()

    if save_path:
        ensure_directory(Path(save_path).parent)
        fig.savefig(save_path, dpi=150)
        logger.info("Model comparison chart saved to %s", save_path)
    plt.close(fig)
