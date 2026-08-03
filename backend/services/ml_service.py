"""
Machine Learning service layer.

Handles model loading, input preparation, prediction, and
response formatting for the FastAPI backend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import logging
MODELS_DIR = Path(__file__).parent.parent.parent / "models"
logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_saved_model(path: str | Path | None = None) -> Any:
    """Load a persisted ML model from disk.

    Args:
        path: Path to the ``.joblib`` file.  Defaults to
            ``models/model.joblib``.

    Returns:
        Fitted scikit-learn estimator.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    model_path = Path(path) if path else MODELS_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")

    model = joblib.load(model_path)
    logger.info("Loaded model from %s", model_path)
    return model


def load_scaler(path: str | Path | None = None) -> Any:
    """Load the fitted scaler from disk.

    Args:
        path: Path to the ``.joblib`` file.

    Returns:
        Fitted :class:`StandardScaler`.
    """
    scaler_path = Path(path) if path else MODELS_DIR / "scaler.joblib"
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler not found at {scaler_path}")

    scaler = joblib.load(scaler_path)
    logger.info("Loaded scaler from %s", scaler_path)
    return scaler


# ---------------------------------------------------------------------------
# Input validation & transformation
# ---------------------------------------------------------------------------

# Column order must match the training data exactly
FEATURE_ORDER: list[str] = [
    "device_type", "user_type", "marketing_channel", "product_category",
    "unit_price", "quantity", "discount_percent", "discount_amount",
    "revenue", "pages_viewed", "time_on_site_sec", "added_to_cart",
    "cart_abandoned", "rating", "review_helpful_votes", "payment_method",
    "visit_day", "visit_month", "visit_weekday", "visit_season",
    "session_duration_bucket", "revenue_normalized", "location",
    # Derived features (created during feature engineering)
    "engagement_score", "discount_ratio", "revenue_per_page", "is_high_value",
]

NUMERICAL_COLS_TO_SCALE: list[str] = [
    "unit_price", "quantity", "discount_percent", "discount_amount",
    "revenue", "pages_viewed", "time_on_site_sec", "added_to_cart",
    "cart_abandoned", "rating", "review_helpful_votes",
    "visit_day", "visit_month", "visit_weekday",
    "revenue_normalized", "location",
    "engagement_score", "discount_ratio", "revenue_per_page",
]


def validate_input(data: dict[str, Any], scaler: Any = None) -> np.ndarray:
    """Transform raw user input into a model-ready feature array.

    Steps:
        1. Create derived features.
        2. Arrange columns in training order.
        3. Apply scaler if provided.

    Args:
        data: Dictionary of user features (from Pydantic model).
        scaler: Fitted :class:`StandardScaler`.  If ``None``, scaling
            is skipped.

    Returns:
        2-D NumPy array of shape ``(1, n_features)``.
    """
    # Create derived features
    data["engagement_score"] = data["pages_viewed"] * data["time_on_site_sec"]
    data["discount_ratio"] = data["discount_amount"] / (data["unit_price"] * data["quantity"] + 1)
    data["revenue_per_page"] = data["revenue"] / (data["pages_viewed"] + 1)
    median_revenue = 0  # Will use 0 as threshold for single predictions
    data["is_high_value"] = 1 if data["revenue"] > median_revenue else 0

    # Build DataFrame in correct column order
    df = pd.DataFrame([data])
    df = df.reindex(columns=FEATURE_ORDER, fill_value=0)

    # Scale numerical columns
    if scaler is not None:
        cols_to_scale = [c for c in NUMERICAL_COLS_TO_SCALE if c in df.columns]
        df[cols_to_scale] = scaler.transform(df[cols_to_scale])

    return df.values


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def make_prediction(model: Any, features: np.ndarray) -> dict[str, Any]:
    """Generate a prediction from the model.

    Args:
        model: Trained estimator with ``predict`` and
            ``predict_proba`` methods.
        features: 2-D feature array of shape ``(1, n_features)``.

    Returns:
        Dictionary with ``prediction`` (int) and ``probability`` (float).
    """
    prediction = int(model.predict(features)[0])

    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(features)[0][1])
    else:
        probability = float(prediction)

    return {"prediction": prediction, "probability": probability}


def format_response(prediction: int, probability: float) -> dict[str, Any]:
    """Build a human-readable API response.

    Args:
        prediction: Binary class (0 or 1).
        probability: Predicted probability of the positive class.

    Returns:
        Dictionary matching :class:`PredictionResponse` schema.
    """
    label = "Purchased" if prediction == 1 else "Not Purchased"

    if probability >= 0.8:
        confidence = "High"
    elif probability >= 0.5:
        confidence = "Medium"
    else:
        confidence = "Low"

    return {
        "prediction": prediction,
        "probability": round(probability, 4),
        "label": label,
        "confidence": confidence,
    }
