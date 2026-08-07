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
# Model / artifact loading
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


def load_encoders(path: str | Path | None = None) -> dict[str, Any]:
    """Load the fitted label encoders from disk.

    Returns:
        Dictionary mapping column name → fitted LabelEncoder.
        Empty dict if the file does not exist.
    """
    enc_path = Path(path) if path else MODELS_DIR / "encoders.joblib"
    if not enc_path.exists():
        logger.warning("Encoders file not found at %s — skipping", enc_path)
        return {}

    encoders = joblib.load(enc_path)
    logger.info("Loaded encoders from %s (columns: %s)", enc_path, list(encoders.keys()))
    return encoders


def load_feature_order(path: str | Path | None = None) -> list[str]:
    """Load the feature column order used during training.

    Returns:
        List of feature names in the exact order the model expects.
    """
    fo_path = Path(path) if path else MODELS_DIR / "feature_order.joblib"
    if not fo_path.exists():
        raise FileNotFoundError(f"Feature order not found at {fo_path}")

    feature_order = joblib.load(fo_path)
    logger.info("Loaded feature_order from %s (%d features)", fo_path, len(feature_order))
    return feature_order


# ---------------------------------------------------------------------------
# Input validation & transformation
# ---------------------------------------------------------------------------


def validate_input(
    data: dict[str, Any],
    scaler: Any = None,
    encoders: dict[str, Any] | None = None,
    feature_order: list[str] | None = None,
) -> np.ndarray:
    """Transform raw user input into a model-ready feature array.

    Steps:
        1. Create derived features.
        2. Apply label encoders to categorical columns.
        3. Arrange columns in training order.
        4. Apply scaler if provided.

    Args:
        data: Dictionary of user features (from Pydantic model).
        scaler: Fitted :class:`StandardScaler`.  If ``None``, scaling
            is skipped.
        encoders: Dict of ``{col_name: fitted LabelEncoder}`` saved
            during training.  If ``None``, no encoding is applied.
        feature_order: List of column names in the exact order the
            model was trained on.

    Returns:
        pandas DataFrame of shape ``(1, n_features)`` with proper column names.
    """
    # 1. Create derived features
    data["engagement_score"] = data["pages_viewed"] * data["time_on_site_sec"]
    data["discount_ratio"] = data["discount_amount"] / (data["unit_price"] * data["quantity"] + 1)

    # 2. Apply label encoders to any categorical columns that need it
    if encoders:
        for col, le in encoders.items():
            if col in data:
                raw_val = str(data[col])
                # If the value is already in the encoder's known classes, transform it
                if raw_val in le.classes_:
                    data[col] = int(le.transform([raw_val])[0])
                else:
                    # Value is already an integer (pre-encoded by the frontend)
                    logger.debug("Column %s value %r not in encoder classes, keeping as-is", col, raw_val)

    # 3. Build DataFrame in correct column order
    if feature_order is None:
        # Fallback: load from disk
        feature_order = load_feature_order()

    df = pd.DataFrame([data])
    df = df.reindex(columns=feature_order, fill_value=0)

    # 4. Scale numerical columns using the scaler's own feature list
    if scaler is not None:
        if hasattr(scaler, "feature_names_in_"):
            cols_to_scale = [c for c in scaler.feature_names_in_ if c in df.columns]
        else:
            # Fallback for older scikit-learn versions
            cols_to_scale = [c for c in feature_order if c in df.columns]
        df[cols_to_scale] = scaler.transform(df[cols_to_scale])

    return df


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def make_prediction(model: Any, features: np.ndarray | pd.DataFrame) -> dict[str, Any]:
    """Generate a prediction from the model.

    Args:
        model: Trained estimator with ``predict`` and
            ``predict_proba`` methods.
        features: 2-D feature array or DataFrame of shape ``(1, n_features)``.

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

    confidence_prob = probability if prediction == 1 else (1.0 - probability)

    if confidence_prob >= 0.8:
        confidence = "High"
    elif confidence_prob >= 0.5:
        confidence = "Medium"
    else:
        confidence = "Low"

    return {
        "prediction": prediction,
        "probability": round(probability, 4),
        "label": label,
        "confidence": confidence,
    }
