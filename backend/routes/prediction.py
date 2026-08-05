"""
Prediction API routes.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.schemas.prediction import (
    ModelInfoResponse,
    PredictionResponse,
    UserFeatures,
)
from fastapi.responses import JSONResponse
import pandas as pd
from pathlib import Path
from backend.services.ml_service import (
    format_response,
    make_prediction,
    validate_input,
)

router = APIRouter()

# These are injected at startup by main.py
_model = None
_scaler = None
_encoders = None
_feature_order = None


def set_model(model, scaler, encoders=None, feature_order=None) -> None:
    """Inject the loaded model, scaler, encoders and feature order into the route module.

    Called once during application startup from :mod:`backend.main`.
    """
    global _model, _scaler, _encoders, _feature_order
    _model = model
    _scaler = scaler
    _encoders = encoders or {}
    _feature_order = feature_order


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict user purchase behaviour",
)
async def predict(features: UserFeatures) -> PredictionResponse:
    """Accept user features and return a purchase prediction.

    Args:
        features: Validated user behaviour data.

    Returns:
        Prediction result with probability and confidence.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    try:
        input_data = features.model_dump()
        prepared = validate_input(
            input_data,
            scaler=_scaler,
            encoders=_encoders,
            feature_order=_feature_order,
        )
        result = make_prediction(_model, prepared)
        response = format_response(result["prediction"], result["probability"])
        return PredictionResponse(**response)

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    "/model-info",
    summary="Get model parameters and metadata",
)
async def model_info():
    """Return weights, intercept, and scaling parameters for the frontend."""
    if _model is None or _scaler is None:
        raise HTTPException(status_code=503, detail="Model/Scaler not loaded.")

    feature_order = _feature_order
    if feature_order is None:
        raise HTTPException(status_code=503, detail="Feature order not loaded.")

    # Check if the model supports coef_/intercept_ (linear models only)
    if not hasattr(_model, "coef_") or not hasattr(_model, "intercept_"):
        raise HTTPException(
            status_code=400,
            detail=f"Model type '{type(_model).__name__}' does not expose coef_/intercept_. "
                   f"The model-info endpoint only works with linear models.",
        )

    # Build scaler lookup for the columns the scaler was trained on
    scaler_feature_names = (
        list(_scaler.feature_names_in_)
        if hasattr(_scaler, "feature_names_in_")
        else []
    )

    features = []

    for i, col in enumerate(feature_order):
        is_scaled = col in scaler_feature_names
        mean = 0.0
        scale = 1.0
        if is_scaled:
            idx = scaler_feature_names.index(col)
            mean = float(_scaler.mean_[idx])
            scale = float(_scaler.scale_[idx])

        weight = float(_model.coef_[0][i])

        features.append({
            "name": col,
            "weight": weight,
            "is_scaled": is_scaled,
            "mean": mean,
            "scale": scale
        })

    return {
        "intercept": float(_model.intercept_[0]),
        "features": features
    }

@router.get("/data", summary="Get dataset sample")
async def get_data():
    """Return a sample of the raw dataset for the frontend table."""
    data_path = Path(__file__).parent.parent.parent / "data" / "raw" / "Ecommerce.csv"
    if not data_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = pd.read_csv(data_path).head(100)
    # Fill NAs to avoid JSON serialization errors
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64']:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    # Drop useless cols
    useless_columns = ["customer_id", "session_id", "product_id", "visit_date", "review_text"]
    leakage_columns = ["revenue", "revenue_normalized", "review_helpful_votes", "cart_abandoned"]
    columns_to_drop = [col for col in useless_columns + leakage_columns if col in df.columns]
    df = df.drop(columns=columns_to_drop)

    return JSONResponse(content=df.to_dict(orient="records"))
