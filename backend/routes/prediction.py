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
from backend.services.ml_service import (
    format_response,
    make_prediction,
    validate_input,
)

router = APIRouter()

# These are injected at startup by main.py
_model = None
_scaler = None


def set_model(model, scaler) -> None:
    """Inject the loaded model and scaler into the route module.

    Called once during application startup from :mod:`backend.main`.
    """
    global _model, _scaler
    _model = model
    _scaler = scaler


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
        prepared = validate_input(input_data, scaler=_scaler)
        result = make_prediction(_model, prepared)
        response = format_response(result["prediction"], result["probability"])
        return PredictionResponse(**response)

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Get model metadata",
)
async def model_info() -> ModelInfoResponse:
    """Return metadata about the currently loaded model."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    return ModelInfoResponse(
        model_type=type(_model).__name__,
        n_features=_model.n_features_in_,
        feature_names=(
            _model.feature_names_in_.tolist()
            if hasattr(_model, "feature_names_in_")
            else []
        ),
    )
