"""
FastAPI application entry point for the User Behavior Analytics API.

Serves the ML prediction endpoint and the static frontend.
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.routes.prediction import router as prediction_router, set_model
from backend.schemas.prediction import HealthResponse
from backend.services.ml_service import (
    load_saved_model,
    load_scaler,
    load_encoders,
    load_feature_order,
)

# ---------------------------------------------------------------------------
# Lifespan — load model once at startup
# ---------------------------------------------------------------------------

_model = None
_scaler = None
_encoders = None
_feature_order = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML model, scaler, encoders and feature order on startup."""
    global _model, _scaler, _encoders, _feature_order
    try:
        _model = load_saved_model()
        _scaler = load_scaler()
        _encoders = load_encoders()
        _feature_order = load_feature_order()
        set_model(_model, _scaler, _encoders, _feature_order)
        print("[INFO] Model, scaler, encoders and feature order loaded successfully.")
    except FileNotFoundError as exc:
        print(f"[WARNING] {exc} -- predictions will be unavailable until the model is trained.")
    yield


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="User Behavior Analytics API",
    description="Predict e-commerce user purchase behavior using Machine Learning.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow frontend to talk to the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_model=HealthResponse, summary="Health check")
async def root() -> HealthResponse:
    """API health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=_model is not None,
        version="1.0.0",
    )


app.include_router(prediction_router, tags=["Prediction"])

# ---------------------------------------------------------------------------
# Serve frontend static files
# ---------------------------------------------------------------------------

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
