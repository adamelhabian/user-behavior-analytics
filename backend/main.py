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
from backend.services.ml_service import load_saved_model, load_scaler

# ---------------------------------------------------------------------------
# Lifespan — load model once at startup
# ---------------------------------------------------------------------------

_model = None
_scaler = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML model and scaler on startup."""
    global _model, _scaler
    try:
        _model = load_saved_model()
        _scaler = load_scaler()
        set_model(_model, _scaler)
        print("[INFO] Model and scaler loaded successfully.")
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
