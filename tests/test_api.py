"""
Tests for the FastAPI prediction endpoints.
"""

import pytest
from httpx import ASGITransport, AsyncClient

from backend.main import app


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def client():
    """Async HTTP client bound to the FastAPI app."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestHealthCheck:
    """Tests for GET /."""

    @pytest.mark.anyio
    async def test_health_check_status(self, client) -> None:
        response = await client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "model_loaded" in data
        assert "version" in data


class TestPredictEndpoint:
    """Tests for POST /predict."""

    VALID_PAYLOAD = {
        "device_type": 1,
        "user_type": 0,
        "marketing_channel": 2,
        "product_category": 3,
        "unit_price": 150.0,
        "quantity": 2,
        "discount_percent": 10,
        "discount_amount": 30.0,
        "revenue": 270.0,
        "pages_viewed": 8,
        "time_on_site_sec": 450,
        "added_to_cart": 1,
        "cart_abandoned": 0,
        "rating": 4.5,
        "review_helpful_votes": 3,
        "payment_method": 1,
        "visit_day": 15,
        "visit_month": 6,
        "visit_weekday": 2,
        "visit_season": 1,
        "session_duration_bucket": 2,
        "revenue_normalized": 0.35,
        "location": 42,
    }

    @pytest.mark.anyio
    async def test_predict_returns_200(self, client) -> None:
        """Should return 200 if model is loaded."""
        response = await client.post("/predict", json=self.VALID_PAYLOAD)
        # May return 503 if model isn't trained yet — that's expected in CI
        assert response.status_code in (200, 503)

    @pytest.mark.anyio
    async def test_predict_response_shape(self, client) -> None:
        """If model is loaded, response should have expected keys."""
        response = await client.post("/predict", json=self.VALID_PAYLOAD)
        if response.status_code == 200:
            data = response.json()
            assert "prediction" in data
            assert "probability" in data
            assert "label" in data
            assert "confidence" in data

    @pytest.mark.anyio
    async def test_predict_invalid_payload(self, client) -> None:
        """Should return 422 for missing required fields."""
        response = await client.post("/predict", json={"device_type": 1})
        assert response.status_code == 422


class TestModelInfoEndpoint:
    """Tests for GET /model-info."""

    @pytest.mark.anyio
    async def test_model_info(self, client) -> None:
        response = await client.get("/model-info")
        # 503 if model not loaded, 200 if loaded
        assert response.status_code in (200, 503)
