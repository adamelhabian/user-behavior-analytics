"""
Pydantic schemas for prediction request / response validation.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class UserFeatures(BaseModel):
    """Input schema — user behaviour features for prediction.

    All fields mirror the columns the model was trained on.
    Categorical fields accept their integer-encoded values.
    """

    device_type: int = Field(..., ge=0, description="Device type (0=Desktop, 1=Mobile, 2=Tablet)")
    user_type: int = Field(..., ge=0, description="User type (0=New, 1=Returning)")
    marketing_channel: int = Field(..., ge=0, description="Marketing channel ID")
    product_category: int = Field(..., ge=0, description="Product category ID")
    unit_price: float = Field(..., ge=0, description="Product unit price")
    quantity: int = Field(..., ge=1, description="Quantity of items")
    discount_percent: float = Field(..., ge=0, le=100, description="Discount percentage")
    discount_amount: float = Field(..., ge=0, description="Discount amount")
    revenue: float = Field(..., ge=0, description="Total revenue")
    pages_viewed: int = Field(..., ge=0, description="Number of pages viewed")
    time_on_site_sec: int = Field(..., ge=0, description="Time on site in seconds")
    added_to_cart: int = Field(..., ge=0, le=1, description="Added to cart (0/1)")
    cart_abandoned: int = Field(..., ge=0, le=1, description="Cart abandoned (0/1)")
    rating: float = Field(..., ge=0, le=5, description="Product rating (0-5)")
    review_helpful_votes: int = Field(..., ge=0, description="Helpful review votes")
    payment_method: int = Field(..., ge=0, description="Payment method ID")
    visit_day: int = Field(..., ge=1, le=31, description="Day of visit")
    visit_month: int = Field(..., ge=1, le=12, description="Month of visit")
    visit_weekday: int = Field(..., ge=0, le=6, description="Weekday of visit (0=Mon)")
    visit_season: int = Field(..., ge=0, le=3, description="Season (0-3)")
    session_duration_bucket: int = Field(..., ge=0, description="Session duration bucket ID")
    revenue_normalized: float = Field(..., ge=0, description="Normalized revenue")
    location: int = Field(..., ge=0, description="Location ID")

    model_config = {"json_schema_extra": {
        "examples": [{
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
        }],
    }}


class PredictionResponse(BaseModel):
    """Output schema — prediction result."""

    prediction: int = Field(..., description="0 = Not Purchased, 1 = Purchased")
    probability: float = Field(..., ge=0, le=1, description="Probability of purchase")
    label: str = Field(..., description="Human-readable prediction label")
    confidence: str = Field(..., description="Confidence level (Low/Medium/High)")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    version: str


class ModelInfoResponse(BaseModel):
    """Model metadata response."""

    model_type: str
    n_features: int
    feature_names: list[str]
