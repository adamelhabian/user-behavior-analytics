"""
Utility functions and configuration constants for the
User Behavior Analytics project.
"""

import logging
import os
from pathlib import Path


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
RAW_DATASET_PATH: Path = DATA_RAW_DIR / "Ecommerce.csv"

# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------

TARGET_COLUMN: str = "purchased"

# Columns to drop before modelling (identifiers / leakage / free-text)
COLUMNS_TO_DROP: list[str] = [
    "customer_id",
    "session_id",
    "product_id",
    "visit_date",
    "review_text",
]

# Categorical columns that need encoding
CATEGORICAL_COLUMNS: list[str] = [
    "device_type",
    "user_type",
    "marketing_channel",
    "product_category",
    "payment_method",
    "visit_season",
    "session_duration_bucket",
]

# Numerical columns that need scaling
NUMERICAL_COLUMNS: list[str] = [
    "unit_price",
    "quantity",
    "discount_percent",
    "discount_amount",
    "revenue",
    "pages_viewed",
    "time_on_site_sec",
    "added_to_cart",
    "cart_abandoned",
    "rating",
    "review_helpful_votes",
    "visit_day",
    "visit_month",
    "visit_weekday",
    "revenue_normalized",
    "location",
]

# Model training
TEST_SIZE: float = 0.2
RANDOM_STATE: int = 42

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create and configure a logger.

    Args:
        name: Logger name (typically ``__name__``).
        level: Logging level. Defaults to ``logging.INFO``.

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def ensure_directory(path: Path) -> Path:
    """Create a directory (and parents) if it does not exist.

    Args:
        path: Directory path to create.

    Returns:
        The same path that was passed in.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path
