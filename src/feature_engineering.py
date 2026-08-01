"""
Feature engineering module for the User Behavior Analytics project.

Transforms the cleaned dataset into model-ready features through
encoding, scaling, and derived feature creation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils import (
    CATEGORICAL_COLUMNS,
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    NUMERICAL_COLUMNS,
    TARGET_COLUMN,
    ensure_directory,
    setup_logger,
)

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def encode_categorical_features(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """Encode categorical columns using :class:`LabelEncoder`.

    Already-numeric columns are left unchanged.

    Args:
        df: Input DataFrame.
        columns: Column names to encode.  Defaults to
            :data:`CATEGORICAL_COLUMNS`.

    Returns:
        Tuple of (encoded DataFrame, dict of fitted encoders keyed
        by column name).
    """
    df = df.copy()
    columns = columns or [c for c in CATEGORICAL_COLUMNS if c in df.columns]
    encoders: dict[str, LabelEncoder] = {}

    for col in columns:
        if col not in df.columns:
            continue

        if not pd.api.types.is_numeric_dtype(df[col]):
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
            logger.info("Label-encoded column '%s' (%d classes).", col, len(le.classes_))
        else:
            logger.info("Column '%s' already numeric — skipped encoding.", col)

    return df, encoders


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------


def scale_features(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> tuple[pd.DataFrame, StandardScaler]:
    """Apply standard scaling (z-score) to numerical columns.

    Args:
        df: Input DataFrame.
        columns: Column names to scale.  Defaults to
            :data:`NUMERICAL_COLUMNS`.

    Returns:
        Tuple of (scaled DataFrame, fitted :class:`StandardScaler`).
    """
    df = df.copy()
    columns = columns or [c for c in NUMERICAL_COLUMNS if c in df.columns]

    scaler = StandardScaler()
    df[columns] = scaler.fit_transform(df[columns])
    logger.info("Scaled %d numerical column(s).", len(columns))

    return df, scaler


# ---------------------------------------------------------------------------
# New Features
# ---------------------------------------------------------------------------


def create_new_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features that may boost model performance.

    New features:
        * ``engagement_score`` — pages_viewed × time_on_site_sec
        * ``discount_ratio`` — discount_amount / (unit_price × quantity + 1)
        * ``revenue_per_page`` — revenue / (pages_viewed + 1)
        * ``is_high_value`` — 1 if revenue > median, else 0

    Args:
        df: Input DataFrame (pre-scaling).

    Returns:
        DataFrame with additional feature columns.
    """
    df = df.copy()

    if "pages_viewed" in df.columns and "time_on_site_sec" in df.columns:
        df["engagement_score"] = df["pages_viewed"] * df["time_on_site_sec"]

    if "discount_amount" in df.columns and "unit_price" in df.columns and "quantity" in df.columns:
        df["discount_ratio"] = df["discount_amount"] / (df["unit_price"] * df["quantity"] + 1)

    if "revenue" in df.columns and "pages_viewed" in df.columns:
        df["revenue_per_page"] = df["revenue"] / (df["pages_viewed"] + 1)

    if "revenue" in df.columns:
        median_revenue = df["revenue"].median()
        df["is_high_value"] = (df["revenue"] > median_revenue).astype(int)

    new_cols = [c for c in ("engagement_score", "discount_ratio", "revenue_per_page", "is_high_value") if c in df.columns]
    logger.info("Created %d new feature(s): %s", len(new_cols), new_cols)

    return df


# ---------------------------------------------------------------------------
# Prepare final training data
# ---------------------------------------------------------------------------


def prepare_training_data(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    save: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Run the full feature-engineering pipeline and return X, y.

    Steps:
        1. Create new features.
        2. Encode categorical columns.
        3. Scale numerical columns.
        4. Separate features (X) and target (y).
        5. Optionally save processed data and artefacts.

    Args:
        df: Cleaned DataFrame.
        target: Name of the target column.
        save: If ``True``, persist processed CSV and fitted
            scaler / encoders to disk.

    Returns:
        Tuple of (features DataFrame, target Series).
    """
    logger.info("--- Starting feature engineering pipeline ---")

    # 1. New features (before scaling)
    df = create_new_features(df)

    # 2. Encode categoricals
    df, encoders = encode_categorical_features(df)

    # 3. Separate target before scaling
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in DataFrame.")

    y = df[target].copy()
    X = df.drop(columns=[target])

    # 4. Scale numericals
    num_cols = [c for c in NUMERICAL_COLUMNS if c in X.columns]
    # Also scale newly created numeric features
    new_num_cols = [c for c in ("engagement_score", "discount_ratio", "revenue_per_page") if c in X.columns]
    all_num_cols = num_cols + new_num_cols

    scaler = StandardScaler()
    X[all_num_cols] = scaler.fit_transform(X[all_num_cols])
    logger.info("Scaled %d numerical column(s).", len(all_num_cols))

    # 5. Save artefacts
    if save:
        ensure_directory(DATA_PROCESSED_DIR)
        ensure_directory(MODELS_DIR)

        processed_path = DATA_PROCESSED_DIR / "processed_data.csv"
        pd.concat([X, y], axis=1).to_csv(processed_path, index=False)
        logger.info("Saved processed data to %s", processed_path)

        joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
        if encoders:
            joblib.dump(encoders, MODELS_DIR / "encoders.joblib")
        logger.info("Saved scaler and encoders.")

    logger.info(
        "--- Feature engineering complete — X: %s, y: %s ---",
        X.shape, y.shape,
    )
    return X, y
