"""
Data processing module for the User Behavior Analytics project.

Handles loading, inspecting, cleaning, and validating the raw
e-commerce dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import (
    COLUMNS_TO_DROP,
    RAW_DATASET_PATH,
    setup_logger,
)

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# Phase 1 — Dataset Loading
# ---------------------------------------------------------------------------


def load_dataset(file_path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw CSV dataset into a DataFrame.

    Args:
        file_path: Path to the CSV file.  Defaults to the project's
            ``data/raw/Ecommerce.csv``.

    Returns:
        Raw :class:`pandas.DataFrame`.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path) if file_path else RAW_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    logger.info("Loaded dataset: %d rows × %d columns from %s", len(df), len(df.columns), path.name)
    return df


def get_dataset_information(df: pd.DataFrame) -> dict[str, Any]:
    """Return a summary report about the dataset.

    Args:
        df: Input DataFrame.

    Returns:
        Dictionary with keys ``shape``, ``columns``, ``dtypes``,
        ``statistics``, ``missing_values``, and ``memory_usage_mb``.
    """
    report: dict[str, Any] = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "statistics": df.describe(include="all").to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1_048_576, 2),
    }

    logger.info(
        "Dataset info — shape: %s, memory: %.2f MB, missing cells: %d",
        report["shape"],
        report["memory_usage_mb"],
        df.isnull().sum().sum(),
    )
    return report


# ---------------------------------------------------------------------------
# Phase 2 — Data Cleaning
# ---------------------------------------------------------------------------


def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """Detect missing values per column.

    Args:
        df: Input DataFrame.

    Returns:
        :class:`pandas.Series` mapping column names to their count of
        missing values (only columns with at least one missing value).
    """
    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if missing.empty:
        logger.info("No missing values found.")
    else:
        logger.info("Missing values detected in %d column(s).", len(missing))

    return missing


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows from the DataFrame.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with duplicates removed.
    """
    before = len(df)
    df_clean = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df_clean)

    if removed:
        logger.info("Removed %d duplicate row(s).", removed)
    else:
        logger.info("No duplicate rows found.")

    return df_clean


def _fix_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Fix / coerce data types for known columns.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with corrected types.
    """
    # Parse visit_date to datetime
    if "visit_date" in df.columns:
        df["visit_date"] = pd.to_datetime(df["visit_date"], dayfirst=True, errors="coerce")

    # Ensure numeric columns are numeric
    numeric_candidates = [
        "unit_price", "quantity", "discount_percent", "discount_amount",
        "revenue", "pages_viewed", "time_on_site_sec", "added_to_cart",
        "purchased", "cart_abandoned", "rating", "review_helpful_votes",
        "revenue_normalized", "location",
    ]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill or drop missing values using sensible defaults.

    Strategy:
        * Numerical columns → fill with median.
        * Categorical / object columns → fill with mode.
        * Remaining NaNs → drop rows.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with missing values handled.
    """
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue

        if df[col].dtype in ("float64", "int64", "float32", "int32"):
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info("Filled missing in '%s' with median (%.2f).", col, median_val)
        else:
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val.iloc[0])
                logger.info("Filled missing in '%s' with mode (%s).", col, mode_val.iloc[0])

    # Safety net – drop any rows still containing NaN
    remaining = df.isnull().sum().sum()
    if remaining:
        df = df.dropna().reset_index(drop=True)
        logger.info("Dropped remaining %d row(s) with NaN.", remaining)

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run the complete cleaning pipeline.

    Steps:
        1. Fix data types.
        2. Remove duplicates.
        3. Handle missing values.
        4. Drop identifier / leakage columns.

    Args:
        df: Raw DataFrame.

    Returns:
        Cleaned DataFrame ready for feature engineering.
    """
    logger.info("--- Starting data cleaning pipeline ---")
    df = _fix_data_types(df.copy())
    df = remove_duplicates(df)
    df = _handle_missing_values(df)

    # Drop columns that are identifiers, dates, or free text
    cols_to_drop = [c for c in COLUMNS_TO_DROP if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        logger.info("Dropped columns: %s", cols_to_drop)

    logger.info(
        "--- Cleaning complete — %d rows × %d columns ---",
        len(df), len(df.columns),
    )
    return df
