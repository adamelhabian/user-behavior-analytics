"""
Tests for the data processing pipeline.
"""

import pandas as pd
import pytest

from src.data_processing import (
    check_missing_values,
    clean_data,
    get_dataset_information,
    load_dataset,
    remove_duplicates,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a small DataFrame mimicking the raw dataset."""
    return pd.DataFrame({
        "customer_id": [1, 2, 3, 3],
        "session_id": [0, 1, 2, 2],
        "visit_date": ["28-11-2024", "25-09-2024", "31-05-2024", "31-05-2024"],
        "device_type": [2, 1, 0, 0],
        "user_type": [1, 0, 1, 1],
        "marketing_channel": [2, 4, 0, 0],
        "product_id": [894, 844, 865, 865],
        "product_category": [6, 2, 0, 0],
        "unit_price": [651.57, 945.27, 400.44, 400.44],
        "quantity": [1, 4, 4, 4],
        "discount_percent": [20, 15, 0, 0],
        "discount_amount": [130.31, 567.16, 0.0, 0.0],
        "revenue": [0, 0, 0, 0],
        "pages_viewed": [21, 21, 19, 19],
        "time_on_site_sec": [965, 1158, 710, 710],
        "added_to_cart": [1, 0, 1, 1],
        "purchased": [0, 0, 0, 0],
        "cart_abandoned": [1, 0, 1, 1],
        "rating": [4, 4, 4, 4],
        "review_text": ["good", "ok", "nice", "nice"],
        "review_helpful_votes": [0, 0, 0, 0],
        "payment_method": [1, 2, 2, 2],
        "visit_day": [28, 25, 31, 31],
        "visit_month": [11, 9, 5, 5],
        "visit_weekday": [3, 2, 4, 4],
        "visit_season": [0, 0, 1, 1],
        "session_duration_bucket": ["Long", "Long", "Short", "Short"],
        "revenue_normalized": [0, 0, 0, 0],
        "location": [209, 213, 10, 10],
    })


@pytest.fixture
def df_with_missing() -> pd.DataFrame:
    """DataFrame with some missing values."""
    return pd.DataFrame({
        "a": [1.0, None, 3.0],
        "b": ["x", None, "z"],
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLoadDataset:
    """Tests for load_dataset()."""

    def test_loads_real_csv(self) -> None:
        """Should load the actual Ecommerce.csv without error."""
        df = load_dataset()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_file_not_found(self) -> None:
        """Should raise FileNotFoundError for a missing file."""
        with pytest.raises(FileNotFoundError):
            load_dataset("nonexistent_file.csv")


class TestGetDatasetInformation:
    """Tests for get_dataset_information()."""

    def test_returns_expected_keys(self, sample_df: pd.DataFrame) -> None:
        report = get_dataset_information(sample_df)
        expected_keys = {"shape", "columns", "dtypes", "statistics", "missing_values", "memory_usage_mb"}
        assert expected_keys == set(report.keys())

    def test_shape_matches(self, sample_df: pd.DataFrame) -> None:
        report = get_dataset_information(sample_df)
        assert report["shape"] == sample_df.shape


class TestCheckMissingValues:
    """Tests for check_missing_values()."""

    def test_no_missing(self, sample_df: pd.DataFrame) -> None:
        result = check_missing_values(sample_df)
        assert result.empty

    def test_detects_missing(self, df_with_missing: pd.DataFrame) -> None:
        result = check_missing_values(df_with_missing)
        assert "a" in result.index
        assert "b" in result.index


class TestRemoveDuplicates:
    """Tests for remove_duplicates()."""

    def test_removes_duplicates(self, sample_df: pd.DataFrame) -> None:
        cleaned = remove_duplicates(sample_df)
        assert len(cleaned) == 3  # row 3 and 4 are duplicates

    def test_no_duplicates(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3]})
        cleaned = remove_duplicates(df)
        assert len(cleaned) == 3


class TestCleanData:
    """Tests for the full clean_data() pipeline."""

    def test_drops_identifier_columns(self, sample_df: pd.DataFrame) -> None:
        cleaned = clean_data(sample_df)
        for col in ("customer_id", "session_id", "product_id", "visit_date", "review_text"):
            assert col not in cleaned.columns

    def test_no_duplicates_after_clean(self, sample_df: pd.DataFrame) -> None:
        cleaned = clean_data(sample_df)
        assert cleaned.duplicated().sum() == 0

    def test_output_is_dataframe(self, sample_df: pd.DataFrame) -> None:
        cleaned = clean_data(sample_df)
        assert isinstance(cleaned, pd.DataFrame)
