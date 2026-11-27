"""Tests for the cleaning service."""
import polars as pl
import pytest
from backend.services.cleaning import (
    clean_dataframe, _normalise_column_names, _flag_outliers
)


def test_normalise_column_names():
    df = pl.DataFrame({"Customer Name": [1], "Order ID": [2]})
    df2, renamed = _normalise_column_names(df)
    assert "customer_name" in df2.columns
    assert "order_id" in df2.columns


def test_clean_removes_duplicates():
    df = pl.DataFrame({
        "a": [1, 1, 2],
        "b": ["x", "x", "y"],
    })
    cleaned, report = clean_dataframe(df, "test_session")
    assert cleaned.shape[0] == 2
    assert report["duplicates_removed"] == 1


def test_clean_fills_nulls(sample_df):
    cleaned, report = clean_dataframe(sample_df, "test_session")
    # No nulls should remain in numeric columns
    numeric_cols = [c for c in cleaned.columns if cleaned[c].dtype in (pl.Float64, pl.Int64, pl.Int32)]
    for col in numeric_cols:
        assert cleaned[col].null_count() == 0


def test_outlier_flagging():
    # Create a series with obvious outliers
    df = pl.DataFrame({"val": [1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 100.0]})
    result, count = _flag_outliers(df, ["val"])
    assert count > 0
    assert "is_outlier" in result.columns


def test_clean_report_keys(sample_df):
    _, report = clean_dataframe(sample_df, "test_session")
    required_keys = ["rows_before", "rows_after", "nulls_filled", "duplicates_removed", "transformations"]
    for key in required_keys:
        assert key in report
