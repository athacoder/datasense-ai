"""Tests for the EDA service."""
import polars as pl
import pytest
from backend.services.eda import generate_eda, generate_charts


def test_generate_eda_structure(sample_df):
    result = generate_eda(sample_df)
    required = ["row_count", "column_count", "null_percentages",
                "summary_stats", "skewness", "correlations", "cardinality"]
    for key in required:
        assert key in result


def test_row_count(sample_df):
    result = generate_eda(sample_df)
    assert result["row_count"] == 5


def test_null_percentages(sample_df):
    result = generate_eda(sample_df)
    assert "age" in result["null_percentages"]
    assert result["null_percentages"]["age"] == 20.0  # 1 of 5 is null


def test_summary_stats_numeric(sample_df):
    result = generate_eda(sample_df)
    assert "salary" in result["summary_stats"]
    stats = result["summary_stats"]["salary"]
    assert stats["mean"] > 0
    assert stats["min"] < stats["max"]


def test_generate_charts_returns_json_strings(sample_df):
    eda = generate_eda(sample_df)
    charts = generate_charts(sample_df, eda)
    assert isinstance(charts, list)
    for chart in charts:
        assert isinstance(chart, str)
        assert len(chart) > 100  # Must be non-trivial JSON
