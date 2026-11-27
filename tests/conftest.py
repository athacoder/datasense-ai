"""Pytest fixtures for DataSense AI tests."""
import io
import pytest
import polars as pl


@pytest.fixture
def sample_df():
    """A small realistic dataframe for testing."""
    return pl.DataFrame({
        "customer_id":  [1, 2, 3, 4, 5],
        "name":         ["Alice", "Bob", "Charlie", "Dave", None],
        "age":          [25, 32, None, 45, 28],
        "salary":       [50000.0, 75000.0, 62000.0, 90000.0, 55000.0],
        "department":   ["Sales", "Engineering", "Sales", "HR", "Engineering"],
        "join_date":    ["2021-01-15", "2020-06-01", "2022-03-10", "2019-11-20", "2023-01-05"],
    })


@pytest.fixture
def sample_csv_bytes(sample_df, tmp_path):
    """Write sample df to a temp CSV and return path."""
    path = tmp_path / "test.csv"
    sample_df.write_csv(str(path))
    return str(path)
