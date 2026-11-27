"""Tests for the ingestion service."""
import polars as pl
import pytest
from backend.services.ingestion import (
    detect_encoding, detect_schema, load_csv, sniff_separator, validate_file
)


def test_validate_file_missing(tmp_path):
    ok, err = validate_file(str(tmp_path / "nonexistent.csv"))
    assert not ok
    assert "does not exist" in err


def test_validate_file_empty(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("")
    ok, err = validate_file(str(p))
    assert not ok
    assert "empty" in err.lower()


def test_load_csv(sample_csv_bytes):
    df, report = load_csv(sample_csv_bytes)
    assert df.shape[0] == 5
    assert "rows" in report
    assert report["rows"] == 5


def test_detect_encoding(sample_csv_bytes):
    enc = detect_encoding(sample_csv_bytes)
    assert isinstance(enc, str)
    assert len(enc) > 0


def test_detect_schema(sample_df):
    schema = detect_schema(sample_df)
    assert "salary" in schema
    assert schema["salary"] in ("numeric", "currency")
    assert "department" in schema
    assert schema["department"] == "categorical"


def test_sniff_separator(tmp_path):
    p = tmp_path / "semicolon.csv"
    p.write_text("a;b;c\n1;2;3\n")
    sep = sniff_separator(str(p), "utf-8")
    assert sep == ";"
