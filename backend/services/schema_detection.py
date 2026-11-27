"""
backend/services/schema_detection.py
Automatic schema detection engine.
Classifies each column into: numeric, categorical, datetime, currency,
boolean, percentage, text, id_column, mixed.
"""

import re
import logging
from typing import Optional

import polars as pl

logger = logging.getLogger(__name__)

# ── Column-type enum strings ───────────────────────────────────────────────────
TYPE_NUMERIC = "numeric"
TYPE_CATEGORICAL = "categorical"
TYPE_DATETIME = "datetime"
TYPE_CURRENCY = "currency"
TYPE_BOOLEAN = "boolean"
TYPE_PERCENTAGE = "percentage"
TYPE_TEXT = "text"
TYPE_ID = "id_column"
TYPE_MIXED = "mixed"

_BOOL_VALUES = frozenset(["true", "false", "yes", "no", "y", "n", "1", "0", "t", "f"])
_CURRENCY_SYMBOLS = re.compile(r"^[\$€£¥₹₩]")
_PERCENTAGE_PATTERN = re.compile(r"^\d+(\.\d+)?%$")
_ID_KEYWORDS = re.compile(r"(_id|_key|_code|^id$|^uuid|^guid)", re.IGNORECASE)


def detect_schema(df: pl.DataFrame) -> dict:
    """
    Analyse every column and return a schema report dict:
    {
      "columns": {col_name: {"detected_type": ..., "polars_dtype": ..., "nullable": ..., "unique_ratio": ...}},
      "summary": {"numeric_count": ..., "categorical_count": ..., ...}
    }
    """
    schema: dict[str, dict] = {}

    for col in df.columns:
        series = df[col]
        col_type = _classify_column(series, col)
        schema[col] = {
            "detected_type": col_type,
            "polars_dtype": str(series.dtype),
            "nullable": series.null_count() > 0,
            "null_count": series.null_count(),
            "null_pct": round(series.null_count() / max(len(series), 1) * 100, 2),
            "unique_count": series.n_unique(),
            "unique_ratio": round(series.n_unique() / max(len(series), 1), 4),
            "sample_values": _safe_sample(series, 3),
        }

    # Build summary
    type_counts: dict[str, int] = {}
    for info in schema.values():
        t = info["detected_type"]
        type_counts[t] = type_counts.get(t, 0) + 1

    return {
        "columns": schema,
        "summary": type_counts,
        "total_columns": len(schema),
    }


# ── Classification logic ───────────────────────────────────────────────────────

def _classify_column(series: pl.Series, col_name: str) -> str:
    """Determine the semantic type of a single column."""
    dtype = series.dtype

    # ── Datetime ──────────────────────────────────────────────────────────────
    if dtype in (pl.Date, pl.Datetime, pl.Time, pl.Duration):
        return TYPE_DATETIME

    # ── Boolean ───────────────────────────────────────────────────────────────
    if dtype == pl.Boolean:
        return TYPE_BOOLEAN

    # ── Numeric ───────────────────────────────────────────────────────────────
    if dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64,
                  pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
                  pl.Float32, pl.Float64):
        # Could still be ID or percentage
        if _is_id_column(series, col_name):
            return TYPE_ID
        return TYPE_NUMERIC

    # ── String-based types ────────────────────────────────────────────────────
    if dtype in (pl.Utf8, pl.String, pl.Categorical, pl.Enum):
        return _classify_string_column(series, col_name)

    return TYPE_MIXED


def _classify_string_column(series: pl.Series, col_name: str) -> str:
    """Sub-classify a string column."""
    non_null = series.drop_nulls()
    if len(non_null) == 0:
        return TYPE_TEXT

    sample = non_null.head(200).to_list()
    sample_str = [str(v).strip() for v in sample]

    # ── Boolean check ─────────────────────────────────────────────────────────
    if all(s.lower() in _BOOL_VALUES for s in sample_str if s):
        return TYPE_BOOLEAN

    # ── Currency check ────────────────────────────────────────────────────────
    currency_hits = sum(1 for s in sample_str if _CURRENCY_SYMBOLS.match(s))
    if currency_hits / max(len(sample_str), 1) > 0.7:
        return TYPE_CURRENCY

    # ── Percentage check ──────────────────────────────────────────────────────
    pct_hits = sum(1 for s in sample_str if _PERCENTAGE_PATTERN.match(s))
    if pct_hits / max(len(sample_str), 1) > 0.7:
        return TYPE_PERCENTAGE

    # ── Numeric-looking strings ───────────────────────────────────────────────
    numeric_hits = sum(1 for s in sample_str if _is_numeric_string(s))
    if numeric_hits / max(len(sample_str), 1) > 0.8:
        return TYPE_NUMERIC

    # ── ID column ─────────────────────────────────────────────────────────────
    if _is_id_column(series, col_name):
        return TYPE_ID

    # ── Datetime-parseable strings ────────────────────────────────────────────
    if _looks_like_datetime(sample_str[:20]):
        return TYPE_DATETIME

    # ── Categorical (low cardinality) vs Text (high cardinality) ─────────────
    unique_ratio = series.n_unique() / max(len(non_null), 1)
    if unique_ratio < 0.2 or series.n_unique() <= 20:
        return TYPE_CATEGORICAL

    return TYPE_TEXT


def _is_id_column(series: pl.Series, col_name: str) -> bool:
    """Heuristic: column name suggests ID AND values are (nearly) unique."""
    name_match = bool(_ID_KEYWORDS.search(col_name))
    if not name_match:
        return False
    n_unique = series.n_unique()
    n_total = max(len(series.drop_nulls()), 1)
    return n_unique / n_total > 0.95


def _is_numeric_string(s: str) -> bool:
    """Check if a string looks like a number (with optional $, commas)."""
    clean = s.replace(",", "").replace("$", "").replace("€", "").replace("£", "").strip()
    try:
        float(clean)
        return True
    except ValueError:
        return False


def _looks_like_datetime(samples: list[str]) -> bool:
    """
    Try to parse a small sample with common date formats.
    Returns True if >50% parse successfully.
    """
    from datetime import datetime
    FORMATS = [
        "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y",
        "%Y/%m/%d", "%d %b %Y", "%B %d, %Y",
        "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M",
    ]
    hits = 0
    for s in samples:
        for fmt in FORMATS:
            try:
                datetime.strptime(s.strip(), fmt)
                hits += 1
                break
            except ValueError:
                continue
    return hits / max(len(samples), 1) > 0.5


def _safe_sample(series: pl.Series, n: int) -> list:
    """Get n non-null sample values safely."""
    try:
        return series.drop_nulls().head(n).to_list()
    except Exception:
        return []
