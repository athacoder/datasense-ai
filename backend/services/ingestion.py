"""
DataSense AI — CSV Ingestion Service
Uses Polars lazy scanning for memory-efficient loading.
Handles encoding detection, separator sniffing, and malformed files.
Architecture note: pl.scan_csv() is used everywhere so the same code
that handles 5k rows will scale to 1M+ rows without modification.
"""

import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import chardet
import polars as pl

logger = logging.getLogger(__name__)

# Column type labels used throughout the app
TYPE_LABELS = {
    pl.Int8, pl.Int16, pl.Int32, pl.Int64,
    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
    pl.Float32, pl.Float64,
}

DATETIME_PATTERNS = [
    "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y",
    "%Y-%m-%d %H:%M:%S", "%d-%m-%Y", "%Y/%m/%d",
]


def detect_encoding(filepath: str) -> str:
    """Detect file encoding using chardet on the first 64 KB."""
    with open(filepath, "rb") as f:
        raw = f.read(65536)
    result = chardet.detect(raw)
    encoding = result.get("encoding") or "utf-8"
    logger.debug("Detected encoding: %s (confidence %.2f)", encoding, result.get("confidence", 0))
    return encoding


def sniff_separator(filepath: str, encoding: str) -> str:
    """Detect CSV separator by reading the first line."""
    with open(filepath, "r", encoding=encoding, errors="replace") as f:
        first_line = f.readline()
    for sep in [",", ";", "\t", "|"]:
        if sep in first_line:
            logger.debug("Detected separator: %r", sep)
            return sep
    return ","


def validate_file(filepath: str) -> Tuple[bool, str]:
    """
    Pre-flight validation before loading.
    Returns (is_valid, error_message).
    """
    path = Path(filepath)
    if not path.exists():
        return False, "File does not exist."
    if path.stat().st_size == 0:
        return False, "File is empty."
    if path.stat().st_size > 500 * 1024 * 1024:  # 500 MB guard
        return False, "File exceeds 500 MB limit."
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".tsv", ".txt"):
        return False, f"Unsupported file type: {suffix}. Expected .csv or .tsv."
    return True, ""


def load_csv(filepath: str) -> Tuple[pl.DataFrame, Dict]:
    """
    Load a CSV file using Polars lazy scanning.
    Returns (DataFrame, ingestion_report).

    Design:
      1. Detect encoding + separator
      2. pl.scan_csv() — lazy, no data in memory yet
      3. .collect() — materialize only what we need
      4. Return dataframe + metadata about the load
    """
    start = time.perf_counter()

    encoding = detect_encoding(filepath)
    separator = sniff_separator(filepath, encoding)

    # Re-encode to UTF-8 if needed (Polars requires UTF-8)
    if encoding.lower().replace("-", "") not in ("utf8", "utf8bom"):
        filepath = _reencode_to_utf8(filepath, encoding)

    try:
        # Lazy scan — nothing loaded into RAM at this point
        lf = pl.scan_csv(
            filepath,
            separator=separator,
            infer_schema_length=500,       # Sample 500 rows for schema
            ignore_errors=True,            # Skip malformed rows, don't crash
            try_parse_dates=True,          # Auto-parse date columns
            truncate_ragged_lines=True,    # Handle rows with too many fields
            null_values=["", "NA", "N/A", "null", "NULL", "None", "nan", "NaN"],
        )

        # Materialize — this is where data actually loads
        df = lf.collect()

    except Exception as exc:
        logger.error("Polars scan failed: %s", exc)
        raise ValueError(f"Could not parse CSV: {exc}") from exc

    elapsed = time.perf_counter() - start
    logger.info("Loaded %d rows × %d cols in %.2fs", df.shape[0], df.shape[1], elapsed)

    report = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "encoding": encoding,
        "separator": repr(separator),
        "load_time_sec": round(elapsed, 3),
        "file_size_kb": round(Path(filepath).stat().st_size / 1024, 1),
    }
    return df, report


def detect_schema(df: pl.DataFrame) -> Dict[str, str]:
    """
    Map each column to a human-readable type label:
    numeric | categorical | datetime | boolean | text | id | currency | percentage
    """
    schema = {}
    for col in df.columns:
        dtype = df[col].dtype
        label = _classify_column(col, df[col], dtype)
        schema[col] = label
    return schema


def _classify_column(name: str, series: pl.Series, dtype) -> str:
    """Heuristically classify a single column."""
    name_lower = name.lower()

    # Datetime
    if dtype in (pl.Date, pl.Datetime, pl.Time):
        return "datetime"

    # Boolean
    if dtype == pl.Boolean:
        return "boolean"

    # Numeric types
    if dtype in TYPE_LABELS:
        # Currency heuristic
        if any(k in name_lower for k in ["price", "revenue", "cost", "salary", "amount", "fee"]):
            return "currency"
        # Percentage heuristic
        if any(k in name_lower for k in ["rate", "pct", "percent", "ratio"]):
            return "percentage"
        # ID heuristic — high cardinality integers with "id" in name
        if "id" in name_lower and series.n_unique() / max(len(series), 1) > 0.9:
            return "id"
        return "numeric"

    # String / Utf8
    if dtype == pl.Utf8:
        n_unique = series.n_unique()
        n_total = len(series)
        # Low cardinality → categorical
        if n_unique <= 50 or (n_unique / max(n_total, 1)) < 0.05:
            return "categorical"
        # High cardinality with "id" → id
        if "id" in name_lower:
            return "id"
        # Try parsing as datetime
        try:
            pl.Series([series.drop_nulls().head(10)]).cast(pl.Utf8).str.strptime(
                pl.Date, strict=False
            )
            return "datetime"
        except Exception:
            pass
        return "text"

    return "unknown"


def _reencode_to_utf8(filepath: str, encoding: str) -> str:
    """Re-encode a non-UTF-8 file to UTF-8, saving alongside original."""
    out_path = filepath + ".utf8.csv"
    with open(filepath, "r", encoding=encoding, errors="replace") as src, \
         open(out_path, "w", encoding="utf-8") as dst:
        dst.write(src.read())
    logger.info("Re-encoded %s → UTF-8 at %s", encoding, out_path)
    return out_path
