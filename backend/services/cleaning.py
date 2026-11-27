"""
DataSense AI — Data Cleaning Engine
Runs a deterministic cleaning pipeline on a Polars DataFrame.
Every transformation is recorded for the lineage system.
"""

import logging
import re
import time
from typing import Any, Dict, List, Tuple

import polars as pl
import numpy as np

logger = logging.getLogger(__name__)


def clean_dataframe(
    df: pl.DataFrame, session_id: str
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """
    Full cleaning pipeline. Returns (cleaned_df, cleaning_report).
    Pipeline order matters — do not re-order without understanding dependencies.
    """
    start = time.perf_counter()
    rows_before = len(df)
    cols_modified: List[str] = []
    transformations: List[str] = []
    nulls_filled = 0
    outliers_flagged = 0

    # ── 1. Normalise column names ─────────────────────────────────────────────
    df, renamed = _normalise_column_names(df)
    if renamed:
        transformations.append(f"Renamed columns: {renamed}")
        cols_modified.extend(renamed.values())

    # ── 2. Remove fully empty rows ────────────────────────────────────────────
    original_len = len(df)
    df = df.filter(~pl.all_horizontal(pl.all().is_null()))
    empty_rows = original_len - len(df)
    if empty_rows:
        transformations.append(f"Removed {empty_rows} fully empty rows")

    # ── 3. Remove duplicate rows ──────────────────────────────────────────────
    pre_dup = len(df)
    df = df.unique()
    dups_removed = pre_dup - len(df)
    if dups_removed:
        transformations.append(f"Removed {dups_removed} duplicate rows")

    # ── 4. Trim whitespace from string columns ────────────────────────────────
    str_cols = [c for c in df.columns if df[c].dtype == pl.Utf8]
    for col in str_cols:
        df = df.with_columns(pl.col(col).str.strip_chars())

    # ── 5. Standardise string capitalisation (title-case categoricals) ────────
    for col in str_cols:
        unique_ratio = df[col].n_unique() / max(len(df), 1)
        if unique_ratio < 0.1:  # Low-cardinality → categorical → title-case
            df = df.with_columns(pl.col(col).str.to_titlecase())
            if col not in cols_modified:
                cols_modified.append(col)

    # ── 6. Fill missing values ────────────────────────────────────────────────
    numeric_cols = [
        c for c in df.columns
        if df[c].dtype in (
            pl.Float32, pl.Float64, pl.Int8, pl.Int16, pl.Int32, pl.Int64,
            pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
        )
    ]
    for col in numeric_cols:
        null_count = df[col].null_count()
        if null_count > 0:
            median_val = df[col].drop_nulls().median()
            if median_val is not None:
                df = df.with_columns(pl.col(col).fill_null(median_val))
                nulls_filled += null_count
                cols_modified.append(col)

    for col in str_cols:
        null_count = df[col].null_count()
        if null_count > 0:
            # Mode fill for categoricals
            mode_vals = df[col].drop_nulls().value_counts().sort("count", descending=True)
            if len(mode_vals) > 0:
                mode_val = mode_vals[col][0]
                df = df.with_columns(pl.col(col).fill_null(mode_val))
                nulls_filled += null_count
                cols_modified.append(col)

    if nulls_filled:
        transformations.append(f"Filled {nulls_filled} missing values (median/mode)")

    # ── 7. Fix date columns stored as strings ─────────────────────────────────
    df, date_cols_fixed = _fix_date_columns(df)
    if date_cols_fixed:
        transformations.append(f"Parsed date columns: {date_cols_fixed}")
        cols_modified.extend(date_cols_fixed)

    # ── 8. Outlier detection (flag, don't remove) ─────────────────────────────
    df, outlier_count = _flag_outliers(df, numeric_cols)
    outliers_flagged = outlier_count
    if outlier_count:
        transformations.append(f"Flagged {outlier_count} outlier rows via IQR")

    # ── 9. Fix malformed numeric strings (e.g. "$1,234.56") ──────────────────
    df = _clean_numeric_strings(df)

    rows_after = len(df)
    elapsed = time.perf_counter() - start

    report = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_removed": rows_before - rows_after,
        "duplicates_removed": dups_removed,
        "columns_modified": list(set(cols_modified)),
        "nulls_filled": nulls_filled,
        "outliers_flagged": outliers_flagged,
        "transformations": transformations,
        "cleaning_time_sec": round(elapsed, 3),
    }
    logger.info("Cleaning done in %.2fs — %d rows remaining", elapsed, rows_after)
    return df, report


# ── Helpers ───────────────────────────────────────────────────────────────────

def _normalise_column_names(df: pl.DataFrame) -> Tuple[pl.DataFrame, Dict[str, str]]:
    """Convert 'Customer Name' → 'customer_name' for all columns."""
    renamed = {}
    new_names = []
    for col in df.columns:
        clean = re.sub(r"[^\w\s]", "", col)           # remove punctuation
        clean = re.sub(r"\s+", "_", clean.strip())    # spaces → underscores
        clean = clean.lower()
        clean = re.sub(r"_+", "_", clean)             # collapse double underscores
        clean = clean.strip("_")
        if clean != col:
            renamed[col] = clean
        new_names.append(clean)
    if renamed:
        df = df.rename(dict(zip(df.columns, new_names)))
    return df, renamed


def _fix_date_columns(df: pl.DataFrame) -> Tuple[pl.DataFrame, List[str]]:
    """Attempt to parse string columns that look like dates."""
    date_formats = [
        "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y",
        "%Y-%m-%d %H:%M:%S", "%d-%m-%Y",
    ]
    fixed = []
    for col in df.columns:
        if df[col].dtype != pl.Utf8:
            continue
        # Sample check: does 80%+ of non-null values look like a date?
        sample = df[col].drop_nulls().head(20).to_list()
        if not sample:
            continue
        for fmt in date_formats:
            try:
                parsed = pl.Series(sample).str.strptime(pl.Date, fmt, strict=False)
                success = parsed.drop_nulls().len()
                if success / len(sample) > 0.8:
                    df = df.with_columns(
                        pl.col(col).str.strptime(pl.Date, fmt, strict=False)
                    )
                    fixed.append(col)
                    break
            except Exception:
                continue
    return df, fixed


def _flag_outliers(
    df: pl.DataFrame, numeric_cols: List[str]
) -> Tuple[pl.DataFrame, int]:
    """
    Add a boolean column 'is_outlier' using IQR method.
    Rows are flagged, NOT removed — the analyst decides what to do.
    """
    if not numeric_cols:
        return df, 0

    outlier_mask = pl.lit(False)
    for col in numeric_cols[:10]:  # Cap at 10 columns for performance
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        if q1 is None or q3 is None:
            continue
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        col_mask = (pl.col(col) < lower) | (pl.col(col) > upper)
        outlier_mask = outlier_mask | col_mask

    df = df.with_columns(outlier_mask.alias("is_outlier"))
    count = df["is_outlier"].sum()
    return df, int(count)


def _clean_numeric_strings(df: pl.DataFrame) -> pl.DataFrame:
    """Strip currency symbols and commas from numeric-looking string columns."""
    for col in df.columns:
        if df[col].dtype != pl.Utf8:
            continue
        sample = df[col].drop_nulls().head(10).to_list()
        if not sample:
            continue
        # Check if values look like "$1,234.56" or "1,234"
        numeric_like = sum(
            1 for v in sample
            if re.match(r"^[\$£€]?[\d,]+\.?\d*%?$", str(v).strip())
        )
        if numeric_like / len(sample) > 0.7:
            df = df.with_columns(
                pl.col(col)
                .str.replace_all(r"[\$£€,%]", "")
                .str.strip_chars()
                .cast(pl.Float64, strict=False)
            )
    return df
