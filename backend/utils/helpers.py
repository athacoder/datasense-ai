"""
backend/utils/helpers.py
Shared helper functions used across services.
"""

import os
import json
import uuid
import time
import logging
from pathlib import Path
from typing import Any

import polars as pl

logger = logging.getLogger(__name__)

DATA_DIR = os.getenv("DATA_DIR", "data")
REPORTS_DIR = os.getenv("REPORTS_DIR", "reports")
CACHE_DIR = os.getenv("CACHE_DIR", "cache")


# ── Path helpers ──────────────────────────────────────────────────────────────

def session_data_dir(session_id: str) -> Path:
    """Return (and create) the data directory for a session."""
    path = Path(DATA_DIR) / "sessions" / session_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def session_report_dir(session_id: str) -> Path:
    """Return (and create) the reports directory for a session."""
    path = Path(REPORTS_DIR) / session_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def parquet_path(session_id: str, dataset_id: str, suffix: str = "cleaned") -> Path:
    """Canonical path for a cleaned parquet file."""
    return session_data_dir(session_id) / f"{dataset_id}_{suffix}.parquet"


def raw_upload_path(session_id: str, filename: str) -> Path:
    """Path where the original uploaded CSV is stored."""
    return session_data_dir(session_id) / f"raw_{filename}"


# ── Polars helpers ────────────────────────────────────────────────────────────

def load_parquet(path: str | Path) -> pl.DataFrame:
    """Load a parquet file into a Polars DataFrame."""
    return pl.read_parquet(str(path))


def save_parquet(df: pl.DataFrame, path: str | Path) -> None:
    """Save a Polars DataFrame to parquet."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(str(path))
    logger.debug("Saved parquet: %s (%d rows, %d cols)", path, df.height, df.width)


def df_to_dict_records(df: pl.DataFrame, max_rows: int = 1000) -> list[dict]:
    """
    Convert a Polars DataFrame to a list of dicts (JSON-serializable).
    Truncates to max_rows to avoid blowing up the response payload.
    """
    subset = df.head(max_rows) if df.height > max_rows else df
    # Convert to Python-native types
    return subset.to_pandas().to_dict(orient="records")


def df_sample_for_llm(df: pl.DataFrame, n_rows: int = 5) -> dict:
    """
    Build a compact metadata dict to send to the LLM — never the full dataset.
    Includes schema, summary stats, and a small sample.
    """
    sample = df.head(n_rows).to_pandas().to_dict(orient="records")
    schema = {col: str(dtype) for col, dtype in zip(df.columns, df.dtypes)}
    numeric_cols = [c for c, d in zip(df.columns, df.dtypes)
                    if d in (pl.Float32, pl.Float64, pl.Int32, pl.Int64,
                              pl.Int8, pl.Int16, pl.UInt8, pl.UInt16,
                              pl.UInt32, pl.UInt64)]
    summary = {}
    if numeric_cols:
        desc = df.select(numeric_cols).describe()
        summary = desc.to_pandas().set_index("statistic").to_dict()

    return {
        "shape": {"rows": df.height, "columns": df.width},
        "schema": schema,
        "sample_rows": sample,
        "summary_stats": summary,
        "null_counts": {c: df[c].null_count() for c in df.columns},
    }


# ── Timing helper ──────────────────────────────────────────────────────────────

class Timer:
    """Context manager for measuring elapsed time."""
    def __init__(self, label: str = ""):
        self.label = label
        self.elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start
        logger.debug("%s completed in %.3fs", self.label, self.elapsed)


# ── JSON helpers ──────────────────────────────────────────────────────────────

def safe_json_dumps(obj: Any) -> str:
    """JSON serialize with fallback for non-serializable types."""
    return json.dumps(obj, default=str)


def new_id() -> str:
    """Generate a new UUID4 string."""
    return str(uuid.uuid4())
