"""
DataSense AI — Multi-File Analytics (Feature 15)
Loads multiple session dataframes, auto-detects join keys, merges them,
and runs a comparative analysis.
"""

import logging
from typing import Any, Dict, List, Optional

import polars as pl

from backend.services import session_manager

logger = logging.getLogger(__name__)


def analyze_multiple_files(session_ids: List[str], join_strategy: str = "auto") -> Dict[str, Any]:
    """
    Load frames from multiple sessions, detect common columns, join them,
    and return a combined analysis summary.
    """
    if len(session_ids) < 2:
        return {"error": "At least 2 session IDs are required for multi-file analysis."}

    frames: Dict[str, pl.DataFrame] = {}
    for sid in session_ids:
        df = session_manager.load_dataframe(sid)
        if df is None:
            return {"error": f"Session {sid} not found. Please upload all files first."}
        info = session_manager.get_session_info(sid)
        label = info["filename"] if info else sid[:8]
        frames[label] = df

    labels = list(frames.keys())
    dfs = list(frames.values())

    # Detect common columns
    common_cols = set(dfs[0].columns)
    for df in dfs[1:]:
        common_cols &= set(df.columns)
    common_cols = list(common_cols)

    # Find best join key: common column with high cardinality
    join_key = _find_join_key(dfs, common_cols)

    comparison = _shape_comparison(frames)
    column_overlap = _column_overlap_report(frames)
    merged_summary = None

    if join_key and join_strategy != "none":
        try:
            how = "inner" if join_strategy == "auto" else join_strategy
            merged = dfs[0]
            for df in dfs[1:]:
                suffix = f"_{labels[dfs.index(df)]}"
                merged = merged.join(df, on=join_key, how=how, suffix=suffix)
            merged_summary = {
                "join_key": join_key,
                "strategy": how,
                "merged_rows": len(merged),
                "merged_columns": len(merged.columns),
                "column_names": merged.columns[:20],
            }
        except Exception as exc:
            logger.warning("Join failed: %s", exc)
            merged_summary = {"error": str(exc)}

    return {
        "files_loaded": len(frames),
        "file_labels": labels,
        "common_columns": common_cols,
        "join_key_detected": join_key,
        "comparison": comparison,
        "column_overlap": column_overlap,
        "merged_summary": merged_summary,
    }


def _find_join_key(dfs: List[pl.DataFrame], common_cols: List[str]) -> Optional[str]:
    """Pick the common column with highest cardinality as the join key."""
    if not common_cols:
        return None
    best_col = None
    best_score = 0
    for col in common_cols:
        try:
            n_unique = dfs[0][col].n_unique()
            ratio = n_unique / max(len(dfs[0]), 1)
            if ratio > best_score:
                best_score = ratio
                best_col = col
        except Exception:
            continue
    return best_col


def _shape_comparison(frames: Dict[str, pl.DataFrame]) -> List[Dict]:
    return [
        {
            "file": label,
            "rows": len(df),
            "columns": len(df.columns),
            "col_names": df.columns[:10],
        }
        for label, df in frames.items()
    ]


def _column_overlap_report(frames: Dict[str, pl.DataFrame]) -> Dict[str, Any]:
    all_cols: Dict[str, List[str]] = {}
    for label, df in frames.items():
        for col in df.columns:
            all_cols.setdefault(col, []).append(label)

    shared = {col: files for col, files in all_cols.items() if len(files) > 1}
    unique = {col: files[0] for col, files in all_cols.items() if len(files) == 1}

    return {
        "shared_columns": shared,
        "unique_columns": unique,
        "shared_count": len(shared),
        "unique_count": len(unique),
    }
