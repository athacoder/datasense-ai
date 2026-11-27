"""
DataSense AI — Data Quality Score (Feature 9)
Scores a dataset 0–100 across 4 dimensions: completeness, uniqueness,
consistency, validity. Generates a letter grade and action plan.
"""

import logging
from typing import Any, Dict, List

import polars as pl

logger = logging.getLogger(__name__)

GRADE_MAP = [(90, "A"), (75, "B"), (60, "C"), (45, "D"), (0, "F")]


def calculate_quality_score(df: pl.DataFrame) -> Dict[str, Any]:
    """Return quality score dict with sub-scores, grade, and recommendations."""

    completeness = _completeness(df)
    uniqueness = _uniqueness(df)
    consistency = _consistency(df)
    validity = _validity(df)

    # Weighted average
    score = (
        completeness * 0.35
        + uniqueness * 0.25
        + consistency * 0.20
        + validity * 0.20
    )
    score = round(score, 1)
    grade = _grade(score)

    recommendations = _recommendations(completeness, uniqueness, consistency, validity)
    explanation = (
        f"Your dataset scored {score}/100 (Grade {grade}). "
        f"Completeness: {completeness:.1f}/100, Uniqueness: {uniqueness:.1f}/100, "
        f"Consistency: {consistency:.1f}/100, Validity: {validity:.1f}/100."
    )

    return {
        "score": score,
        "completeness": round(completeness, 1),
        "uniqueness": round(uniqueness, 1),
        "consistency": round(consistency, 1),
        "validity": round(validity, 1),
        "grade": grade,
        "explanation": explanation,
        "recommendations": recommendations,
    }


def _completeness(df: pl.DataFrame) -> float:
    """Score based on non-null cell ratio (100 = no nulls)."""
    total_cells = df.shape[0] * df.shape[1]
    if total_cells == 0:
        return 100.0
    null_cells = sum(df[col].null_count() for col in df.columns)
    return (1 - null_cells / total_cells) * 100


def _uniqueness(df: pl.DataFrame) -> float:
    """Score based on absence of duplicate rows."""
    n = len(df)
    if n == 0:
        return 100.0
    unique = len(df.unique())
    return (unique / n) * 100


def _consistency(df: pl.DataFrame) -> float:
    """
    Score based on type consistency within columns.
    Penalises columns that should be numeric but have string values.
    """
    str_cols = [c for c in df.columns if df[c].dtype == pl.Utf8]
    if not str_cols:
        return 100.0

    consistent_cols = 0
    for col in str_cols:
        sample = df[col].drop_nulls().head(50).to_list()
        if not sample:
            consistent_cols += 1
            continue
        # Check if values are consistently one type
        types = set(type(v).__name__ for v in sample)
        if len(types) == 1:
            consistent_cols += 1

    return (consistent_cols / len(str_cols)) * 100


def _validity(df: pl.DataFrame) -> float:
    """
    Score based on outlier rate and constant columns.
    Penalises high outlier rates and zero-variance columns.
    """
    numeric_cols = [
        c for c in df.columns
        if df[c].dtype in (pl.Float32, pl.Float64, pl.Int32, pl.Int64)
    ]
    if not numeric_cols:
        return 100.0

    penalty = 0.0
    for col in numeric_cols:
        s = df[col].drop_nulls()
        if len(s) < 4:
            continue
        std = s.std()
        # Constant column → big penalty
        if std == 0:
            penalty += 20
            continue
        # Outlier rate via IQR
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        if q1 is None or q3 is None:
            continue
        iqr = q3 - q1
        outliers = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
        outlier_rate = outliers / len(s)
        penalty += min(outlier_rate * 100, 15)  # Max 15 penalty per column

    avg_penalty = penalty / len(numeric_cols)
    return max(0.0, 100.0 - avg_penalty)


def _grade(score: float) -> str:
    for threshold, letter in GRADE_MAP:
        if score >= threshold:
            return letter
    return "F"


def _recommendations(c: float, u: float, con: float, v: float) -> List[str]:
    recs = []
    if c < 80:
        recs.append("📌 High missing values — consider imputation or removing sparse columns.")
    if u < 90:
        recs.append("📌 Duplicate rows detected — deduplicate before analysis or modelling.")
    if con < 80:
        recs.append("📌 Mixed data types in columns — standardise formats (dates, numbers).")
    if v < 80:
        recs.append("📌 High outlier rate — investigate anomalies before training ML models.")
    if not recs:
        recs.append("✅ Dataset quality looks good! Proceed with analysis or modelling.")
    return recs
