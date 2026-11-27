"""
DataSense AI — Feature Engineering Suggestions (Feature 10)
Analyses columns and recommends derived, interaction, and time features.
"""

import logging
from typing import Any, Dict, List

import polars as pl

logger = logging.getLogger(__name__)


def suggest_features(df: pl.DataFrame) -> Dict[str, Any]:
    """Return a list of feature engineering suggestions with rationale."""
    suggestions = []

    numeric_cols = [c for c in df.columns if df[c].dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32) and c != "is_outlier"]
    cat_cols = [c for c in df.columns if df[c].dtype == pl.Utf8]
    date_cols = [c for c in df.columns if df[c].dtype in (pl.Date, pl.Datetime)]

    # Date-derived features
    for col in date_cols:
        suggestions.append({
            "feature": f"{col}_year, {col}_month, {col}_day_of_week",
            "type": "Time Features",
            "from_column": col,
            "rationale": f"Extracting year/month/day-of-week from '{col}' captures seasonality patterns.",
            "code_hint": f"df['{col}'].dt.year(), .dt.month(), .dt.weekday()",
            "priority": "high",
        })
        suggestions.append({
            "feature": f"{col}_is_weekend",
            "type": "Behavior Feature",
            "from_column": col,
            "rationale": "Weekend flag can reveal different behaviour patterns in retail, finance, and operations data.",
            "code_hint": f"df['{col}'].dt.weekday() >= 5",
            "priority": "medium",
        })

    # Interaction features (pair of numerics)
    if len(numeric_cols) >= 2:
        c1, c2 = numeric_cols[0], numeric_cols[1]
        suggestions.append({
            "feature": f"{c1}_x_{c2}",
            "type": "Interaction Feature",
            "from_column": f"{c1}, {c2}",
            "rationale": f"Multiplicative interaction between '{c1}' and '{c2}' may capture combined effects.",
            "code_hint": f"df['{c1}'] * df['{c2}']",
            "priority": "medium",
        })
        suggestions.append({
            "feature": f"{c1}_ratio_{c2}",
            "type": "Derived Feature",
            "from_column": f"{c1}, {c2}",
            "rationale": f"Ratio of '{c1}' to '{c2}' normalises scale differences (e.g., revenue per unit).",
            "code_hint": f"df['{c1}'] / (df['{c2}'] + 1e-9)",
            "priority": "high",
        })

    # Binning / Bucketing
    for col in numeric_cols[:2]:
        suggestions.append({
            "feature": f"{col}_bucket",
            "type": "Binned Feature",
            "from_column": col,
            "rationale": f"Binning '{col}' into quartile buckets converts continuous to ordinal — useful for tree models.",
            "code_hint": f"pd.qcut(df['{col}'], q=4, labels=['Q1','Q2','Q3','Q4'])",
            "priority": "medium",
        })

    # High cardinality encoding
    for col in cat_cols:
        n_unique = df[col].n_unique()
        if n_unique > 20:
            suggestions.append({
                "feature": f"{col}_encoded",
                "type": "Encoding",
                "from_column": col,
                "rationale": f"'{col}' has {n_unique} unique values — target encoding or embeddings recommended over one-hot.",
                "code_hint": "Use target encoding: df.groupby(col)[target].mean()",
                "priority": "high",
            })
        elif 2 <= n_unique <= 20:
            suggestions.append({
                "feature": f"{col}_ohe",
                "type": "Encoding",
                "from_column": col,
                "rationale": f"One-hot encode '{col}' ({n_unique} categories) for linear models.",
                "code_hint": f"pd.get_dummies(df['{col}'], prefix='{col}')",
                "priority": "low",
            })

    # Log transform for skewed numerics
    skewed = [c for c in numeric_cols if df[c].min() and df[c].min() > 0][:2]
    for col in skewed:
        suggestions.append({
            "feature": f"log_{col}",
            "type": "Transformation",
            "from_column": col,
            "rationale": f"Log transform of '{col}' reduces right-skew — improves linear model performance.",
            "code_hint": f"np.log1p(df['{col}'])",
            "priority": "medium",
        })

    # Sort by priority
    _priority_order = {"high": 0, "medium": 1, "low": 2}
    suggestions.sort(key=lambda x: _priority_order.get(x["priority"], 3))

    return {
        "suggestions": suggestions,
        "total": len(suggestions),
        "summary": f"Found {len(suggestions)} feature engineering opportunities across {len(df.columns)} columns.",
    }
