"""
DataSense AI — AI Query Suggestion System (Feature 14)
Generates contextual query suggestions after upload.
"""

import logging
from typing import List

import polars as pl

logger = logging.getLogger(__name__)


def get_suggestions(df: pl.DataFrame, domain: str = "general") -> List[str]:
    """Return contextual query suggestions based on dataset structure."""
    suggestions = []
    numeric_cols = [c for c in df.columns if df[c].dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32) and c != "is_outlier"]
    cat_cols = [c for c in df.columns if df[c].dtype == pl.Utf8]
    date_cols = [c for c in df.columns if df[c].dtype in (pl.Date, pl.Datetime)]

    # Generic always-relevant suggestions
    suggestions.append("What are the most important insights from this dataset?")
    suggestions.append("Show me the overall data quality summary.")
    suggestions.append("Which columns have the most missing values?")

    if numeric_cols:
        col = numeric_cols[0]
        suggestions.append(f"What is the average {col}?")
        suggestions.append(f"Show top 10 rows by {col}.")
        if len(numeric_cols) >= 2:
            suggestions.append(f"Find correlations between {numeric_cols[0]} and {numeric_cols[1]}.")

    if cat_cols:
        col = cat_cols[0]
        suggestions.append(f"Which {col} has the highest {numeric_cols[0] if numeric_cols else 'count'}?")
        suggestions.append(f"Show the distribution of {col}.")

    if date_cols:
        suggestions.append(f"Show the trend of {numeric_cols[0] if numeric_cols else 'records'} over time.")
        suggestions.append("Which month/year had the highest values?")

    suggestions.append("Detect any anomalies or unusual patterns.")
    suggestions.append("What machine learning models would work best with this data?")
    suggestions.append("Explain this dataset like I'm a beginner.")

    # Domain-specific suggestions
    domain_extras = {
        "retail": ["Which product category generates the most revenue?", "Who are the top customers?"],
        "finance": ["What is the profit margin trend?", "Identify the highest cost centres."],
        "hr": ["What is the salary distribution by department?", "Which team has the highest attrition?"],
        "healthcare": ["What are the most common diagnoses?", "Show patient age distribution."],
        "sales": ["Which sales rep closed the most deals?", "What is the average deal size?"],
    }
    suggestions.extend(domain_extras.get(domain, []))

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for s in suggestions:
        if s not in seen:
            seen.add(s)
            unique.append(s)

    return unique[:12]  # Return max 12 suggestions
