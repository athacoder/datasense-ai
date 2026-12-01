"""DataSense AI — Insight Generation"""

import json
import logging
import os
from typing import Any, Dict, List

import polars as pl

logger = logging.getLogger(__name__)


def _client():
    from openai import OpenAI
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise ValueError("OPENAI_API_KEY not configured.")
    return OpenAI(api_key=key)


def generate_insights(df: pl.DataFrame, eda: Dict[str, Any], domain: str = "general") -> List[Dict]:
    insights = []
    insights += _null_insights(eda)
    insights += _distribution_insights(eda)
    insights += _correlation_insights(eda)
    insights += _cardinality_insights(eda)
    insights += _outlier_insights(df)
    insights += _skewness_insights(eda)

    if os.getenv("OPENAI_API_KEY", "").strip():
        try:
            insights += _ai_insights(df, eda, domain)
        except Exception as exc:
            logger.warning("AI insights skipped: %s", exc)

    _W = {"high": 3, "medium": 2, "low": 1}
    insights.sort(key=lambda x: _W.get(x.get("importance", "low"), 0), reverse=True)
    for i, ins in enumerate(insights, 1):
        ins["rank"] = i
    return insights[:15]


def _null_insights(eda):
    out = []
    null_pct = eda.get("null_percentages", {})
    high = [(c, p) for c, p in null_pct.items() if p > 20]
    if high:
        cols = ", ".join(f"{c} ({p:.1f}%)" for c, p in high[:3])
        out.append({"insight": f"High missing data in: {cols}. Consider imputation.",
                    "importance": "high", "category": "Data Quality"})
    if sum(null_pct.values()) == 0:
        out.append({"insight": "Dataset is complete — no missing values across all columns.",
                    "importance": "medium", "category": "Data Quality"})
    return out


def _distribution_insights(eda):
    out = []
    for col, s in list(eda.get("summary_stats", {}).items())[:3]:
        mean, median, std = s.get("mean", 0), s.get("median", 0), s.get("std", 0)
        if mean != 0 and abs(mean - median) / abs(mean) > 0.15:
            d = "right" if mean > median else "left"
            out.append({"insight": f"'{col}' is {d}-skewed (mean={mean:.2f}, median={median:.2f}).",
                        "importance": "medium", "category": "Distribution"})
        if mean != 0 and std / abs(mean) > 1:
            out.append({"insight": f"'{col}' has high variability (CV={std/abs(mean):.2f}), suggesting diverse sub-groups.",
                        "importance": "medium", "category": "Variability"})
    return out


def _correlation_insights(eda):
    corr = eda.get("correlations", {})
    cols, matrix = corr.get("columns", []), corr.get("matrix", [])
    if not cols or not matrix:
        return []
    pairs = [(cols[i], cols[j], matrix[i][j])
             for i in range(len(cols)) for j in range(i+1, len(cols))
             if abs(matrix[i][j]) >= 0.7]
    if pairs:
        p = pairs[0]
        d = "positive" if p[2] > 0 else "negative"
        return [{"insight": f"Strong {d} correlation ({p[2]:.2f}) between '{p[0]}' and '{p[1]}'.",
                 "importance": "high", "category": "Correlation"}]
    return [{"insight": "No strong correlations detected — features appear largely independent.",
             "importance": "low", "category": "Correlation"}]


def _cardinality_insights(eda):
    out = []
    card = eda.get("cardinality", {})
    n = eda.get("row_count", 1)
    high = [(c, v) for c, v in card.items() if v/n > 0.9 and n > 10]
    if high:
        out.append({"insight": f"Near-unique columns ({', '.join(c for c,_ in high[:2])}) are likely IDs — exclude from ML features.",
                    "importance": "medium", "category": "Feature Engineering"})
    const = [c for c, v in card.items() if v == 1]
    if const:
        out.append({"insight": f"Constant columns ({', '.join(const[:3])}) carry no information and should be dropped.",
                    "importance": "high", "category": "Data Quality"})
    return out


def _outlier_insights(df):
    if "is_outlier" not in df.columns:
        return []
    count = int(df["is_outlier"].sum())
    pct   = count / max(len(df), 1) * 100
    if count == 0:
        return [{"insight": "No outliers detected via IQR method.", "importance": "low", "category": "Outliers"}]
    return [{"insight": f"{count} rows ({pct:.1f}%) flagged as outliers via IQR.",
             "importance": "high" if pct > 5 else "medium", "category": "Outliers"}]


def _skewness_insights(eda):
    highly = [(c, v) for c, v in eda.get("skewness", {}).items() if abs(v) > 1]
    if highly:
        col, val = highly[0]
        return [{"insight": f"'{col}' is highly skewed (skewness={val:.2f}). Log transform may help.",
                 "importance": "medium", "category": "Transformation"}]
    return []


def _ai_insights(df, eda, domain):
    ctx = {
        "rows": eda["row_count"], "columns": eda["column_count"], "domain": domain,
        "top_stats": {k: v for k, v in list(eda["summary_stats"].items())[:3]},
        "null_pct":  {k: v for k, v in eda["null_percentages"].items() if v > 0},
        "col_sample": df.columns[:8],
    }
    prompt = (
        f"You are a senior data analyst. Given dataset metadata:\n{json.dumps(ctx)}\n\n"
        f"Generate exactly 4 concise actionable insights. "
        f"Return as JSON array only: "
        f'[{{"insight":"...","importance":"high|medium|low","category":"..."}}]'
    )
    resp = _client().chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4, max_tokens=600,
    )
    text = resp.choices[0].message.content.strip()
    import re as _re
    text = _re.sub(r"^```[a-z]*\n?", "", text)
    text = _re.sub(r"\n?```$", "", text)
    return json.loads(text.strip())
