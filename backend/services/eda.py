"""
DataSense AI — EDA Engine
Stats computed on FULL dataset (Polars handles 500k rows fast).
Charts sampled to 50k rows max — no human can see 500k data points anyway.
Target: EDA + 3 charts in under 5 seconds for 500k rows.
"""

import logging
import time
from typing import Any, Dict, List

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl

logger = logging.getLogger(__name__)

PALETTE         = px.colors.qualitative.Set2
CHART_SAMPLE    = 50_000   # max rows to send to Plotly
CORR_MAX_COLS   = 15       # skip correlation if more columns (slow)
AUTO_CHARTS_N   = 3        # number of auto-generated charts


def generate_eda(df: pl.DataFrame) -> Dict[str, Any]:
    start = time.perf_counter()

    numeric_cols    = _numeric(df)
    cat_cols        = _categorical(df)

    null_pct = {col: round(df[col].null_count() / max(len(df), 1) * 100, 2)
                for col in df.columns}

    summary = {}
    for col in numeric_cols:
        s = df[col].drop_nulls()
        if len(s) == 0:
            continue
        summary[col] = {
            "mean":   round(float(s.mean()),   4),
            "median": round(float(s.median()), 4),
            "std":    round(float(s.std()),    4),
            "min":    round(float(s.min()),    4),
            "max":    round(float(s.max()),    4),
            "q1":     round(float(s.quantile(0.25)), 4),
            "q3":     round(float(s.quantile(0.75)), 4),
        }

    skewness = {}
    kurtosis_vals = {}
    for col in numeric_cols:
        arr = df[col].drop_nulls().to_numpy()
        if len(arr) < 4:
            continue
        skewness[col]      = round(float(_skew(arr)), 4)
        kurtosis_vals[col] = round(float(_kurt(arr)), 4)

    corr_matrix = {}
    corr_cols   = numeric_cols[:CORR_MAX_COLS]
    if len(corr_cols) > 1:
        corr_arr = df.select(corr_cols).drop_nulls().to_numpy()
        corr_np  = np.corrcoef(corr_arr.T)
        corr_matrix = {"columns": corr_cols, "matrix": np.round(corr_np, 4).tolist()}

    cardinality = {col: df[col].n_unique() for col in df.columns}

    elapsed = time.perf_counter() - start
    logger.info("EDA stats in %.2fs for %d rows", elapsed, len(df))

    return {
        "row_count":      len(df),
        "column_count":   len(df.columns),
        "null_percentages": null_pct,
        "summary_stats":  summary,
        "skewness":       skewness,
        "kurtosis":       kurtosis_vals,
        "correlations":   corr_matrix,
        "cardinality":    cardinality,
        "numeric_cols":   numeric_cols,
        "categorical_cols": cat_cols,
        "eda_time_sec":   round(elapsed, 3),
    }


def generate_charts(df: pl.DataFrame, eda: Dict[str, Any]) -> List[str]:
    """
    Generate exactly AUTO_CHARTS_N charts. Data is sampled to CHART_SAMPLE rows.
    Returns list of Plotly JSON strings.
    """
    # Sample for speed — stats were already computed on full data
    plot_df = df.sample(n=min(CHART_SAMPLE, len(df)), seed=42) if len(df) > CHART_SAMPLE else df

    numeric_cols = eda.get("numeric_cols", [])
    cat_cols     = eda.get("categorical_cols", [])
    corr         = eda.get("correlations", {})
    charts       = []

    # Chart 1 — Correlation heatmap OR histogram
    if corr.get("columns") and len(corr["columns"]) > 1:
        fig = go.Figure(go.Heatmap(
            z=corr["matrix"], x=corr["columns"], y=corr["columns"],
            colorscale="RdBu", zmid=0,
            text=[[f"{v:.2f}" for v in row] for row in corr["matrix"]],
            texttemplate="%{text}",
        ))
        fig.update_layout(title="Correlation Matrix", **_layout())
        charts.append(fig.to_json())
    elif numeric_cols:
        col  = numeric_cols[0]
        vals = plot_df[col].drop_nulls().to_list()
        fig  = px.histogram(x=vals, nbins=40, title=f"Distribution — {col}",
                            labels={"x": col}, color_discrete_sequence=["#6366F1"])
        fig.update_layout(**_layout())
        charts.append(fig.to_json())

    # Chart 2 — Bar chart (categorical × numeric)
    if cat_cols and numeric_cols:
        grp = (df.group_by(cat_cols[0])
                 .agg(pl.col(numeric_cols[0]).sum().alias("value"))
                 .sort("value", descending=True).head(12))
        fig = px.bar(
            x=grp[cat_cols[0]].to_list(), y=grp["value"].to_list(),
            title=f"{numeric_cols[0]} by {cat_cols[0]}",
            labels={"x": cat_cols[0], "y": numeric_cols[0]},
            color_discrete_sequence=["#818CF8"],
        )
        fig.update_layout(**_layout())
        charts.append(fig.to_json())
    elif numeric_cols:
        col  = numeric_cols[min(1, len(numeric_cols) - 1)]
        vals = plot_df[col].drop_nulls().to_list()
        fig  = px.box(y=vals, title=f"Boxplot — {col}",
                      labels={"y": col}, color_discrete_sequence=["#10B981"])
        fig.update_layout(**_layout())
        charts.append(fig.to_json())

    # Chart 3 — Scatter (top 2 numerics) OR pie
    if len(numeric_cols) >= 2:
        fig = px.scatter(
            x=plot_df[numeric_cols[0]].to_list(),
            y=plot_df[numeric_cols[1]].to_list(),
            title=f"{numeric_cols[0]} vs {numeric_cols[1]}",
            labels={"x": numeric_cols[0], "y": numeric_cols[1]},
            color=plot_df[cat_cols[0]].to_list() if cat_cols else None,
            opacity=0.6,
        )
        fig.update_layout(**_layout())
        charts.append(fig.to_json())
    elif cat_cols:
        vc  = df[cat_cols[0]].value_counts().sort("count", descending=True).head(8)
        fig = px.pie(names=vc[cat_cols[0]].to_list(), values=vc["count"].to_list(),
                     title=f"Share — {cat_cols[0]}",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(**_layout())
        charts.append(fig.to_json())

    logger.info("Generated %d charts", len(charts))
    return charts[:AUTO_CHARTS_N]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _numeric(df: pl.DataFrame) -> List[str]:
    return [c for c in df.columns if df[c].dtype in (
        pl.Float32, pl.Float64, pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
    )]


def _categorical(df: pl.DataFrame) -> List[str]:
    return [c for c in df.columns if df[c].dtype == pl.Utf8]


def _layout() -> Dict:
    return {
        "template":      "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor":  "rgba(0,0,0,0)",
        "font":          {"family": "Inter, sans-serif", "size": 12, "color": "#94A3B8"},
        "margin":        {"t": 48, "l": 40, "r": 20, "b": 40},
        "title_font":    {"size": 14, "color": "#E2E8F0"},
    }


def _skew(arr: np.ndarray) -> float:
    mean, std = arr.mean(), arr.std()
    if std == 0: return 0.0
    return ((arr - mean) ** 3).mean() / (std ** 3)


def _kurt(arr: np.ndarray) -> float:
    mean, std = arr.mean(), arr.std()
    if std == 0: return 0.0
    return ((arr - mean) ** 4).mean() / (std ** 4) - 3
