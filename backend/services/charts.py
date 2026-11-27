"""
backend/services/charts.py
Chart generation using Plotly.
Returns charts as JSON (serialized Plotly figures) for Streamlit rendering.
Covers: histograms, bar charts, scatter, heatmaps, box plots, line, pie, trend.
"""

import logging
from typing import Optional

import polars as pl
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.utils import PlotlyJSONEncoder
import json
import numpy as np

logger = logging.getLogger(__name__)

_NUMERIC_DTYPES = (
    pl.Float32, pl.Float64, pl.Int8, pl.Int16, pl.Int32, pl.Int64,
    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
)


def fig_to_json(fig) -> dict:
    """Serialize a Plotly figure to JSON-safe dict."""
    return json.loads(json.dumps(fig.to_dict(), cls=PlotlyJSONEncoder))


def generate_all_charts(df: pl.DataFrame, eda: dict) -> dict[str, dict]:
    """
    Generate the full chart suite for a dataset.
    Returns a dict of {chart_name: plotly_json_dict}.
    """
    charts = {}
    pdf = df.to_pandas()

    num_cols = [c for c in df.columns if df[c].dtype in _NUMERIC_DTYPES]
    cat_cols = [
        c for c in df.columns
        if df[c].dtype in (pl.Utf8, pl.String, pl.Categorical)
        and df[c].n_unique() <= 30
    ]
    date_cols = [c for c in df.columns if df[c].dtype in (pl.Date, pl.Datetime)]

    # ── Missing values bar chart ──────────────────────────────────────────────
    missing = eda.get("missing_summary", [])
    if missing:
        charts["missing_values"] = _missing_bar(missing)

    # ── Correlation heatmap ───────────────────────────────────────────────────
    if len(num_cols) >= 2:
        charts["correlation_heatmap"] = _correlation_heatmap(pdf, num_cols)

    # ── Histograms for numeric columns (up to 6) ──────────────────────────────
    for col in num_cols[:6]:
        charts[f"hist_{col}"] = _histogram(pdf, col)

    # ── Box plots for numeric columns ─────────────────────────────────────────
    if num_cols:
        charts["boxplot_numeric"] = _boxplot_all_numeric(pdf, num_cols[:8])

    # ── Bar charts for categorical columns (up to 4) ──────────────────────────
    for col in cat_cols[:4]:
        charts[f"bar_{col}"] = _bar_chart(pdf, col)

    # ── Scatter plots (first two numeric cols) ────────────────────────────────
    if len(num_cols) >= 2:
        charts["scatter_top2"] = _scatter(pdf, num_cols[0], num_cols[1])

    # ── Pie chart for first categorical ──────────────────────────────────────
    if cat_cols:
        charts[f"pie_{cat_cols[0]}"] = _pie_chart(pdf, cat_cols[0])

    # ── Time series line chart ────────────────────────────────────────────────
    if date_cols and num_cols:
        charts["line_timeseries"] = _line_chart(pdf, date_cols[0], num_cols[0])

    logger.info("Generated %d charts", len(charts))
    return charts


# ── Individual chart builders ──────────────────────────────────────────────────

def _missing_bar(missing: list[dict]) -> dict:
    cols = [m["column"] for m in missing]
    pcts = [m["null_pct"] for m in missing]
    fig = px.bar(
        x=pcts, y=cols, orientation="h",
        title="Missing Values by Column (%)",
        labels={"x": "Missing %", "y": "Column"},
        color=pcts,
        color_continuous_scale="Reds",
    )
    fig.update_layout(template="plotly_dark", height=max(300, len(cols) * 30))
    return fig_to_json(fig)


def _correlation_heatmap(pdf, num_cols: list[str]) -> dict:
    corr = pdf[num_cols].corr().round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        title="Correlation Heatmap",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
    )
    fig.update_layout(template="plotly_dark", height=600)
    return fig_to_json(fig)


def _histogram(pdf, col: str) -> dict:
    fig = px.histogram(
        pdf, x=col,
        title=f"Distribution of {col}",
        marginal="box",
        nbins=30,
        opacity=0.8,
    )
    fig.update_layout(template="plotly_dark")
    return fig_to_json(fig)


def _boxplot_all_numeric(pdf, num_cols: list[str]) -> dict:
    fig = go.Figure()
    for col in num_cols:
        fig.add_trace(go.Box(y=pdf[col].dropna(), name=col, boxpoints="outliers"))
    fig.update_layout(
        title="Numeric Columns — Box Plots",
        template="plotly_dark",
        showlegend=True,
    )
    return fig_to_json(fig)


def _bar_chart(pdf, col: str, top_n: int = 15) -> dict:
    vc = pdf[col].value_counts().nlargest(top_n)
    fig = px.bar(
        x=vc.index.astype(str), y=vc.values,
        title=f"Value Counts: {col}",
        labels={"x": col, "y": "Count"},
        color=vc.values,
        color_continuous_scale="Blues",
    )
    fig.update_layout(template="plotly_dark")
    return fig_to_json(fig)


def _scatter(pdf, x: str, y: str, color_col: Optional[str] = None) -> dict:
    sample = pdf.sample(min(2000, len(pdf)), random_state=42)
    fig = px.scatter(
        sample, x=x, y=y,
        title=f"{x} vs {y}",
        opacity=0.6,
        trendline="ols",
        color=color_col,
    )
    fig.update_layout(template="plotly_dark")
    return fig_to_json(fig)


def _pie_chart(pdf, col: str, top_n: int = 10) -> dict:
    vc = pdf[col].value_counts().nlargest(top_n)
    fig = px.pie(
        names=vc.index.astype(str), values=vc.values,
        title=f"Distribution: {col}",
    )
    fig.update_layout(template="plotly_dark")
    return fig_to_json(fig)


def _line_chart(pdf, date_col: str, value_col: str) -> dict:
    try:
        plot_df = pdf[[date_col, value_col]].dropna()
        plot_df = plot_df.sort_values(date_col)
        # Resample to monthly if many rows
        if len(plot_df) > 500:
            plot_df[date_col] = plot_df[date_col].dt.to_period("M").dt.to_timestamp()
            plot_df = plot_df.groupby(date_col)[value_col].sum().reset_index()
        fig = px.line(
            plot_df, x=date_col, y=value_col,
            title=f"{value_col} Over Time",
            markers=True,
        )
        fig.update_layout(template="plotly_dark")
        return fig_to_json(fig)
    except Exception as e:
        logger.warning("Line chart failed for %s/%s: %s", date_col, value_col, e)
        return {}


def build_custom_chart(
    df: pl.DataFrame,
    chart_type: str,
    x_col: str,
    y_col: Optional[str] = None,
    color_col: Optional[str] = None,
) -> dict:
    """Build a chart from user-specified columns (used by auto-dashboard)."""
    pdf = df.to_pandas()
    try:
        if chart_type == "histogram":
            return _histogram(pdf, x_col)
        elif chart_type == "bar" and y_col:
            fig = px.bar(pdf, x=x_col, y=y_col, color=color_col,
                         title=f"{y_col} by {x_col}")
            fig.update_layout(template="plotly_dark")
            return fig_to_json(fig)
        elif chart_type == "scatter" and y_col:
            return _scatter(pdf, x_col, y_col, color_col)
        elif chart_type == "line" and y_col:
            return _line_chart(pdf, x_col, y_col)
        elif chart_type == "pie":
            return _pie_chart(pdf, x_col)
        elif chart_type == "box":
            return _boxplot_all_numeric(pdf, [x_col])
        else:
            return {}
    except Exception as e:
        logger.warning("Custom chart failed: %s", e)
        return {}
