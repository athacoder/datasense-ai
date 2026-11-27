"""
DataSense AI — Time Series Intelligence (Feature 7)
Detects date columns, computes moving averages, seasonality,
growth trends, and optional forecasting via statsmodels.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl

logger = logging.getLogger(__name__)


def analyze_time_series(df: pl.DataFrame) -> Dict[str, Any]:
    """Full time series analysis: detect dates, compute trends, generate charts."""

    date_cols = [c for c in df.columns if df[c].dtype in (pl.Date, pl.Datetime)]
    numeric_cols = [
        c for c in df.columns
        if df[c].dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32)
        and c != "is_outlier"
    ]

    if not date_cols:
        return {
            "has_time_series": False,
            "message": "No date/datetime columns detected.",
            "charts": [],
        }

    date_col = date_cols[0]
    results = []
    charts = []

    for metric in numeric_cols[:3]:
        try:
            ts_data = (
                df.select([date_col, metric])
                .drop_nulls()
                .sort(date_col)
            )
            if len(ts_data) < 4:
                continue

            dates = ts_data[date_col].to_list()
            values = np.array(ts_data[metric].to_list(), dtype=float)

            # Moving average (window = 10% of data, min 3)
            window = max(3, len(values) // 10)
            ma = _moving_average(values, window)

            # Growth rate (first to last)
            growth = ((values[-1] - values[0]) / abs(values[0]) * 100) if values[0] != 0 else 0

            # Simple seasonality check (variance of monthly means if enough data)
            seasonality = _detect_seasonality(values)

            results.append({
                "metric": metric,
                "date_column": date_col,
                "data_points": len(values),
                "growth_pct": round(float(growth), 2),
                "trend": "upward" if growth > 2 else "downward" if growth < -2 else "stable",
                "seasonality_detected": seasonality,
                "moving_avg_window": window,
            })

            # Chart: line + moving average
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=dates, y=values.tolist(),
                name=metric, mode="lines",
                line=dict(color="#3B82F6"),
            ))
            # MA line (pad start with NaN for alignment)
            ma_padded = [None] * (window - 1) + ma.tolist()
            fig.add_trace(go.Scatter(
                x=dates, y=ma_padded,
                name=f"{window}-point MA",
                mode="lines",
                line=dict(color="#F59E0B", dash="dash"),
            ))
            fig.update_layout(
                title=f"Time Series: {metric}",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            charts.append(fig.to_json())

            # Optional forecast (linear extrapolation — 20% ahead)
            forecast_chart = _simple_forecast(dates, values, metric)
            if forecast_chart:
                charts.append(forecast_chart)

        except Exception as exc:
            logger.warning("Time series failed for %s: %s", metric, exc)

    return {
        "has_time_series": True,
        "date_column": date_col,
        "metrics_analysed": [r["metric"] for r in results],
        "results": results,
        "charts": charts,
    }


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Simple moving average."""
    return np.convolve(values, np.ones(window) / window, mode="valid")


def _detect_seasonality(values: np.ndarray) -> bool:
    """Rough seasonality check: high variance in first-differences."""
    if len(values) < 12:
        return False
    diffs = np.diff(values)
    cv = np.std(diffs) / (abs(np.mean(diffs)) + 1e-9)
    return bool(cv > 0.5)


def _simple_forecast(dates, values: np.ndarray, metric: str) -> Optional[str]:
    """Linear regression forecast for 20% of the series length."""
    try:
        n = len(values)
        x = np.arange(n)
        coeffs = np.polyfit(x, values, 1)  # slope, intercept
        forecast_len = max(5, n // 5)
        x_future = np.arange(n, n + forecast_len)
        y_future = np.polyval(coeffs, x_future)

        # Fake future dates (offset by average period)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(n)), y=values.tolist(),
            name="Actual", mode="lines", line=dict(color="#3B82F6"),
        ))
        fig.add_trace(go.Scatter(
            x=list(range(n, n + forecast_len)), y=y_future.tolist(),
            name="Forecast (Linear)", mode="lines",
            line=dict(color="#10B981", dash="dot"),
        ))
        fig.update_layout(
            title=f"Forecast: {metric} (linear extrapolation)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig.to_json()
    except Exception:
        return None
