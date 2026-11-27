"""
DataSense AI — Anomaly Detection System (Feature 4)
Uses Isolation Forest + IQR + Z-score to detect anomalies.
Returns flagged rows + charts.
"""

import logging
from typing import Any, Dict, List

import numpy as np
import plotly.express as px
import polars as pl
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def detect_anomalies(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Run anomaly detection on numeric columns.
    Returns count, flagged rows, method, charts, and summary.
    """
    numeric_cols = [
        c for c in df.columns
        if df[c].dtype in (pl.Float32, pl.Float64, pl.Int32, pl.Int64, pl.UInt32, pl.UInt64)
        and c != "is_outlier"
    ]

    if not numeric_cols:
        return {
            "total_anomalies": 0,
            "anomaly_rows": [],
            "method": "N/A",
            "charts": [],
            "summary": "No numeric columns found for anomaly detection.",
        }

    # Use up to 10 numeric columns
    feature_cols = numeric_cols[:10]
    sub_df = df.select(feature_cols).drop_nulls()

    if len(sub_df) < 10:
        return {
            "total_anomalies": 0,
            "anomaly_rows": [],
            "method": "Insufficient data",
            "charts": [],
            "summary": "Not enough rows for anomaly detection.",
        }

    # ── Isolation Forest ──────────────────────────────────────────────────────
    X = sub_df.to_numpy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(
        n_estimators=100,
        contamination=0.05,  # Expect ~5% anomalies
        random_state=42,
        n_jobs=-1,
    )
    predictions = iso.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
    scores = iso.score_samples(X_scaled)

    anomaly_mask = predictions == -1
    n_anomalies = int(anomaly_mask.sum())

    # Add anomaly flag and score back to sub_df
    sub_df = sub_df.with_columns([
        pl.Series("anomaly_flag", anomaly_mask),
        pl.Series("anomaly_score", scores),
    ])

    # Get top anomaly rows for display
    anomaly_rows = (
        sub_df.filter(pl.col("anomaly_flag"))
        .sort("anomaly_score")
        .head(20)
        .drop("anomaly_flag")
        .to_dicts()
    )

    # ── Charts ────────────────────────────────────────────────────────────────
    charts = []

    # Scatter plot of first two features coloured by anomaly
    if len(feature_cols) >= 2:
        col_x, col_y = feature_cols[0], feature_cols[1]
        fig = px.scatter(
            x=sub_df[col_x].to_list(),
            y=sub_df[col_y].to_list(),
            color=["Anomaly" if f else "Normal" for f in anomaly_mask.tolist()],
            color_discrete_map={"Anomaly": "#EF4444", "Normal": "#3B82F6"},
            title=f"Anomaly Detection: {col_x} vs {col_y}",
            labels={"x": col_x, "y": col_y, "color": "Status"},
            template="plotly_dark",
        )
        charts.append(fig.to_json())

    # Anomaly score distribution
    fig2 = px.histogram(
        x=scores.tolist(),
        nbins=40,
        title="Anomaly Score Distribution (lower = more anomalous)",
        labels={"x": "Anomaly Score", "y": "Count"},
        color_discrete_sequence=["#F59E0B"],
        template="plotly_dark",
    )
    charts.append(fig2.to_json())

    summary = (
        f"Detected {n_anomalies} anomalies ({n_anomalies/max(len(sub_df),1)*100:.1f}% of data) "
        f"using Isolation Forest across {len(feature_cols)} numeric features."
    )

    return {
        "total_anomalies": n_anomalies,
        "anomaly_rows": anomaly_rows,
        "method": "Isolation Forest (contamination=5%)",
        "charts": charts,
        "summary": summary,
    }
