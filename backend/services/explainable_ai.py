"""
DataSense AI — Explainable AI / SHAP (Feature 18)
Trains a quick Random Forest on the data and uses SHAP to explain feature importance.
Generates a SHAP summary chart and natural language explanation.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import plotly.graph_objects as go
import polars as pl

logger = logging.getLogger(__name__)


def explain_predictions(df: pl.DataFrame) -> Dict[str, Any]:
    """
    1. Auto-select a numeric target column
    2. Prepare features (numeric only)
    3. Train a quick Random Forest
    4. Compute SHAP values
    5. Return feature importances + chart + explanation
    """
    try:
        import shap
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import LabelEncoder
    except ImportError:
        return {"error": "SHAP or scikit-learn not installed.", "chart": None}

    numeric_cols = [
        c for c in df.columns
        if df[c].dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32)
        and c != "is_outlier"
    ]

    if len(numeric_cols) < 2:
        return {
            "error": "Need at least 2 numeric columns for XAI analysis.",
            "chart": None,
        }

    # Use last numeric col as target, rest as features
    target_col = numeric_cols[-1]
    feature_cols = numeric_cols[:-1][:10]  # Cap features at 10

    sub = df.select(feature_cols + [target_col]).drop_nulls()
    if len(sub) < 20:
        return {"error": "Not enough rows for XAI (need ≥ 20).", "chart": None}

    # Sample for speed (max 2000 rows for SHAP)
    sample_size = min(2000, len(sub))
    sub = sub.sample(n=sample_size, seed=42)

    X = sub.select(feature_cols).to_numpy()
    y = sub[target_col].to_numpy()

    # Train a quick Random Forest
    model = RandomForestRegressor(n_estimators=50, max_depth=6, random_state=42, n_jobs=-1)
    model.fit(X, y)

    # SHAP values via TreeExplainer (fast for tree models)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Mean absolute SHAP value per feature
    mean_shap = np.abs(shap_values).mean(axis=0)
    feature_importance = sorted(
        zip(feature_cols, mean_shap.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )

    # Build Plotly bar chart
    feat_names = [f[0] for f in feature_importance]
    feat_vals = [round(f[1], 4) for f in feature_importance]

    fig = go.Figure(go.Bar(
        x=feat_vals[::-1],
        y=feat_names[::-1],
        orientation="h",
        marker_color="#6366F1",
    ))
    fig.update_layout(
        title=f"SHAP Feature Importance → Target: {target_col}",
        xaxis_title="Mean |SHAP value|",
        yaxis_title="Feature",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"t": 50, "l": 120, "r": 20, "b": 40},
    )

    # Natural language explanation
    top3 = feature_importance[:3]
    explanation = (
        f"The model predicts '{target_col}' using {len(feature_cols)} features. "
        f"The most influential features are: "
        + ", ".join(f"'{n}' (impact={v:.3f})" for n, v in top3)
        + ". Higher SHAP values mean the feature has more influence on predictions."
    )

    return {
        "target_column": target_col,
        "feature_columns": feature_cols,
        "feature_importance": [{"feature": f, "shap_value": v} for f, v in feature_importance],
        "chart": fig.to_json(),
        "explanation": explanation,
        "model_type": "Random Forest (50 trees, max_depth=6)",
        "sample_size": sample_size,
    }
