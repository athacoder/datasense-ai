"""
DataSense AI — AI Recommendation Engine (Feature 2)
Detects what analytical techniques are suitable for the dataset.
"""

import logging
from typing import Any, Dict, List

import polars as pl

logger = logging.getLogger(__name__)


def get_recommendations(df: pl.DataFrame, eda: Dict, domain: str) -> Dict[str, Any]:
    """Return a list of analytical recommendations with confidence scores."""
    recommendations = []
    numeric_cols = [c for c in df.columns if df[c].dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32)]
    cat_cols = [c for c in df.columns if df[c].dtype == pl.Utf8]
    date_cols = [c for c in df.columns if df[c].dtype in (pl.Date, pl.Datetime)]
    n = len(df)

    # Clustering / Segmentation
    if len(numeric_cols) >= 2 and n >= 50:
        recommendations.append({
            "technique": "Customer / Data Segmentation (K-Means Clustering)",
            "confidence": 0.85,
            "reason": f"Dataset has {len(numeric_cols)} numeric features — ideal for K-Means or DBSCAN clustering to identify natural groups.",
            "columns_needed": numeric_cols[:4],
            "icon": "🔵",
        })

    # Time Series Forecasting
    if date_cols and numeric_cols:
        recommendations.append({
            "technique": "Time Series Forecasting",
            "confidence": 0.90,
            "reason": f"Date column '{date_cols[0]}' detected with numeric targets — suitable for Prophet, ARIMA, or XGBoost time series models.",
            "columns_needed": [date_cols[0]] + numeric_cols[:2],
            "icon": "📈",
        })

    # Churn Prediction
    churn_signals = ["active", "churn", "status", "cancelled", "subscription", "customer"]
    if any(s in " ".join(df.columns).lower() for s in churn_signals):
        recommendations.append({
            "technique": "Churn Prediction",
            "confidence": 0.80,
            "reason": "Columns suggest customer lifecycle data — suitable for binary churn classification (Logistic Regression, Random Forest).",
            "columns_needed": [c for c in df.columns if any(s in c.lower() for s in churn_signals)][:3],
            "icon": "🔴",
        })

    # Fraud Detection
    if domain == "finance" or "transaction" in " ".join(df.columns).lower():
        recommendations.append({
            "technique": "Fraud / Anomaly Detection",
            "confidence": 0.75,
            "reason": "Financial transaction data detected — Isolation Forest or Autoencoder can flag suspicious patterns.",
            "columns_needed": numeric_cols[:4],
            "icon": "🚨",
        })

    # Regression / Price Prediction
    price_cols = [c for c in numeric_cols if any(k in c.lower() for k in ["price", "revenue", "sales", "salary", "cost"])]
    if price_cols and len(numeric_cols) >= 3:
        recommendations.append({
            "technique": "Regression / Value Prediction",
            "confidence": 0.82,
            "reason": f"'{price_cols[0]}' appears to be a continuous target — suitable for XGBoost, Linear Regression, or LightGBM.",
            "columns_needed": [price_cols[0]] + numeric_cols[:3],
            "icon": "💰",
        })

    # NLP / Text Analysis
    text_cols = [c for c in df.columns if df[c].dtype == pl.Utf8 and df[c].drop_nulls().head(5).map_elements(lambda x: len(str(x))).mean() > 30]
    if text_cols:
        recommendations.append({
            "technique": "Text Analysis / Sentiment Analysis",
            "confidence": 0.70,
            "reason": f"Long text detected in '{text_cols[0]}' — suitable for sentiment analysis, topic modelling, or NER.",
            "columns_needed": text_cols[:2],
            "icon": "💬",
        })

    # Sort by confidence
    recommendations.sort(key=lambda x: x["confidence"], reverse=True)

    return {
        "recommendations": recommendations,
        "total": len(recommendations),
        "top_recommendation": recommendations[0]["technique"] if recommendations else "Exploratory Data Analysis",
    }
