"""
DataSense AI — Analysis Routes (updated with /custom-chart endpoint)
"""

import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services import (
    session_manager, business_intelligence, anomaly_detection,
    time_series, feature_engineering, recommendation_engine,
    explainable_ai, data_lineage, performance_monitor, multi_file,
    custom_chart as custom_chart_svc,
)
from backend.models.schemas import MultiFileRequest
from backend.utils.cache import cache_get, cache_set

logger = logging.getLogger(__name__)
router = APIRouter()


def _require_session(session_id: str):
    df = session_manager.load_dataframe(session_id)
    if df is None:
        raise HTTPException(404, f"Session '{session_id}' not found or expired.")
    return df


class CustomChartRequest(BaseModel):
    description: str


# ── Core ──────────────────────────────────────────────────────────────────────

@router.get("/{session_id}/summary")
def get_summary(session_id: str):
    meta = session_manager.load_metadata(session_id)
    if not meta:
        raise HTTPException(404, "Session not found.")
    return meta

@router.get("/{session_id}/schema")
def get_schema(session_id: str):
    df = _require_session(session_id)
    return {"columns": df.columns,
            "dtypes": {c: str(df[c].dtype) for c in df.columns},
            "shape": {"rows": len(df), "columns": len(df.columns)}}

@router.get("/{session_id}/sample")
def get_sample(session_id: str, n: int = 10):
    df = _require_session(session_id)
    return {"rows": df.head(min(n, 100)).to_dicts(), "total_rows": len(df)}

# ── Custom chart ──────────────────────────────────────────────────────────────

@router.post("/{session_id}/custom-chart")
def generate_custom_chart(session_id: str, req: CustomChartRequest):
    df = _require_session(session_id)
    result = custom_chart_svc.generate_custom_chart(df, req.description)
    return result

# ── BI ────────────────────────────────────────────────────────────────────────

@router.get("/{session_id}/bi")
def get_bi(session_id: str):
    key = f"{session_id}:bi"
    cached = cache_get(key)
    if cached: return cached
    df   = _require_session(session_id)
    meta = session_manager.load_metadata(session_id)
    res  = business_intelligence.generate_bi_report(df, meta.get("eda", {}))
    cache_set(key, res, 1800)
    return res

# ── Anomalies ─────────────────────────────────────────────────────────────────

@router.get("/{session_id}/anomalies")
def get_anomalies(session_id: str):
    key = f"{session_id}:anomalies"
    cached = cache_get(key)
    if cached: return cached
    df  = _require_session(session_id)
    res = anomaly_detection.detect_anomalies(df)
    cache_set(key, res, 1800)
    return res

# ── Time series ───────────────────────────────────────────────────────────────

@router.get("/{session_id}/timeseries")
def get_ts(session_id: str):
    key = f"{session_id}:ts"
    cached = cache_get(key)
    if cached: return cached
    df  = _require_session(session_id)
    res = time_series.analyze_time_series(df)
    cache_set(key, res, 1800)
    return res

# ── Features / Recommendations / XAI ─────────────────────────────────────────

@router.get("/{session_id}/features")
def get_features(session_id: str):
    return feature_engineering.suggest_features(_require_session(session_id))

@router.get("/{session_id}/recommendations")
def get_recommendations(session_id: str):
    df   = _require_session(session_id)
    meta = session_manager.load_metadata(session_id)
    return recommendation_engine.get_recommendations(
        df, meta.get("eda", {}), meta.get("domain", {}).get("domain", "general"))

@router.get("/{session_id}/xai")
def get_xai(session_id: str):
    key = f"{session_id}:xai"
    cached = cache_get(key)
    if cached: return cached
    df  = _require_session(session_id)
    res = explainable_ai.explain_predictions(df)
    cache_set(key, res, 3600)
    return res

# ── Lineage / Performance ─────────────────────────────────────────────────────

@router.get("/{session_id}/lineage")
def get_lineage(session_id: str):
    return data_lineage.get_lineage(session_id)

@router.get("/{session_id}/performance")
def get_performance(session_id: str):
    return performance_monitor.get_metrics(session_id)

# ── Multi-file ────────────────────────────────────────────────────────────────

@router.post("/multi-file")
def multi_file_analysis(req: MultiFileRequest):
    return multi_file.analyze_multiple_files(req.session_ids, req.join_strategy)
