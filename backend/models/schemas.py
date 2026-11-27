"""
DataSense AI — Pydantic Schemas
All request/response models for FastAPI routes.
"""

from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


# ── Upload ────────────────────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    session_id: str
    filename: str
    rows: int
    columns: int
    file_size_kb: float
    schema: Dict[str, str]          # column -> detected type
    message: str


# ── Analysis ─────────────────────────────────────────────────────────────────

class EDAResponse(BaseModel):
    session_id: str
    row_count: int
    column_count: int
    null_percentages: Dict[str, float]
    summary_stats: Dict[str, Any]
    skewness: Dict[str, float]
    kurtosis: Dict[str, float]
    correlations: Dict[str, Any]
    cardinality: Dict[str, int]
    charts: List[str]               # Plotly JSON strings


class CleaningReport(BaseModel):
    rows_before: int
    rows_after: int
    rows_removed: int
    columns_modified: List[str]
    nulls_filled: int
    duplicates_removed: int
    outliers_flagged: int
    transformations: List[str]


class InsightItem(BaseModel):
    rank: int
    insight: str
    importance: str                 # "high" | "medium" | "low"
    category: str


class InsightsResponse(BaseModel):
    session_id: str
    insights: List[InsightItem]
    domain: str
    domain_confidence: float


# ── Chat ─────────────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str                       # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    session_id: str
    question: str
    history: List[ChatMessage] = []
    audience: str = "analyst"       # beginner | analyst | executive | technical


class ChatResponse(BaseModel):
    answer: str
    chart: Optional[str] = None     # Plotly JSON string
    sql: Optional[str] = None
    sql_result: Optional[List[Dict]] = None


# ── Features ─────────────────────────────────────────────────────────────────

class NLSQLRequest(BaseModel):
    session_id: str
    question: str


class NLSQLResponse(BaseModel):
    sql: str
    results: List[Dict[str, Any]]
    columns: List[str]
    row_count: int


class AnomalyResponse(BaseModel):
    total_anomalies: int
    anomaly_rows: List[Dict[str, Any]]
    method: str
    charts: List[str]
    summary: str


class DataQualityResponse(BaseModel):
    score: float                    # 0–100
    completeness: float
    uniqueness: float
    consistency: float
    validity: float
    grade: str                      # A / B / C / D / F
    explanation: str
    recommendations: List[str]


class MultiFileRequest(BaseModel):
    session_ids: List[str]
    join_strategy: str = "auto"    # auto | left | inner | outer


# ── Export ───────────────────────────────────────────────────────────────────

class ExportRequest(BaseModel):
    session_id: str
    format: str = "pdf"             # pdf | csv | json
