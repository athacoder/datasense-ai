"""
DataSense AI — Data Lineage System (Feature 13)
Reads the transformation log stored by the session manager and
presents it as a human-readable timeline.
"""

import logging
from typing import Any, Dict, List

from backend.services import session_manager

logger = logging.getLogger(__name__)


def get_lineage(session_id: str) -> Dict[str, Any]:
    """Return the full lineage timeline for a session."""
    raw = session_manager.load_lineage(session_id)
    if not raw:
        return {"timeline": [], "total_steps": 0, "summary": "No transformations recorded yet."}

    timeline = []
    for i, entry in enumerate(raw, 1):
        step = {
            "step": i,
            "timestamp": entry.get("timestamp", ""),
            "operation": entry.get("operation", "Unknown"),
            "details": entry.get("details", {}),
            "icon": _icon_for(entry.get("operation", "")),
        }
        timeline.append(step)

    summary = _build_summary(raw)
    return {
        "timeline": timeline,
        "total_steps": len(timeline),
        "summary": summary,
    }


def _icon_for(operation: str) -> str:
    op = operation.lower()
    if "upload" in op or "ingest" in op:
        return "📤"
    if "clean" in op or "null" in op or "duplicate" in op:
        return "🧹"
    if "schema" in op or "detect" in op:
        return "🔍"
    if "eda" in op or "analys" in op:
        return "📊"
    if "insight" in op:
        return "💡"
    if "export" in op:
        return "📥"
    return "⚙️"


def _build_summary(entries: List[Dict]) -> str:
    ops = [e.get("operation", "") for e in entries]
    return f"Dataset went through {len(ops)} transformation(s): {' → '.join(ops[:5])}{'...' if len(ops) > 5 else ''}."
