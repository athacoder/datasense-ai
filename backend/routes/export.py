"""
DataSense AI — Export Routes
Generates PDF reports and CSV/JSON downloads.
"""

import io
import json
import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response, StreamingResponse

from backend.services import report_generator, session_manager

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/{session_id}/pdf")
def export_pdf(session_id: str):
    """Generate and stream a full PDF analysis report."""
    meta = session_manager.load_metadata(session_id)
    if not meta:
        raise HTTPException(404, "Session not found.")

    session_info = session_manager.get_session_info(session_id) or {}

    try:
        pdf_bytes = report_generator.generate_pdf_report(
            session_info=session_info,
            eda=meta.get("eda", {}),
            cleaning_report=meta.get("cleaning_report", {}),
            insights=meta.get("insights", []),
            quality=meta.get("quality", {}),
            domain_info=meta.get("domain", {}),
        )
    except Exception as exc:
        logger.error("PDF generation failed: %s", exc)
        raise HTTPException(500, f"PDF generation error: {exc}")

    filename = f"datasense_report_{session_id[:8]}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/{session_id}/csv")
def export_csv(session_id: str):
    """Download the cleaned dataset as CSV."""
    df = session_manager.load_dataframe(session_id)
    if df is None:
        raise HTTPException(404, "Session not found.")

    csv_bytes = df.write_csv().encode("utf-8")
    filename = f"cleaned_data_{session_id[:8]}.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/{session_id}/json")
def export_json(session_id: str):
    """Download the cleaned dataset as JSON."""
    df = session_manager.load_dataframe(session_id)
    if df is None:
        raise HTTPException(404, "Session not found.")

    data = df.to_dicts()
    json_bytes = json.dumps(data, indent=2, default=str).encode("utf-8")
    filename = f"cleaned_data_{session_id[:8]}.json"
    return Response(
        content=json_bytes,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/{session_id}/insights-json")
def export_insights(session_id: str):
    """Export insights as JSON."""
    meta = session_manager.load_metadata(session_id)
    if not meta:
        raise HTTPException(404, "Session not found.")

    insights = meta.get("insights", [])
    return {"session_id": session_id, "insights": insights, "count": len(insights)}
