"""
DataSense AI — Upload Route
1 GB file limit. Polars lazy loading scales to 500k+ rows.
Charts are sampled to 50k rows for rendering speed.
"""

import logging
import time
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.models.schemas import UploadResponse
from backend.services import (
    dataset_classifier, ingestion, cleaning,
    eda as eda_service, performance_monitor,
    query_suggestions, session_manager,
    data_quality, insights as insights_service,
)
from backend.utils.cache import cache_set
from backend.utils.security import sanitize_filename

logger = logging.getLogger(__name__)
router = APIRouter()

UPLOAD_DIR = Path("/tmp/datasense_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_FILE_MB = 1024   # 1 GB


@router.post("/", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    t_start = time.perf_counter()

    safe_name = sanitize_filename(file.filename or "upload.csv")
    save_path = UPLOAD_DIR / safe_name

    contents = await file.read()
    if len(contents) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large. Max {MAX_FILE_MB} MB.")
    with open(save_path, "wb") as f:
        f.write(contents)

    valid, err = ingestion.validate_file(str(save_path))
    if not valid:
        save_path.unlink(missing_ok=True)
        raise HTTPException(400, err)

    session_id = session_manager.create_session(safe_name)
    pm = performance_monitor

    t0 = pm.start_timer(session_id, "ingest")
    try:
        df, ingest_report = ingestion.load_csv(str(save_path))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    pm.stop_timer(session_id, "ingest", t0)

    session_manager.append_lineage(session_id, {"operation": "Upload & Ingest", "details": ingest_report})

    schema = ingestion.detect_schema(df)
    # Cleaning appends an internal is_outlier flag; report the user's own columns.
    uploaded_columns = df.width

    t1 = pm.start_timer(session_id, "clean")
    df, cleaning_report = cleaning.clean_dataframe(df, session_id)
    pm.stop_timer(session_id, "clean", t1)

    session_manager.append_lineage(session_id, {"operation": "Data Cleaning", "details": cleaning_report})

    t2 = pm.start_timer(session_id, "eda")
    eda_result = eda_service.generate_eda(df)
    charts = eda_service.generate_charts(df, eda_result)
    eda_result["charts"] = charts
    pm.stop_timer(session_id, "eda", t2)

    domain_info = dataset_classifier.classify_dataset(df)
    quality    = data_quality.calculate_quality_score(df)

    t3 = pm.start_timer(session_id, "insights")
    insights_list = insights_service.generate_insights(df, eda_result, domain_info["domain"])
    pm.stop_timer(session_id, "insights", t3)

    suggestions = query_suggestions.get_suggestions(df, domain_info["domain"])

    session_manager.save_dataframe(session_id, df)
    metadata = {
        "filename": safe_name,
        "ingest_report": ingest_report,
        "schema": schema,
        "cleaning_report": cleaning_report,
        "eda": eda_result,
        "domain": domain_info,
        "quality": quality,
        "insights": insights_list,
        "suggestions": suggestions,
    }
    session_manager.save_metadata(session_id, metadata)
    pm.record_metric(session_id, "total_sec", round(time.perf_counter() - t_start, 3))

    logger.info("Upload pipeline done in %.2fs for session %s",
                time.perf_counter() - t_start, session_id)

    return UploadResponse(
        session_id=session_id,
        filename=safe_name,
        rows=eda_result["row_count"],
        columns=uploaded_columns,
        file_size_kb=ingest_report["file_size_kb"],
        schema=schema,
        message=f"File processed. {len(insights_list)} insights generated.",
    )
