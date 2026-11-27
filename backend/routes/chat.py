"""
DataSense AI — Chat Routes
Handles AI conversation + NL-to-SQL + voice transcription.
"""

import logging
import os
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.models.schemas import ChatRequest, ChatResponse, NLSQLRequest
from backend.services import chat_service, nl_to_sql, session_manager, query_suggestions
from backend.utils.security import validate_user_input

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Process a conversational analytics question."""
    is_safe, reason = validate_user_input(req.question)
    if not is_safe:
        raise HTTPException(400, reason)

    try:
        result = chat_service.chat(
            session_id=req.session_id,
            question=req.question,
            history=[m.dict() for m in req.history],
            audience=req.audience,
        )
        return ChatResponse(**result)
    except Exception as exc:
        logger.error("Chat error: %s", exc)
        raise HTTPException(500, f"Chat failed: {exc}")


@router.post("/nl-sql")
def natural_language_sql(req: NLSQLRequest):
    """Convert a natural language question to SQL and execute it."""
    is_safe, reason = validate_user_input(req.question)
    if not is_safe:
        raise HTTPException(400, reason)

    df = session_manager.load_dataframe(req.session_id)
    if df is None:
        raise HTTPException(404, "Session not found.")

    try:
        result = nl_to_sql.natural_language_to_sql(req.question, df)
        return result
    except Exception as exc:
        logger.error("NL-to-SQL error: %s", exc)
        raise HTTPException(500, f"SQL generation failed: {exc}")


@router.get("/{session_id}/suggestions")
def get_query_suggestions(session_id: str):
    """Return contextual query suggestions for the dataset."""
    df = session_manager.load_dataframe(session_id)
    if df is None:
        raise HTTPException(404, "Session not found.")
    meta = session_manager.load_metadata(session_id)
    domain = meta.get("domain", {}).get("domain", "general")
    return {"suggestions": query_suggestions.get_suggestions(df, domain)}


@router.post("/{session_id}/voice")
async def voice_to_text(session_id: str, audio: UploadFile = File(...)):
    """
    Transcribe an audio file using OpenAI Whisper and return
    the transcription + an AI answer.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(503, "OpenAI API key not configured.")

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    # Save uploaded audio to temp file
    suffix = "." + (audio.filename or "audio.webm").split(".")[-1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await audio.read())
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as f:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                response_format="text",
            )
        transcribed_text = transcript.strip()
    finally:
        import os as _os
        _os.unlink(tmp_path)

    # Now answer the transcribed question
    df = session_manager.load_dataframe(session_id)
    if df is None:
        return {"transcription": transcribed_text, "answer": "Session not found."}

    result = chat_service.chat(
        session_id=session_id,
        question=transcribed_text,
        history=[],
        audience="analyst",
    )
    return {"transcription": transcribed_text, **result}
