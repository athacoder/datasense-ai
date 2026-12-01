"""
DataSense AI — FastAPI Entry Point
Sanitises the OpenAI API key after loading .env so Windows CRLF
and missing-newline issues (where BACKEND_URL gets concatenated
onto the key) are fixed automatically at process startup.
"""

import os
import re
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv

# ── Load .env with absolute path ────────────────────────────────────────────
load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

# ── Sanitise OPENAI_API_KEY ──────────────────────────────────────────────────
# On Windows, missing newlines in .env cause the next variable's value to be
# appended to the key (e.g. key ends up as "sk-...FIJsABACKEND_URL=http://...8000").
# The regex below extracts only the valid sk-… token regardless of what follows.
_raw_key = os.getenv("OPENAI_API_KEY", "")
_match   = re.match(r"(sk-[A-Za-z0-9\-_]+)", _raw_key.strip())

if _match:
    os.environ["OPENAI_API_KEY"] = _match.group(1)
elif os.getenv("OPENAI_BASE_URL") and _raw_key.strip():
    pass  # local OpenAI-compatible server (e.g. Ollama): any non-empty key works
else:
    # Key missing or malformed — log a clear warning at startup
    print("[DataSense] WARNING: OPENAI_API_KEY not found or invalid in .env — "
          "AI features will not work until it is set correctly.")

# ── Rest of imports (after env is clean) ─────────────────────────────────────
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from backend.routes import analysis, chat, export, upload
from backend.utils.cache import init_cache
from backend.utils.logger import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

# Log key status (never log the key itself)
_loaded_key = os.getenv("OPENAI_API_KEY", "")
if _loaded_key:
    logger.info("OpenAI key loaded — %d chars, ends …%s",
                len(_loaded_key), _loaded_key[-4:])
else:
    logger.warning("OpenAI key NOT loaded — check .env file")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("DataSense AI starting…")
    init_cache()
    yield
    logger.info("DataSense AI shutting down…")


app = FastAPI(
    title="DataSense AI",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])
app.add_middleware(GZipMiddleware, minimum_size=1000)

app.include_router(upload.router,   prefix="/api/upload",   tags=["Upload"])
app.include_router(analysis.router, prefix="/api/analysis", tags=["Analysis"])
app.include_router(chat.router,     prefix="/api/chat",     tags=["Chat"])
app.include_router(export.router,   prefix="/api/export",   tags=["Export"])


@app.get("/health")
def health():
    key = os.getenv("OPENAI_API_KEY","")
    return {
        "status":   "healthy",
        "api_key":  f"loaded ({len(key)} chars)" if key else "MISSING",
        "key_tail": key[-4:] if key else "N/A",
    }

@app.get("/")
def root():
    return {"message": "DataSense AI API is running."}
