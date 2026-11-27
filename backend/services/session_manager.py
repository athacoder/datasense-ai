"""
DataSense AI — Session Manager
Persists session metadata in SQLite. Dataframes are stored as Parquet
files in /tmp/<session_id>/ for fast I/O without loading into memory.
"""

import json
import logging
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import polars as pl

logger = logging.getLogger(__name__)

DB_PATH = Path("data/sessions.db")
SESSION_DIR = Path("/tmp/datasense_sessions")


def _get_conn() -> sqlite3.Connection:
    """Return a SQLite connection with WAL mode for concurrent reads."""
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id  TEXT PRIMARY KEY,
            filename    TEXT,
            created_at  TEXT,
            metadata    TEXT,
            lineage     TEXT
        )
    """)
    conn.commit()
    return conn


def create_session(filename: str) -> str:
    """Create a new session and return its UUID."""
    session_id = str(uuid.uuid4())
    session_dir = SESSION_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    with _get_conn() as conn:
        conn.execute(
            "INSERT INTO sessions (session_id, filename, created_at, metadata, lineage) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, filename, datetime.utcnow().isoformat(), "{}", "[]"),
        )
    logger.info("Session created: %s (file=%s)", session_id, filename)
    return session_id


def save_dataframe(session_id: str, df: pl.DataFrame, name: str = "cleaned") -> Path:
    """Persist a Polars dataframe as Parquet. Returns the file path."""
    path = SESSION_DIR / session_id / f"{name}.parquet"
    df.write_parquet(str(path), compression="zstd")
    logger.debug("Saved %s rows to %s", len(df), path)
    return path


def load_dataframe(session_id: str, name: str = "cleaned") -> Optional[pl.DataFrame]:
    """Load a Polars dataframe from Parquet. Returns None if not found."""
    path = SESSION_DIR / session_id / f"{name}.parquet"
    if not path.exists():
        logger.warning("No parquet found at %s", path)
        return None
    return pl.read_parquet(str(path))


def save_metadata(session_id: str, metadata: Dict[str, Any]) -> None:
    """Store arbitrary JSON metadata for a session."""
    with _get_conn() as conn:
        conn.execute(
            "UPDATE sessions SET metadata = ? WHERE session_id = ?",
            (json.dumps(metadata, default=str), session_id),
        )


def load_metadata(session_id: str) -> Dict[str, Any]:
    """Retrieve session metadata dict."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT metadata FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
    if row:
        return json.loads(row[0])
    return {}


def append_lineage(session_id: str, entry: Dict[str, Any]) -> None:
    """Append a transformation entry to the session lineage log."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT lineage FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        lineage = json.loads(row[0]) if row else []
        lineage.append({**entry, "timestamp": datetime.utcnow().isoformat()})
        conn.execute(
            "UPDATE sessions SET lineage = ? WHERE session_id = ?",
            (json.dumps(lineage, default=str), session_id),
        )


def load_lineage(session_id: str) -> list:
    """Return the full lineage log for a session."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT lineage FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
    return json.loads(row[0]) if row else []


def get_session_info(session_id: str) -> Optional[Dict[str, Any]]:
    """Return basic session info or None if not found."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT session_id, filename, created_at FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    if row:
        return {"session_id": row[0], "filename": row[1], "created_at": row[2]}
    return None
