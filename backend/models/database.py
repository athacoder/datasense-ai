"""
backend/models/database.py
SQLAlchemy 2.0 models for session and dataset persistence.
Uses SQLite — lightweight, no server required, works on Render/Railway.
"""

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Column, String, DateTime, Integer, Float, Boolean, Text, ForeignKey, JSON
)
from sqlalchemy.orm import DeclarativeBase, relationship
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.sql import func

import logging

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


# ── Session Model ──────────────────────────────────────────────────────────────
class UserSession(Base):
    """Represents a user analytics session."""
    __tablename__ = "user_sessions"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    last_active = Column(DateTime, server_default=func.now(), onupdate=func.now())
    chat_history = Column(JSON, default=list)   # list of {role, content} dicts
    preferences = Column(JSON, default=dict)    # user UI preferences

    datasets = relationship("DatasetRecord", back_populates="session",
                            cascade="all, delete-orphan")


# ── Dataset Record ─────────────────────────────────────────────────────────────
class DatasetRecord(Base):
    """Metadata record for an uploaded dataset."""
    __tablename__ = "dataset_records"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id = Column(String(36), ForeignKey("user_sessions.id"), nullable=False)
    filename = Column(String(255), nullable=False)
    original_rows = Column(Integer)
    original_cols = Column(Integer)
    cleaned_rows = Column(Integer)
    file_size_bytes = Column(Integer)
    encoding = Column(String(50))
    separator = Column(String(10))
    domain = Column(String(100))           # e.g. "Retail", "Finance"
    domain_confidence = Column(Float)
    quality_score = Column(Float)          # 0–100
    parquet_path = Column(String(500))     # path to cleaned parquet
    raw_path = Column(String(500))         # path to original upload
    schema_json = Column(JSON)             # detected schema
    cleaning_report = Column(JSON)         # cleaning summary
    eda_summary = Column(JSON)             # EDA stats summary
    lineage = Column(JSON, default=list)   # transformation history
    created_at = Column(DateTime, server_default=func.now())

    session = relationship("UserSession", back_populates="datasets")


# ── Database engine & session factory ─────────────────────────────────────────
_engine: Optional[AsyncSession] = None
_async_session_factory = None


def get_db_url(data_dir: str = "data") -> str:
    """Build the async SQLite connection URL."""
    import os
    db_path = os.path.join(data_dir, "datasense.db")
    return f"sqlite+aiosqlite:///{db_path}"


async def init_db(data_dir: str = "data") -> None:
    """
    Create tables and initialize the async engine.
    Call once at application startup.
    """
    global _engine, _async_session_factory

    import os
    os.makedirs(data_dir, exist_ok=True)

    url = get_db_url(data_dir)
    _engine = create_async_engine(
        url,
        echo=False,
        connect_args={"check_same_thread": False},
    )
    _async_session_factory = async_sessionmaker(
        _engine, expire_on_commit=False, class_=AsyncSession
    )

    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    logger.info("Database initialized at %s", url)


async def get_db() -> AsyncSession:
    """
    FastAPI dependency that yields an async DB session.
    Usage: db: AsyncSession = Depends(get_db)
    """
    if _async_session_factory is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    async with _async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
