"""
DataSense AI — Disk-based Cache Utility
Uses diskcache (file-based) instead of Redis — works on free cloud tiers.
"""

import logging
import diskcache as dc
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_cache: Optional[dc.Cache] = None
CACHE_DIR = Path("cache")
DEFAULT_TTL = 3600  # 1 hour


def init_cache() -> None:
    global _cache
    CACHE_DIR.mkdir(exist_ok=True)
    _cache = dc.Cache(str(CACHE_DIR), size_limit=500 * 1024 * 1024)
    logger.info("Cache initialised at %s", CACHE_DIR)


def get_cache() -> dc.Cache:
    global _cache
    if _cache is None:
        init_cache()
    return _cache


def cache_get(key: str) -> Optional[Any]:
    try:
        return get_cache().get(key)
    except Exception as exc:
        logger.warning("Cache GET failed for key %s: %s", key, exc)
        return None


def cache_set(key: str, value: Any, ttl: int = DEFAULT_TTL) -> bool:
    try:
        get_cache().set(key, value, expire=ttl)
        return True
    except Exception as exc:
        logger.warning("Cache SET failed for key %s: %s", key, exc)
        return False


def cache_delete(key: str) -> None:
    try:
        get_cache().delete(key)
    except Exception as exc:
        logger.warning("Cache DELETE failed for key %s: %s", key, exc)


def cache_clear_session(session_id: str) -> None:
    cache = get_cache()
    prefix = f"{session_id}:"
    for key in list(cache.iterkeys()):
        if isinstance(key, str) and key.startswith(prefix):
            cache.delete(key)
    logger.info("Cache cleared for session %s", session_id)
