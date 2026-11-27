"""
DataSense AI — Performance Benchmark Panel (Feature 12)
Tracks and returns processing metrics stored per session.
"""

import logging
import os
import time
from typing import Any, Dict

import psutil

logger = logging.getLogger(__name__)

# In-memory store for session metrics (session_id → metrics dict)
_metrics: Dict[str, Dict] = {}


def record_metric(session_id: str, key: str, value: Any) -> None:
    """Store a single metric for a session."""
    if session_id not in _metrics:
        _metrics[session_id] = {"recorded_at": time.time()}
    _metrics[session_id][key] = value


def get_metrics(session_id: str) -> Dict[str, Any]:
    """Return all metrics for a session, enriched with current system info."""
    base = _metrics.get(session_id, {})

    # Current process memory
    process = psutil.Process(os.getpid())
    mem_mb = process.memory_info().rss / 1024 / 1024
    cpu_pct = psutil.cpu_percent(interval=0.1)

    return {
        **base,
        "current_memory_mb": round(mem_mb, 1),
        "current_cpu_pct": round(cpu_pct, 1),
        "system_total_ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "system_available_ram_gb": round(psutil.virtual_memory().available / 1024**3, 1),
    }


def start_timer(session_id: str, label: str) -> float:
    """Record start time; returns the start timestamp."""
    t = time.perf_counter()
    record_metric(session_id, f"{label}_start", t)
    return t


def stop_timer(session_id: str, label: str, start: float) -> float:
    """Record elapsed time for a labelled operation."""
    elapsed = round(time.perf_counter() - start, 3)
    record_metric(session_id, f"{label}_sec", elapsed)
    return elapsed
