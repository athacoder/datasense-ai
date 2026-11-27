"""
backend/middleware/logging_middleware.py
Structured request/response logging for all FastAPI routes.
Logs method, path, status code, and response time.
"""

import time
import logging
import uuid

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("datasense.access")


class LoggingMiddleware(BaseHTTPMiddleware):
    """
    Logs every HTTP request with:
      - request_id (UUID, also injected as response header)
      - method + path
      - status code
      - response time in ms
      - client IP
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = str(uuid.uuid4())[:8]
        start = time.perf_counter()

        # Inject request_id for downstream use
        request.state.request_id = request_id

        try:
            response = await call_next(request)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error(
                "[%s] %s %s → ERROR %.1fms | %s",
                request_id,
                request.method,
                request.url.path,
                elapsed_ms,
                str(exc),
            )
            raise

        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "[%s] %s %s → %d %.1fms | %s",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request.client.host if request.client else "unknown",
        )

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-ms"] = f"{elapsed_ms:.1f}"
        return response
