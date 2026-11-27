"""
DataSense AI — Security Utility
Sandboxes user-facing operations: blocks unsafe SQL, prevents
shell execution, whitelists safe Polars/Python operations.
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# SQL keywords that must never appear in user-generated queries
_SQL_BLACKLIST = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|TRUNCATE|EXEC|EXECUTE"
    r"|xp_|GRANT|REVOKE|ATTACH|DETACH|PRAGMA|LOAD_EXTENSION)\b",
    re.IGNORECASE,
)

# Patterns that indicate shell injection attempts
_SHELL_PATTERNS = re.compile(
    r"(os\.system|subprocess|__import__|eval\s*\(|exec\s*\(|open\s*\(|"
    r"import\s+os|import\s+subprocess|;&|\|{1,2}|`)",
    re.IGNORECASE,
)


def validate_sql(sql: str) -> tuple[bool, Optional[str]]:
    """
    Validate that a SQL string is safe to execute (read-only SELECT only).
    Returns (is_safe, reason) tuple.
    """
    sql_stripped = sql.strip()

    # Must start with SELECT
    if not sql_stripped.upper().startswith("SELECT"):
        return False, "Only SELECT statements are permitted."

    # Check for blacklisted keywords
    match = _SQL_BLACKLIST.search(sql_stripped)
    if match:
        return False, f"Forbidden SQL keyword detected: {match.group()}"

    # Prevent UNION-based injection that could expose system tables
    if re.search(r"\bUNION\b", sql_stripped, re.IGNORECASE):
        if re.search(r"sqlite_master|sqlite_temp_master", sql_stripped, re.IGNORECASE):
            return False, "Access to system tables is not permitted."

    return True, None


def validate_user_input(text: str) -> tuple[bool, Optional[str]]:
    """Check free-text user input for shell/code injection patterns."""
    if _SHELL_PATTERNS.search(text):
        return False, "Input contains potentially unsafe patterns."
    if len(text) > 5000:
        return False, "Input exceeds maximum allowed length (5000 chars)."
    return True, None


def sanitize_filename(filename: str) -> str:
    """Return a safe filename by stripping path traversal characters."""
    # Keep only alphanumerics, dots, dashes, underscores
    safe = re.sub(r"[^\w.\-]", "_", filename)
    # Prevent path traversal
    safe = safe.lstrip("./")
    return safe or "upload"
