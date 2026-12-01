"""DataSense AI — NL to SQL"""

import logging
import os
import re
import sqlite3
from typing import Any, Dict, List

import polars as pl
from openai import OpenAI

from backend.utils.security import validate_sql

logger = logging.getLogger(__name__)


def _client() -> OpenAI:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise ValueError("OPENAI_API_KEY is not configured.")
    return OpenAI(api_key=key)


def natural_language_to_sql(question: str, df: pl.DataFrame) -> Dict[str, Any]:
    schema = _describe_schema(df)
    sql    = _generate_sql(question, schema)
    logger.info("Generated SQL: %s", sql)

    is_safe, reason = validate_sql(sql)
    if not is_safe:
        raise ValueError(f"Unsafe SQL rejected: {reason}")

    results, columns = _execute_sql(df, sql)
    return {"sql": sql, "results": results, "columns": columns, "row_count": len(results)}


def _describe_schema(df: pl.DataFrame) -> str:
    lines = ["Table: data", "Columns:"]
    for col in df.columns:
        sample = df[col].drop_nulls().head(3).to_list()
        lines.append(f"  {col} ({df[col].dtype}) — e.g. {sample}")
    return "\n".join(lines)


def _generate_sql(question: str, schema: str) -> str:
    prompt = (
        f"SQLite schema:\n{schema}\n\n"
        f"Convert to a single SQLite SELECT query (no markdown, no backticks):\n{question}\n\nSQL:"
    )
    resp = _client().chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1, max_tokens=300,
    )
    sql = resp.choices[0].message.content.strip()
    sql = re.sub(r"^```[a-z]*\n?", "", sql)
    sql = re.sub(r"\n?```$", "", sql)
    return sql.strip()


def _execute_sql(df: pl.DataFrame, sql: str):
    conn = sqlite3.connect(":memory:")
    try:
        df.to_pandas().to_sql("data", conn, if_exists="replace", index=False)
        cursor  = conn.execute(sql)
        columns = [d[0] for d in cursor.description]
        rows    = cursor.fetchall()
        return [dict(zip(columns, row)) for row in rows], columns
    finally:
        conn.close()
