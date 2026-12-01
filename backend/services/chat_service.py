"""
DataSense AI — LLM Chat Service
"""

import json
import logging
import os
from typing import Any, Dict, List

import polars as pl
from openai import OpenAI

from backend.services import session_manager
from backend.services.nl_to_sql import natural_language_to_sql
from backend.utils.security import validate_user_input

logger = logging.getLogger(__name__)

AUDIENCE_INSTRUCTIONS = {
    "analyst":   "Use standard data analysis terminology. Be precise and concise.",
    "beginner":  "Explain in simple English. Avoid jargon. Use analogies.",
    "executive": "Focus on business impact. Keep it under 3 sentences.",
    "technical": "Use precise statistical and ML terminology.",
}

SYSTEM_PROMPT = """You are DataSense AI, an expert data analyst assistant.
Answer questions about the uploaded dataset only.
Never fabricate statistics — reference only the metadata provided.
{audience_instruction}
"""


def _client() -> OpenAI:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise ValueError("OPENAI_API_KEY is not configured. Check your .env file.")
    return OpenAI(api_key=key)


def build_context(df: pl.DataFrame, eda: Dict[str, Any]) -> str:
    schema = {col: str(df[col].dtype) for col in df.columns}
    sample = df.sample(n=min(5, len(df)), seed=42).to_dicts()
    return f"""DATASET:
Rows: {len(df):,} | Columns: {len(df.columns)}
Schema: {json.dumps(schema, indent=2)}
Sample rows: {json.dumps(sample, indent=2, default=str)}
Key stats: {json.dumps({k: v for k, v in list(eda.get('summary_stats', {}).items())[:4]}, indent=2)}
Null rates: {json.dumps({k: f'{v:.1f}%' for k, v in eda.get('null_percentages', {}).items() if v > 0}, indent=2)}
"""


def chat(session_id: str, question: str, history: List[Dict], audience: str = "analyst") -> Dict[str, Any]:
    is_safe, reason = validate_user_input(question)
    if not is_safe:
        return {"answer": f"Input rejected: {reason}", "chart": None, "sql": None}

    df = session_manager.load_dataframe(session_id)
    if df is None:
        return {"answer": "Session data not found. Please re-upload your file.", "chart": None}

    metadata = session_manager.load_metadata(session_id)
    eda      = metadata.get("eda", {})

    system  = SYSTEM_PROMPT.format(
        audience_instruction=AUDIENCE_INSTRUCTIONS.get(audience, AUDIENCE_INSTRUCTIONS["analyst"])
    )
    context = build_context(df, eda)

    sql_result, sql_query = None, None
    sql_keywords = ["top", "sum", "count", "average", "max", "min", "group", "filter", "show me", "list"]
    if any(kw in question.lower() for kw in sql_keywords):
        try:
            res        = natural_language_to_sql(question, df)
            sql_query  = res.get("sql")
            sql_result = res.get("results", [])[:20]
        except Exception as exc:
            logger.warning("NL-to-SQL failed: %s", exc)

    messages = [{"role": "system", "content": system + "\n\n" + context}]
    for msg in history[-6:]:
        messages.append({"role": msg["role"], "content": msg["content"]})

    user_content = question
    if sql_result:
        user_content += f"\n\n[SQL: {sql_query}]\n[Results sample: {json.dumps(sql_result[:3], default=str)}]"
    messages.append({"role": "user", "content": user_content})

    response = _client().chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=messages,
        temperature=0.3,
        max_tokens=800,
    )

    return {
        "answer":     response.choices[0].message.content,
        "chart":      None,
        "sql":        sql_query,
        "sql_result": sql_result,
    }
