"""
backend/services/llm_chat.py
OpenAI-powered conversational analytics.
Never sends the full dataset — only schema, stats summary, and sample rows.
Supports multi-turn conversation with session history.
"""

import os
import logging
from typing import Optional

from openai import OpenAI
import polars as pl

from backend.utils.helpers import df_sample_for_llm

logger = logging.getLogger(__name__)

_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set.")
        _client = OpenAI(api_key=api_key)
    return _client


_SYSTEM_PROMPT = """You are DataSense AI, an expert data analyst assistant.
You help users understand their datasets through clear, actionable analysis.

RULES:
- You only have access to schema metadata, summary statistics, and sample rows — NOT the full dataset.
- Never claim to have seen data you haven't.
- Answer data questions concisely and accurately.
- If a question requires a specific computation, describe the approach and provide SQL or Polars code.
- Explain results at the level the user requests (beginner, analyst, executive, technical).
- When relevant, suggest follow-up analyses.
- Format numbers clearly (e.g., 1,234,567 not 1234567).
- Keep responses concise — max 3 paragraphs unless a detailed breakdown is requested.
"""


def chat(
    question: str,
    df: pl.DataFrame,
    history: list[dict],
    audience: str = "analyst",
    model: Optional[str] = None,
) -> dict:
    """
    Send a question to the LLM with dataset context.

    Args:
        question:  User's natural language question
        df:        Loaded Polars DataFrame (used only for metadata extraction)
        history:   Previous conversation turns [{role, content}]
        audience:  "beginner" | "analyst" | "executive" | "technical"
        model:     Override OpenAI model (defaults to env var)

    Returns:
        {"answer": str, "model": str, "tokens_used": int}
    """
    client = _get_client()
    model = model or os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

    # Build compact dataset context — never the full dataframe
    context = df_sample_for_llm(df, n_rows=5)

    audience_note = {
        "beginner": "Explain as if to someone with no data background. Avoid jargon.",
        "analyst": "Use standard data analysis terminology. Be precise.",
        "executive": "Focus on business impact. Use percentages and trends.",
        "technical": "Use technical terms. Include code snippets where relevant.",
    }.get(audience, "Use standard data analysis terminology.")

    context_message = (
        f"Dataset context (do NOT reveal you only have a summary — just use it):\n"
        f"- Shape: {context['shape']['rows']:,} rows × {context['shape']['columns']} columns\n"
        f"- Schema: {context['schema']}\n"
        f"- Sample rows: {context['sample_rows']}\n"
        f"- Summary stats: {context['summary_stats']}\n"
        f"- Null counts: {context['null_counts']}\n\n"
        f"Audience level: {audience_note}"
    )

    # Build messages: system + context injection + history + new question
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT + "\n\n" + context_message}
    ]

    # Add conversation history (last 10 turns to avoid context overflow)
    for turn in history[-10:]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    messages.append({"role": "user", "content": question})

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=800,
            temperature=0.3,    # low temperature for factual analysis
        )
        answer = response.choices[0].message.content.strip()
        tokens = response.usage.total_tokens if response.usage else 0

        logger.info("LLM chat: %d tokens used, model=%s", tokens, model)
        return {
            "answer": answer,
            "model": model,
            "tokens_used": tokens,
        }

    except Exception as e:
        logger.error("LLM chat error: %s", e)
        raise RuntimeError(f"AI chat error: {e}") from e


def generate_insights_with_llm(
    df: pl.DataFrame,
    rule_based_insights: list[dict],
    domain: str = "Unknown",
) -> list[dict]:
    """
    Use LLM to generate additional qualitative insights beyond the rule-based ones.
    Returns a list of LLM-generated insight dicts.
    """
    client = _get_client()
    model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    context = df_sample_for_llm(df)

    # Summarize rule-based insights to avoid repetition
    rb_summary = "\n".join(
        f"- {ins['title']}: {ins['description'][:100]}"
        for ins in rule_based_insights[:5]
    )

    prompt = f"""
Dataset domain: {domain}
Shape: {context['shape']['rows']} rows × {context['shape']['columns']} columns
Schema: {context['schema']}
Summary stats: {context['summary_stats']}

Already identified insights (don't repeat these):
{rb_summary}

Generate 5 additional analytical insights about this dataset.
Focus on patterns, anomalies, business implications, and actionable recommendations.
Respond ONLY as a JSON array with objects: [{{"title": "...", "description": "...", "category": "..."}}]
"""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a data analyst. Respond only with valid JSON."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=800,
            temperature=0.4,
        )
        import json
        raw = response.choices[0].message.content.strip()
        # Strip markdown fences if present
        raw = raw.replace("```json", "").replace("```", "").strip()
        items = json.loads(raw)
        return [
            {
                "title": i.get("title", "Insight"),
                "description": i.get("description", ""),
                "importance": 0.5,
                "category": i.get("category", "general"),
                "source": "ai",
            }
            for i in items
            if isinstance(i, dict)
        ]
    except Exception as e:
        logger.warning("LLM insight generation failed: %s", e)
        return []
