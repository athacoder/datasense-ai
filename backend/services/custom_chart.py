"""
DataSense AI — Custom Chart Generator
User describes a chart; OpenAI parses it; we build it in Plotly.
Handles typos/grammar naturally (GPT-4o-mini is robust to these).
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

import plotly.express as px
import plotly.graph_objects as go
import polars as pl

logger = logging.getLogger(__name__)
CHART_SAMPLE = 50_000


def _client():
    """Always get a fresh client using the sanitised key."""
    from openai import OpenAI
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise ValueError("OPENAI_API_KEY is not set. Check your .env file.")
    return OpenAI(api_key=key)


def generate_custom_chart(df: pl.DataFrame, description: str) -> Dict[str, Any]:
    """
    Parse description → structured params → Plotly chart JSON.
    Returns {chart, params, title, interpretation} or {error}.
    """
    try:
        schema = _build_schema(df)
        params = _parse_with_llm(description, schema)

        if "error" in params:
            return {"error": params["error"], "chart": None}

        chart_json = _build_chart(df, params)
        if chart_json is None:
            return {
                "error": (
                    f"Could not build the chart. Columns available: "
                    f"{', '.join(df.columns[:15])}. "
                    f"Parsed params: x={params.get('x_column')}, "
                    f"y={params.get('y_column')}, type={params.get('chart_type')}."
                ),
                "chart": None,
            }

        return {
            "chart":          chart_json,
            "params":         params,
            "title":          params.get("title", "Custom Chart"),
            "interpretation": _interpret(params),
        }
    except Exception as exc:
        logger.error("generate_custom_chart failed: %s", exc, exc_info=True)
        return {"error": str(exc), "chart": None}


# ── LLM parsing ───────────────────────────────────────────────────────────────

def _parse_with_llm(description: str, schema: Dict) -> Dict:
    col_list = "\n".join(
        f'  - "{col}" ({meta["dtype"]}) e.g. {meta["sample"]}'
        for col, meta in schema.items()
    )

    prompt = f"""You are a data visualisation expert. The user may have typos or grammar errors — correct them silently.

Dataset columns:
{col_list}

User request: "{description}"

Return ONLY valid JSON (no markdown, no code fences, no explanation):
{{
  "chart_type": "bar" | "line" | "scatter" | "pie" | "histogram" | "box" | "area",
  "x_column": <exact column name from the list above or null>,
  "y_column": <exact column name from the list above or null>,
  "aggregation": "sum" | "mean" | "count" | "max" | "min" | null,
  "group_by": <column for colour/grouping or null>,
  "top_n": <integer e.g. 10 or null>,
  "sort_desc": true | false,
  "title": "<short descriptive title>",
  "x_label": "<x axis label>",
  "y_label": "<y axis label>"
}}

Rules:
- ONLY use column names that appear verbatim in the list above.
- If the user says "gender" or "sex" look for the closest matching column name.
- If no y_column is obvious for a bar chart, use aggregation="count".
- Never invent column names.
"""

    try:
        response = _client().chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=400,
        )
        raw = response.choices[0].message.content.strip()
        # Strip any accidental markdown fences
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
        return json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        logger.error("LLM returned invalid JSON: %s", exc)
        return {"error": "Could not parse chart parameters — try rephrasing your request."}
    except Exception as exc:
        logger.error("LLM call failed: %s", exc)
        return {"error": f"AI error: {exc}"}


# ── Chart builder ─────────────────────────────────────────────────────────────

def _build_chart(df: pl.DataFrame, p: Dict) -> Optional[str]:
    try:
        chart_type  = (p.get("chart_type") or "bar").lower()
        x_col       = p.get("x_column")
        y_col       = p.get("y_column")
        aggregation = p.get("aggregation")
        group_by    = p.get("group_by")
        top_n       = p.get("top_n")
        sort_desc   = p.get("sort_desc", True)
        title       = p.get("title", "Custom Chart")
        x_label     = p.get("x_label") or x_col or ""
        y_label     = p.get("y_label") or y_col or ""

        # Validate columns exist
        available = set(df.columns)
        if x_col   and x_col   not in available: x_col   = None
        if y_col   and y_col   not in available: y_col   = None
        if group_by and group_by not in available: group_by = None

        # Sample for rendering speed
        plot_df = df.sample(n=min(CHART_SAMPLE, len(df)), seed=42) if len(df) > CHART_SAMPLE else df

        # ── Aggregation ───────────────────────────────────────────────────────
        if x_col and aggregation:
            group_cols = [x_col] + ([group_by] if group_by and group_by != x_col else [])

            if aggregation == "count":
                agg_col = "count"
                agg_df  = df.group_by(group_cols).agg(pl.len().alias("count"))
                y_col   = "count"
                y_label = y_label or "Count"
            elif y_col:
                agg_map = {
                    "sum":  pl.col(y_col).sum(),
                    "mean": pl.col(y_col).mean(),
                    "max":  pl.col(y_col).max(),
                    "min":  pl.col(y_col).min(),
                }
                expr   = agg_map.get(aggregation, pl.col(y_col).sum())
                agg_df = df.group_by(group_cols).agg(expr.alias(y_col))
            else:
                # No y_col — fall back to count
                agg_df = df.group_by(group_cols).agg(pl.len().alias("count"))
                y_col  = "count"
                y_label = "Count"

            agg_df  = agg_df.sort(y_col, descending=sort_desc)
            if top_n:
                agg_df = agg_df.head(int(top_n))
            plot_df = agg_df

        layout = _layout(title)

        # ── Build by type ─────────────────────────────────────────────────────
        x_data = plot_df[x_col].to_list() if x_col and x_col in plot_df.columns else None
        y_data = plot_df[y_col].to_list() if y_col and y_col in plot_df.columns else None
        c_data = plot_df[group_by].to_list() if group_by and group_by in plot_df.columns else None

        if chart_type == "bar":
            fig = px.bar(x=x_data, y=y_data, color=c_data,
                         title=title, labels={"x": x_label, "y": y_label},
                         color_discrete_sequence=px.colors.qualitative.Set2)

        elif chart_type == "line":
            fig = px.line(x=x_data, y=y_data, color=c_data,
                          title=title, labels={"x": x_label, "y": y_label})

        elif chart_type == "scatter":
            fig = px.scatter(x=x_data, y=y_data, color=c_data,
                             title=title, labels={"x": x_label, "y": y_label},
                             opacity=0.7)

        elif chart_type == "pie":
            names  = x_data or []
            values = y_data or []
            fig    = px.pie(names=names, values=values, title=title,
                            color_discrete_sequence=px.colors.qualitative.Set2)

        elif chart_type == "histogram":
            vals = x_data or y_data or []
            fig  = px.histogram(x=vals, nbins=40, title=title,
                                labels={"x": x_label},
                                color_discrete_sequence=["#6366F1"])

        elif chart_type == "box":
            fig = px.box(y=y_data, x=x_data, color=c_data,
                         title=title, labels={"x": x_label, "y": y_label},
                         color_discrete_sequence=px.colors.qualitative.Set2)

        elif chart_type == "area":
            fig = px.area(x=x_data, y=y_data,
                          title=title, labels={"x": x_label, "y": y_label},
                          color_discrete_sequence=["#6366F1"])
        else:
            # Fallback to bar
            fig = px.bar(x=x_data, y=y_data, title=title,
                         color_discrete_sequence=["#6366F1"])

        fig.update_layout(**layout)
        return fig.to_json()

    except Exception as exc:
        logger.error("_build_chart failed: %s", exc, exc_info=True)
        return None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_schema(df: pl.DataFrame) -> Dict:
    return {
        col: {
            "dtype":  str(df[col].dtype),
            "sample": [str(v) for v in df[col].drop_nulls().head(3).to_list()],
        }
        for col in df.columns[:25]
    }


def _interpret(p: Dict) -> str:
    x, y, agg = p.get("x_column"), p.get("y_column"), p.get("aggregation")
    top = p.get("top_n")
    base = f"{agg.title()} of {y} by {x}" if (x and y and agg) else f"Distribution of {x or y or 'data'}"
    return base + (f" — top {top}" if top else "") + "."


def _layout(title: str) -> Dict:
    return {
        "template":      "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor":  "rgba(0,0,0,0)",
        "font":          {"family": "Inter, sans-serif", "size": 12, "color": "#94A3B8"},
        "margin":        {"t": 52, "l": 44, "r": 20, "b": 44},
        "title_font":    {"size": 14, "color": "#E2E8F0"},
        "title_x":       0.0,
    }
