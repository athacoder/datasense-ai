"""
DataSense AI — Business Intelligence Layer (Feature 1)
Generates KPI cards, trend indicators, executive summaries, and recommendations.
"""

import logging
from typing import Any, Dict, List, Optional

import plotly.express as px
import polars as pl

logger = logging.getLogger(__name__)


def generate_bi_report(df: pl.DataFrame, eda: Dict) -> Dict[str, Any]:
    """Full BI report: KPIs, trends, executive summary, recommendations."""

    numeric_cols = [
        c for c in df.columns
        if df[c].dtype in (pl.Float32, pl.Float64, pl.Int32, pl.Int64)
        and c != "is_outlier"
    ]
    cat_cols = [c for c in df.columns if df[c].dtype == pl.Utf8]
    date_cols = [c for c in df.columns if df[c].dtype in (pl.Date, pl.Datetime)]

    kpis = _build_kpis(df, numeric_cols)
    trends = _build_trends(df, numeric_cols, date_cols)
    segment_analysis = _segment_analysis(df, numeric_cols, cat_cols)
    recommendations = _generate_recommendations(df, kpis, eda)
    executive_summary = _executive_summary(kpis, trends, eda)
    charts = _bi_charts(df, numeric_cols, cat_cols, date_cols)

    return {
        "kpis": kpis,
        "trends": trends,
        "segment_analysis": segment_analysis,
        "recommendations": recommendations,
        "executive_summary": executive_summary,
        "charts": charts,
    }


def _build_kpis(df: pl.DataFrame, numeric_cols: List[str]) -> List[Dict]:
    """Generate KPI cards for numeric columns."""
    kpis = []
    for col in numeric_cols[:6]:
        s = df[col].drop_nulls()
        if len(s) == 0:
            continue
        total = float(s.sum())
        mean = float(s.mean())
        mx = float(s.max())
        # Simulate period-over-period change (would use actual time column in real use)
        half = len(s) // 2
        if half > 0:
            first_half_mean = float(s[:half].mean())
            second_half_mean = float(s[half:].mean())
            pct_change = ((second_half_mean - first_half_mean) / abs(first_half_mean) * 100) if first_half_mean != 0 else 0
        else:
            pct_change = 0.0

        kpis.append({
            "column": col,
            "total": round(total, 2),
            "mean": round(mean, 2),
            "max": round(mx, 2),
            "trend_pct": round(pct_change, 1),
            "trend_direction": "up" if pct_change > 0 else "down" if pct_change < 0 else "flat",
        })
    return kpis


def _build_trends(df: pl.DataFrame, numeric_cols: List[str], date_cols: List[str]) -> List[Dict]:
    """Identify trend direction for key metrics."""
    trends = []
    for col in numeric_cols[:4]:
        s = df[col].drop_nulls()
        if len(s) < 4:
            continue
        vals = s.to_numpy()
        # Simple linear trend via first/last quarter comparison
        q = max(len(vals) // 4, 1)
        first_q_mean = vals[:q].mean()
        last_q_mean = vals[-q:].mean()
        change = ((last_q_mean - first_q_mean) / abs(first_q_mean) * 100) if first_q_mean != 0 else 0
        trends.append({
            "metric": col,
            "direction": "↑" if change > 1 else "↓" if change < -1 else "→",
            "change_pct": round(change, 1),
            "label": f"{col} {'increased' if change > 0 else 'decreased'} by {abs(change):.1f}%",
        })
    return trends


def _segment_analysis(
    df: pl.DataFrame, numeric_cols: List[str], cat_cols: List[str]
) -> List[Dict]:
    """Break down a numeric metric by each categorical column."""
    results = []
    if not numeric_cols or not cat_cols:
        return results
    metric = numeric_cols[0]
    for cat_col in cat_cols[:2]:
        try:
            grouped = (
                df.group_by(cat_col)
                .agg(pl.col(metric).sum().alias("total"))
                .sort("total", descending=True)
                .head(5)
            )
            total_sum = float(grouped["total"].sum())
            rows = grouped.to_dicts()
            for row in rows:
                row["share_pct"] = round(row["total"] / max(total_sum, 1) * 100, 1)
            results.append({"group_by": cat_col, "metric": metric, "segments": rows})
        except Exception as exc:
            logger.debug("Segment analysis failed for %s: %s", cat_col, exc)
    return results


def _generate_recommendations(
    df: pl.DataFrame, kpis: List[Dict], eda: Dict
) -> List[str]:
    recs = []
    for kpi in kpis:
        if kpi["trend_direction"] == "up":
            recs.append(f"✅ {kpi['column']} is trending upward (+{kpi['trend_pct']}%) — maintain current strategy.")
        elif kpi["trend_direction"] == "down":
            recs.append(f"⚠️ {kpi['column']} is declining ({kpi['trend_pct']}%) — investigate root cause.")
    null_pct = eda.get("null_percentages", {})
    bad_cols = [c for c, p in null_pct.items() if p > 30]
    if bad_cols:
        recs.append(f"🔧 High data gaps in {', '.join(bad_cols[:2])} — consider data collection improvements.")
    if not recs:
        recs.append("📊 Dataset is stable. Consider segmentation analysis to find growth opportunities.")
    return recs[:5]


def _executive_summary(kpis: List[Dict], trends: List[Dict], eda: Dict) -> str:
    n_rows = eda.get("row_count", 0)
    n_cols = eda.get("column_count", 0)
    up_metrics = sum(1 for t in trends if t["direction"] == "↑")
    down_metrics = sum(1 for t in trends if t["direction"] == "↓")
    return (
        f"Dataset contains {n_rows:,} records across {n_cols} dimensions. "
        f"{up_metrics} key metric(s) are trending upward; {down_metrics} require attention. "
        f"Overall data quality is {'good' if eda.get('row_count', 0) > 0 else 'unknown'}. "
        f"See detailed KPIs and segment breakdowns below for actionable insights."
    )


def _bi_charts(
    df: pl.DataFrame,
    numeric_cols: List[str],
    cat_cols: List[str],
    date_cols: List[str],
) -> List[str]:
    charts = []
    if numeric_cols and date_cols:
        try:
            sorted_df = df.sort(date_cols[0])
            fig = px.line(
                x=sorted_df[date_cols[0]].to_list(),
                y=sorted_df[numeric_cols[0]].to_list(),
                title=f"{numeric_cols[0]} Over Time",
                labels={"x": date_cols[0], "y": numeric_cols[0]},
                template="plotly_dark",
            )
            charts.append(fig.to_json())
        except Exception as exc:
            logger.debug("BI time chart failed: %s", exc)

    if numeric_cols and cat_cols:
        try:
            grp = (
                df.group_by(cat_cols[0])
                .agg(pl.col(numeric_cols[0]).sum().alias("total"))
                .sort("total", descending=True)
                .head(10)
            )
            fig = px.bar(
                x=grp[cat_cols[0]].to_list(),
                y=grp["total"].to_list(),
                title=f"{numeric_cols[0]} by {cat_cols[0]}",
                labels={"x": cat_cols[0], "y": numeric_cols[0]},
                color=grp["total"].to_list(),
                color_continuous_scale="Blues",
                template="plotly_dark",
            )
            charts.append(fig.to_json())
        except Exception as exc:
            logger.debug("BI bar chart failed: %s", exc)
    return charts
