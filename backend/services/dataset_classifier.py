"""
DataSense AI — Automatic Dataset Classification (Feature 3)
Detects the domain (retail, finance, HR, etc.) from column names and data patterns.
"""

import logging
import re
from typing import Any, Dict, List, Tuple

import polars as pl

logger = logging.getLogger(__name__)

DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "retail": ["product", "sku", "price", "quantity", "order", "purchase", "cart", "customer", "sale", "discount", "inventory", "store"],
    "finance": ["revenue", "profit", "loss", "expense", "budget", "investment", "asset", "liability", "balance", "tax", "income", "cost", "transaction", "account"],
    "hr": ["employee", "salary", "department", "hire", "position", "tenure", "performance", "rating", "leave", "attendance", "payroll", "manager"],
    "healthcare": ["patient", "diagnosis", "treatment", "medication", "doctor", "hospital", "age", "blood", "weight", "height", "bmi", "symptom", "condition"],
    "education": ["student", "grade", "score", "course", "subject", "teacher", "class", "school", "exam", "attendance", "gpa", "enrollment"],
    "marketing": ["campaign", "click", "impression", "conversion", "ctr", "cpc", "lead", "funnel", "email", "open_rate", "subscriber", "channel"],
    "sales": ["deal", "pipeline", "opportunity", "closed", "quota", "lead", "prospect", "stage", "rep", "territory", "forecast"],
    "logistics": ["shipment", "delivery", "warehouse", "carrier", "tracking", "route", "weight", "origin", "destination", "freight"],
}

DOMAIN_DESCRIPTIONS = {
    "retail": "E-commerce / Retail — transactions, products, customers.",
    "finance": "Finance / Accounting — revenue, costs, budgets, transactions.",
    "hr": "Human Resources — employees, salaries, performance.",
    "healthcare": "Healthcare — patients, diagnoses, treatments.",
    "education": "Education — students, grades, courses.",
    "marketing": "Marketing / Advertising — campaigns, conversions, reach.",
    "sales": "Sales — pipeline, deals, forecasting.",
    "logistics": "Logistics / Supply Chain — shipments, delivery, routes.",
    "general": "General dataset — domain not identified.",
}


def classify_dataset(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Score each domain by keyword match against column names.
    Returns top domain with confidence score and domain-specific insights.
    """
    col_text = " ".join(df.columns).lower()

    scores: Dict[str, float] = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        hit = sum(1 for kw in keywords if re.search(r'\b' + kw + r'\b', col_text))
        scores[domain] = hit / len(keywords)

    best_domain = max(scores, key=scores.get) if scores else "general"
    best_score = scores.get(best_domain, 0.0)

    # Low confidence → general
    if best_score < 0.1:
        best_domain = "general"
        confidence = 0.3
    else:
        # Normalise confidence to 0.5–0.99 range
        confidence = min(0.5 + best_score * 2, 0.99)

    insights = _domain_insights(df, best_domain)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return {
        "domain": best_domain,
        "confidence": round(confidence, 2),
        "description": DOMAIN_DESCRIPTIONS.get(best_domain, "General dataset."),
        "domain_scores": {d: round(s, 3) for d, s in ranked[:5]},
        "domain_insights": insights,
    }


def _domain_insights(df: pl.DataFrame, domain: str) -> List[str]:
    """Return domain-specific tips based on detected domain."""
    tips = {
        "retail": [
            "Analyse sales by product category and region.",
            "Calculate Customer Lifetime Value (CLV).",
            "Identify top 20% products driving 80% of revenue (Pareto).",
        ],
        "finance": [
            "Track revenue vs expense trends over time.",
            "Calculate profit margins and YoY growth.",
            "Identify cost centres with highest variance.",
        ],
        "hr": [
            "Analyse salary distribution by department.",
            "Identify tenure vs performance correlations.",
            "Measure attrition rate by team.",
        ],
        "healthcare": [
            "Analyse patient demographics and diagnosis frequency.",
            "Track treatment outcomes by condition.",
            "Identify high-risk patient segments.",
        ],
        "education": [
            "Analyse score distributions by subject.",
            "Identify students at risk of failing (low GPA).",
            "Compare performance across courses or cohorts.",
        ],
        "marketing": [
            "Calculate ROI per marketing channel.",
            "Identify highest-converting campaign types.",
            "Analyse funnel drop-off rates.",
        ],
        "sales": [
            "Analyse deal win/loss rates by rep.",
            "Identify pipeline bottlenecks by stage.",
            "Forecast revenue from current pipeline.",
        ],
        "logistics": [
            "Track average delivery times by route.",
            "Identify most common delivery failures.",
            "Optimise carrier selection by cost-performance.",
        ],
        "general": [
            "Explore correlations between numeric columns.",
            "Check for seasonality if date columns are present.",
            "Segment data by categorical columns.",
        ],
    }
    return tips.get(domain, tips["general"])
