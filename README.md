# 📊 DataSense AI

**Conversational CSV Analytics Platform** — Built with FastAPI + Streamlit + Polars + OpenAI

A full-stack analytics app for non-technical users: upload a dataset, then clean, profile and explore it, ask questions in plain English (answered with generated SQL), detect anomalies and export a report.

---

## ✨ Features (18 modules)

| # | Feature | Description |
|---|---------|-------------|
| 1 | **BI Dashboard** | KPI cards, trend indicators, segment analysis, executive summary |
| 2 | **ML Recommendations** | Auto-detect which ML models suit the dataset |
| 3 | **Domain Classifier** | Identifies retail, finance, HR, healthcare, etc. |
| 4 | **Anomaly Detection** | Isolation Forest + IQR flagging |
| 5 | **NL → SQL** | Natural language to SQL, executed live against the data |
| 6 | **AI Chat** | GPT-4o-mini answers questions about your dataset |
| 7 | **Time Series** | Trends, moving averages, seasonality, linear forecast |
| 8 | **Voice Analytics** | Upload audio → Whisper transcription → AI answer |
| 9 | **Data Quality Score** | 0–100 score with A–F grade across 4 dimensions |
| 10 | **Feature Engineering** | Suggests derived, interaction, and time features |
| 11 | **PDF Report** | Full multi-page analysis PDF via ReportLab |
| 12 | **Performance Monitor** | Tracks pipeline timing and system resource usage |
| 13 | **Data Lineage** | Complete transformation log with timeline |
| 14 | **Query Suggestions** | Contextual questions generated from the schema |
| 15 | **Multi-File Analytics** | Upload multiple CSVs, auto-join, compare |
| 16 | **Session Management** | SQLite-backed persistent sessions |
| 17 | **Multi-Audience Chat** | Beginner / Analyst / Executive / Technical responses |
| 18 | **SHAP / XAI** | Random Forest + SHAP for explainable feature importance |

---

## 🚀 Quick Start (Local)

### 1. Clone & configure

```bash
git clone https://github.com/athacoder/datasense-ai.git
cd datasense-ai
cp .env.example .env
# Edit .env — set OPENAI_API_KEY=sk-your-key
```

No OpenAI key? The backend talks to any OpenAI-compatible server, so it runs free on
[Ollama](https://ollama.com): `ollama pull qwen2.5:7b`, then set
`OPENAI_BASE_URL=http://localhost:11434/v1`, `OPENAI_API_KEY=ollama` and
`OPENAI_MODEL=qwen2.5:7b` in `.env`. Everything except voice questions (Whisper) works.

**Scale check:** a 500,000-row, 11 MB CSV goes through upload, cleaning, profiling and
insights in about 2 s on a laptop (Polars, no LLM key set).

### 2. Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run both services

**Terminal 1 — FastAPI backend:**
```bash
uvicorn backend.main:app --reload --port 8000
```

**Terminal 2 — Streamlit frontend:**
```bash
streamlit run frontend/app.py --server.port 8501
```

Open: http://localhost:8501

---

## 🐳 Docker

```bash
# Build and run
docker-compose up --build

# App is at http://localhost:8501
```

---

## ☁️ Deploy to Render (Free Tier)

1. Push to GitHub
2. Create a new **Web Service** on [render.com](https://render.com)
3. Set Build Command: `pip install -r requirements.txt`
4. Set Start Command: `supervisord -c supervisord.conf`
5. Add environment variable: `OPENAI_API_KEY=sk-your-key`
6. Port: `8501`

> **Note:** Free tier instances sleep after 15 min inactivity. Upgrade for always-on.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│  Docker Container (supervisord)                      │
│                                                      │
│  ┌──────────────────┐    ┌────────────────────────┐ │
│  │  Streamlit :8501  │────│   FastAPI :8000         │ │
│  │  (Frontend)       │    │   (Backend API)         │ │
│  └──────────────────┘    └────────────┬───────────┘ │
│                                        │             │
│       ┌────────────────────────────────┤             │
│       │   Services                     │             │
│       │   ├── Ingestion (Polars)       │             │
│       │   ├── Cleaning                 │             │
│       │   ├── EDA + Charts (Plotly)   │             │
│       │   ├── AI Chat (OpenAI)         │             │
│       │   ├── NL→SQL (SQLite)          │             │
│       │   ├── Anomaly (sklearn)        │             │
│       │   ├── SHAP / XAI               │             │
│       │   └── Report (ReportLab)       │             │
│       │                                │             │
│       │   Storage                      │             │
│       │   ├── Sessions (SQLite)        │             │
│       │   ├── DataFrames (Parquet)     │             │
│       │   └── Cache (diskcache)        │             │
└───────┴────────────────────────────────┘─────────────
```

---

## 🧪 Tests

```bash
pytest tests/ -v
```

---

## 📦 Tech Stack

- **Backend:** FastAPI + Uvicorn
- **Frontend:** Streamlit
- **Data:** Polars (lazy loading) + PyArrow
- **AI:** OpenAI GPT-4o-mini + Whisper
- **ML:** scikit-learn + SHAP
- **Charts:** Plotly
- **PDF:** ReportLab
- **Cache:** diskcache (Redis-compatible API — swap with redis-py for prod)
- **DB:** SQLite (swap with PostgreSQL for prod)
- **Deploy:** Docker + supervisord → Render / Railway

---

## 📈 Scaling Path

The backend is built to scale. When you're ready:

| Now | Future |
|-----|--------|
| SQLite (sessions) | PostgreSQL |
| diskcache | Redis |
| Single worker | Multiple Uvicorn workers |
| /tmp file storage | S3 / GCS / Azure Blob |
| Polars in-memory | Polars lazy streaming |

---

## 🎓 Learning Notes

This project covers core data analyst skills:

- **Data cleaning** — null handling, deduplication, type coercion
- **EDA** — statistical moments, correlation, skewness, outliers
- **SQL** — natural language → SQL → live query execution
- **Visualisation** — histograms, boxplots, scatter, heatmaps, time series
- **ML** — feature importance, clustering, anomaly detection
- **AI integration** — prompt engineering, context management, multi-turn chat
- **Software engineering** — REST API design, caching, sessions, Docker
