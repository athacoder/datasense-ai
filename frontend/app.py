"""
DataSense AI — Streamlit Frontend
Nav uses st.session_state.active_page (not widget key) to avoid the
"cannot be modified after widget is instantiated" Streamlit error.
"""

import os, json
import plotly.io as pio
import requests
import streamlit as st

API_BASE = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="DataSense AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

*,html,body{box-sizing:border-box;}
.stApp{background:#0C0C14!important;font-family:'Inter',-apple-system,sans-serif!important;}
.main .block-container{padding-top:2rem!important;padding-bottom:2rem!important;max-width:1200px!important;}

/* Typography */
h1,h2,h3,h4,h5,h6,p,span,div,label,li{font-family:'Inter',-apple-system,sans-serif!important;}
h1{color:#F1F5F9!important;font-weight:700!important;letter-spacing:-0.03em;}
h2{color:#E2E8F0!important;font-weight:600!important;letter-spacing:-0.02em;}
h3{color:#CBD5E1!important;font-weight:600!important;}
p,.stMarkdown{color:#94A3B8!important;line-height:1.65!important;}
.stMarkdown h1,.stMarkdown h2,.stMarkdown h3{color:#F1F5F9!important;}

/* Sidebar */
section[data-testid="stSidebar"]{background:#09090F!important;border-right:1px solid rgba(255,255,255,0.05)!important;}
section[data-testid="stSidebar"] > div{padding-top:1.5rem!important;}

/* Sidebar radio as nav — hide label + circles */
section[data-testid="stSidebar"] [data-testid="stRadio"] > label{display:none!important;}
section[data-testid="stSidebar"] [data-testid="stRadio"] > div{display:flex;flex-direction:column;gap:2px;}
section[data-testid="stSidebar"] [data-testid="stRadio"] label{
    padding:0.55rem 1rem!important;border-radius:8px!important;
    color:#64748B!important;font-size:0.85rem!important;font-weight:500!important;
    cursor:pointer!important;transition:background 0.15s ease,color 0.15s ease!important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{
    background:rgba(99,102,241,0.08)!important;color:#C4C4D8!important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] input[type="radio"]{display:none!important;}
section[data-testid="stSidebar"] .stButton>button{
    background:transparent!important;color:#64748B!important;border:none!important;
    text-align:left!important;padding:0.55rem 1rem!important;font-size:0.85rem!important;
    font-weight:500!important;border-radius:8px!important;width:100%!important;
    transition:all 0.15s ease!important;box-shadow:none!important;
}
section[data-testid="stSidebar"] .stButton>button:hover{
    background:rgba(99,102,241,0.08)!important;color:#C4C4D8!important;transform:none!important;
}

/* Main buttons */
.main .stButton>button{
    background:#6366F1!important;color:#fff!important;border:none!important;
    border-radius:8px!important;font-weight:500!important;font-size:0.875rem!important;
    padding:0.5rem 1.25rem!important;transition:background 0.2s ease,transform 0.1s ease,box-shadow 0.2s ease!important;
}
.main .stButton>button:hover{background:#4F46E5!important;transform:translateY(-1px)!important;box-shadow:0 4px 20px rgba(99,102,241,0.3)!important;}
.main .stButton>button:active{transform:translateY(0)!important;}

/* File upload — large box */
[data-testid="stFileUploadDropzone"]{
    background:#111118!important;border:2px dashed rgba(99,102,241,0.35)!important;
    border-radius:16px!important;min-height:240px!important;
    display:flex!important;align-items:center!important;justify-content:center!important;
    padding:3rem 2rem!important;transition:border-color 0.2s ease,background 0.2s ease!important;
}
[data-testid="stFileUploadDropzone"]:hover{border-color:rgba(99,102,241,0.7)!important;background:#13131E!important;}
[data-testid="stFileUploadDropzone"] p,[data-testid="stFileUploadDropzone"] span{color:#64748B!important;font-size:0.95rem!important;}
[data-testid="stFileUploaderFileName"]{color:#A5B4FC!important;}

/* Inputs */
.stTextInput input,.stTextArea textarea{
    background:#111118!important;border:1px solid rgba(255,255,255,0.09)!important;
    border-radius:8px!important;color:#F1F5F9!important;font-family:'Inter',sans-serif!important;
    transition:border-color 0.2s ease!important;
}
.stTextInput input:focus,.stTextArea textarea:focus{border-color:rgba(99,102,241,0.6)!important;box-shadow:0 0 0 3px rgba(99,102,241,0.12)!important;}

/* Chat input */
[data-testid="stChatInput"]{background:#111118!important;border:1px solid rgba(255,255,255,0.09)!important;border-radius:12px!important;}
[data-testid="stChatInput"] textarea{background:transparent!important;border:none!important;color:#F1F5F9!important;}

/* Selectbox */
.stSelectbox>div>div{background:#111118!important;border:1px solid rgba(255,255,255,0.09)!important;border-radius:8px!important;color:#F1F5F9!important;}

/* Metrics */
[data-testid="metric-container"]{background:#111118!important;border:1px solid rgba(255,255,255,0.07)!important;border-radius:12px!important;padding:1rem 1.25rem!important;transition:border-color 0.2s ease!important;}
[data-testid="metric-container"]:hover{border-color:rgba(99,102,241,0.3)!important;}
[data-testid="stMetricValue"]{color:#F1F5F9!important;font-weight:700!important;}
[data-testid="stMetricLabel"]{color:#64748B!important;font-size:0.78rem!important;text-transform:uppercase;letter-spacing:0.05em;}

/* Tabs */
.stTabs [data-baseweb="tab-list"]{background:transparent!important;border-bottom:1px solid rgba(255,255,255,0.07)!important;gap:0!important;}
.stTabs [data-baseweb="tab"]{background:transparent!important;color:#64748B!important;font-weight:500!important;font-size:0.875rem!important;padding:0.75rem 1.25rem!important;border-bottom:2px solid transparent!important;transition:color 0.2s ease!important;}
.stTabs [data-baseweb="tab"]:hover{color:#94A3B8!important;}
.stTabs [aria-selected="true"]{color:#818CF8!important;border-bottom-color:#6366F1!important;}
.stTabs [data-baseweb="tab-panel"]{padding-top:1.5rem!important;}

/* Expander */
.streamlit-expanderHeader{background:#111118!important;border:1px solid rgba(255,255,255,0.07)!important;border-radius:8px!important;color:#CBD5E1!important;font-size:0.875rem!important;font-weight:500!important;}
.streamlit-expanderContent{background:#0E0E18!important;border:1px solid rgba(255,255,255,0.05)!important;border-top:none!important;border-radius:0 0 8px 8px!important;}

/* DataFrames */
.stDataFrame{border:1px solid rgba(255,255,255,0.07)!important;border-radius:10px!important;overflow:hidden!important;}

/* Alerts */
.stAlert{border-radius:10px!important;border:none!important;}
.stSpinner>div{border-top-color:#6366F1!important;}
code{background:#0D0D16!important;border:1px solid rgba(255,255,255,0.08)!important;border-radius:6px!important;}
hr{border-color:rgba(255,255,255,0.07)!important;margin:1.25rem 0!important;}

/* Scrollbar */
::-webkit-scrollbar{width:5px;height:5px;}
::-webkit-scrollbar-track{background:transparent;}
::-webkit-scrollbar-thumb{background:#1E1E2E;border-radius:3px;}
::-webkit-scrollbar-thumb:hover{background:#2D2D40;}

/* Page fade-in */
@keyframes fadeUp{from{opacity:0;transform:translateY(10px);}to{opacity:1;transform:translateY(0);}}
.main .block-container>div{animation:fadeUp 0.25s ease both;}

/* Hide Streamlit chrome — deploy button, header decorations, footer */
#MainMenu{visibility:hidden;}
footer{visibility:hidden;}
[data-testid="stDecoration"]{display:none!important;}
[data-testid="stDeployButton"]{display:none!important;}
.stDeployButton{display:none!important;}
header[data-testid="stHeader"] button[kind="headerNoPadding"]{display:none!important;}
header[data-testid="stHeader"]>div:last-child{display:none!important;}
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def api(method: str, path: str, **kwargs):
    url = f"{API_BASE}{path}"
    try:
        r = getattr(requests, method)(url, timeout=180, **kwargs)
        r.raise_for_status()
        return r
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to backend. Ensure uvicorn is running on port 8000.")
        st.stop()
    except requests.HTTPError as e:
        detail = ""
        try: detail = e.response.json().get("detail", "")
        except Exception: pass
        st.error(f"API {e.response.status_code}: {detail or str(e)}")
        return None


def chart(json_str: str, key: str = ""):
    try:
        fig = pio.from_json(json_str)
        st.plotly_chart(fig, use_container_width=True, key=key)
    except Exception as e:
        st.caption(f"Chart render error: {e}")


def stat_row(label, value, color="#94A3B8"):
    return (f'<div style="display:flex;justify-content:space-between;align-items:center;'
            f'padding:0.45rem 0;border-bottom:1px solid rgba(255,255,255,0.05);">'
            f'<span style="color:#64748B;font-size:0.82rem;">{label}</span>'
            f'<span style="color:{color};font-weight:600;font-size:0.82rem;">{value}</span></div>')


# ── Session state ──────────────────────────────────────────────────────────────

for _k, _v in [("active_page","Upload"),("meta",None),
                ("chat_history",[]),("custom_charts",[])]:
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ── Sidebar ────────────────────────────────────────────────────────────────────

NAV_PAGES = ["Upload", "Analysis", "AI Chat", "Deep Features", "Export"]

with st.sidebar:
    st.markdown(
        '<div style="padding:0 1rem 1.5rem;">'
        '<p style="color:#F1F5F9;font-size:1.1rem;font-weight:700;letter-spacing:-0.03em;margin:0;">DataSense AI</p>'
        '<p style="color:#475569;font-size:0.72rem;margin:2px 0 0;text-transform:uppercase;letter-spacing:0.08em;">Analytics Platform</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    # ── Navigation — use index, NOT key="nav" ──────────────────────────────────
    # Writing to a widget's key after instantiation causes StreamlitAPIException.
    # Solution: track active_page separately; drive radio index from it.
    try:
        _nav_idx = NAV_PAGES.index(st.session_state.active_page)
    except ValueError:
        _nav_idx = 0

    _selected = st.radio(
        "",
        NAV_PAGES,
        index=_nav_idx,
        label_visibility="collapsed",
    )
    # Sync back — only updates active_page, never the widget key directly
    st.session_state.active_page = _selected
    page = _selected

    st.markdown("<div style='height:1px;background:rgba(255,255,255,0.05);margin:0.75rem 0;'></div>",
                unsafe_allow_html=True)

    if st.session_state.session_id if "session_id" in st.session_state else None:
        meta   = st.session_state.meta or {}
        grade  = meta.get("quality", {}).get("grade", "—")
        score  = meta.get("quality", {}).get("score", 0)
        rows   = meta.get("eda", {}).get("row_count", 0)
        st.markdown(
            f'<div style="padding:0.75rem 1rem;background:#111118;border:1px solid rgba(255,255,255,0.07);'
            f'border-radius:10px;margin:0 0 0.5rem;">'
            f'<p style="color:#64748B;font-size:0.7rem;text-transform:uppercase;letter-spacing:0.06em;margin:0 0 6px;">Active Session</p>'
            f'<p style="color:#F1F5F9;font-size:0.82rem;font-weight:600;margin:0 0 2px;">{meta.get("filename","—")}</p>'
            f'<p style="color:#475569;font-size:0.75rem;margin:0;">{rows:,} rows · Grade {grade} · {score:.0f}/100</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button("Clear session", use_container_width=True):
            for k in ["session_id","meta","chat_history","custom_charts"]:
                st.session_state[k] = None if k not in ("chat_history","custom_charts") else []
            st.session_state.active_page = "Upload"
            st.rerun()
    else:
        st.markdown('<p style="color:#1E293B;font-size:0.8rem;padding:0 0.5rem;">No active session</p>',
                    unsafe_allow_html=True)

    st.markdown(
        '<div style="position:fixed;bottom:1.5rem;left:0;width:16rem;padding:0 1rem;">'
        '<p style="color:#1E293B;font-size:0.7rem;text-align:center;">FastAPI · Streamlit · Polars · OpenAI</p>'
        '</div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGES
# ══════════════════════════════════════════════════════════════════════════════

def page_upload():
    st.markdown(
        '<h1 style="font-size:2rem;margin-bottom:0.25rem;">Upload Dataset</h1>'
        '<p style="color:#475569;margin-bottom:2rem;">Drop a CSV file to begin automated analysis.</p>',
        unsafe_allow_html=True,
    )
    col_main, col_side = st.columns([3, 1], gap="large")

    with col_main:
        uploaded = st.file_uploader(
            "Drag and drop your CSV here, or click to browse",
            type=["csv","tsv","txt"],
            help="CSV or TSV. Encoding auto-detected. Max 1 GB.",
        )
        if uploaded:
            with st.spinner("Processing — ingesting, cleaning, analysing…"):
                r = api("post", "/api/upload/",
                        files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")})
            if r:
                data = r.json()
                st.session_state.session_id = data["session_id"]
                mr = api("get", f"/api/analysis/{data['session_id']}/summary")
                if mr:
                    st.session_state.meta = mr.json()
                st.success(f"Ready — {data['rows']:,} rows, {data['columns']} columns.")
                # ── Correct nav: set active_page, NOT st.session_state.nav ────
                st.session_state.active_page = "Analysis"
                st.rerun()

    with col_side:
        st.markdown(
            '<div style="background:#111118;border:1px solid rgba(255,255,255,0.07);border-radius:12px;padding:1.25rem;">'
            '<p style="color:#475569;font-size:0.7rem;text-transform:uppercase;letter-spacing:0.07em;margin:0 0 12px;">Accepted formats</p>'
            + stat_row("CSV", "Supported", "#10B981")
            + stat_row("TSV", "Supported", "#10B981")
            + stat_row("Max size", "1 GB")
            + stat_row("Max rows", "500k+")
            + stat_row("Encoding", "Auto-detected")
            + '</div>',
            unsafe_allow_html=True,
        )


def page_analysis():
    sid = st.session_state.get("session_id")
    if not sid:
        st.markdown('<div style="text-align:center;padding:4rem;color:#334155;">No dataset uploaded. Go to Upload.</div>',
                    unsafe_allow_html=True); return

    if not st.session_state.meta:
        with st.spinner("Loading…"):
            r = api("get", f"/api/analysis/{sid}/summary")
            if r: st.session_state.meta = r.json()

    meta     = st.session_state.meta or {}
    eda      = meta.get("eda", {})
    quality  = meta.get("quality", {})
    cleaning = meta.get("cleaning_report", {})
    insights = meta.get("insights", [])
    domain   = meta.get("domain", {})

    st.markdown(
        f'<h1 style="font-size:1.75rem;margin-bottom:0.1rem;">Analysis</h1>'
        f'<p style="color:#475569;margin-bottom:1.5rem;">{meta.get("filename","")}</p>',
        unsafe_allow_html=True,
    )

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Rows",    f"{eda.get('row_count',0):,}")
    c2.metric("Columns", eda.get("column_count",0))
    c3.metric("Quality", f"{quality.get('score',0):.0f}/100")
    c4.metric("Grade",   quality.get("grade","—"))
    c5.metric("Domain",  domain.get("domain","—").title())

    tabs = st.tabs(["Charts","Statistics","Cleaning","Insights","Quality","Domain"])

    with tabs[0]:
        for i, c in enumerate(eda.get("charts",[])):
            chart(c, key=f"auto_{i}")

        st.markdown(
            '<div style="background:#111118;border:1px solid rgba(99,102,241,0.2);'
            'border-radius:14px;padding:1.5rem;margin-top:1.5rem;">'
            '<p style="color:#F1F5F9;font-weight:600;font-size:0.95rem;margin:0 0 4px;">Custom Chart Request</p>'
            '<p style="color:#64748B;font-size:0.82rem;margin:0 0 1rem;">'
            'Describe exactly what you want — chart type, axes, grouping, aggregation. '
            'Typos are handled automatically.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        req = st.text_input(
            "chart_desc",
            placeholder='e.g. "Bar chart of average age grouped by gender, top 10"',
            label_visibility="collapsed",
            key="chart_request_input",
        )
        if st.button("Generate Chart", key="gen_chart_btn") and (req or "").strip():
            with st.spinner("Generating your chart…"):
                r = api("post", f"/api/analysis/{sid}/custom-chart",
                        json={"description": req.strip()})
            if r:
                res = r.json()
                if res.get("error"):
                    st.warning(f"Could not generate chart: {res['error']}")
                elif res.get("chart"):
                    st.session_state.custom_charts.append(res)
                    st.rerun()

        if st.session_state.custom_charts:
            st.markdown(
                f'<p style="color:#475569;font-size:0.8rem;margin:1rem 0 0.5rem;">'
                f'{len(st.session_state.custom_charts)} custom chart(s)</p>',
                unsafe_allow_html=True,
            )
            for i, res in enumerate(reversed(st.session_state.custom_charts)):
                with st.expander(res.get("title", f"Chart {i+1}"), expanded=(i == 0)):
                    if res.get("interpretation"): st.caption(res["interpretation"])
                    chart(res["chart"], key=f"custom_{i}")
            if st.button("Clear custom charts"):
                st.session_state.custom_charts = []
                st.rerun()

    with tabs[1]:
        stats = eda.get("summary_stats", {})
        if stats:
            import pandas as pd
            st.dataframe(pd.DataFrame([{
                "Column": col, "Mean": f"{s.get('mean',0):.3f}",
                "Median": f"{s.get('median',0):.3f}", "Std": f"{s.get('std',0):.3f}",
                "Min": f"{s.get('min',0):.3f}", "Max": f"{s.get('max',0):.3f}",
            } for col, s in stats.items()]), use_container_width=True, hide_index=True)

        cl, cr = st.columns(2)
        with cl:
            st.markdown('<p style="color:#64748B;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.06em;">Skewness</p>', unsafe_allow_html=True)
            for col, val in list(eda.get("skewness",{}).items())[:8]:
                color = "#EF4444" if abs(val)>1 else "#F59E0B" if abs(val)>0.5 else "#64748B"
                st.markdown(stat_row(col, f"{val:.3f}", color), unsafe_allow_html=True)
        with cr:
            st.markdown('<p style="color:#64748B;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.06em;">Missing Values</p>', unsafe_allow_html=True)
            for col, pct in sorted(eda.get("null_percentages",{}).items(), key=lambda x:-x[1])[:8]:
                color = "#EF4444" if pct>20 else "#F59E0B" if pct>5 else "#64748B"
                st.markdown(stat_row(col, f"{pct:.1f}%", color), unsafe_allow_html=True)

    with tabs[2]:
        cl2,cr2 = st.columns(2)
        with cl2:
            st.metric("Before", f"{cleaning.get('rows_before',0):,}")
            st.metric("After",  f"{cleaning.get('rows_after',0):,}")
            st.metric("Removed",f"{cleaning.get('rows_removed',0):,}")
        with cr2:
            st.metric("Duplicates",  cleaning.get("duplicates_removed",0))
            st.metric("Nulls filled",cleaning.get("nulls_filled",0))
            st.metric("Outliers",    cleaning.get("outliers_flagged",0))
        for t in cleaning.get("transformations",[]):
            st.markdown(f'<div style="padding:0.4rem 0.75rem;border-left:2px solid #6366F1;margin:4px 0;font-size:0.82rem;color:#94A3B8;">{t}</div>', unsafe_allow_html=True)
        r2 = api("get", f"/api/analysis/{sid}/sample?n=10")
        if r2:
            import pandas as pd
            st.dataframe(pd.DataFrame(r2.json().get("rows",[])), use_container_width=True, hide_index=True)

    with tabs[3]:
        for ins in insights:
            color = {"high":"#EF4444","medium":"#F59E0B","low":"#10B981"}.get(ins.get("importance","low"),"#475569")
            st.markdown(
                f'<div style="background:#111118;border:1px solid rgba(255,255,255,0.07);border-left:3px solid {color};'
                f'border-radius:0 10px 10px 0;padding:0.85rem 1rem;margin-bottom:8px;">'
                f'<div style="display:flex;gap:8px;margin-bottom:4px;">'
                f'<span style="color:{color};font-size:0.7rem;font-weight:700;text-transform:uppercase;">{ins.get("importance","")}</span>'
                f'<span style="color:#334155;font-size:0.7rem;">{ins.get("category","")}</span></div>'
                f'<p style="color:#CBD5E1;font-size:0.875rem;margin:0;line-height:1.5;">{ins.get("insight","")}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with tabs[4]:
        grade  = quality.get("grade","—")
        score  = quality.get("score",0)
        gcolor = {"A":"#10B981","B":"#3B82F6","C":"#F59E0B","D":"#F97316","F":"#EF4444"}.get(grade,"#475569")
        st.markdown(f'<div style="text-align:center;padding:1.5rem 0;"><p style="font-size:4rem;font-weight:800;color:{gcolor};letter-spacing:-0.04em;margin:0;">Grade {grade}</p><p style="color:#64748B;font-size:0.875rem;margin:6px 0 0;">Score {score:.1f} / 100</p></div>', unsafe_allow_html=True)
        st.caption(quality.get("explanation",""))
        qc1,qc2 = st.columns(2)
        qc1.metric("Completeness", f"{quality.get('completeness',0):.1f}/100")
        qc1.metric("Uniqueness",   f"{quality.get('uniqueness',0):.1f}/100")
        qc2.metric("Consistency",  f"{quality.get('consistency',0):.1f}/100")
        qc2.metric("Validity",     f"{quality.get('validity',0):.1f}/100")
        for rec in quality.get("recommendations",[]):
            st.markdown(f'<div style="padding:0.5rem 0.75rem;background:#111118;border-radius:6px;font-size:0.82rem;color:#94A3B8;margin:4px 0;">{rec}</div>', unsafe_allow_html=True)

    with tabs[5]:
        dom_name = domain.get("domain","—").title()
        conf     = domain.get("confidence",0)
        st.markdown(f'<div style="background:#111118;border:1px solid rgba(255,255,255,0.07);border-radius:12px;padding:1.25rem 1.5rem;margin-bottom:1rem;"><p style="color:#64748B;font-size:0.7rem;text-transform:uppercase;letter-spacing:0.06em;margin:0 0 4px;">Detected Domain</p><p style="color:#F1F5F9;font-size:1.4rem;font-weight:700;margin:0 0 4px;">{dom_name}</p><p style="color:#475569;font-size:0.82rem;margin:0;">Confidence {conf*100:.0f}% — {domain.get("description","")}</p></div>', unsafe_allow_html=True)
        for tip in domain.get("domain_insights",[]):
            st.markdown(f'<div style="padding:0.45rem 0.75rem;border-left:2px solid #6366F1;margin:4px 0;font-size:0.82rem;color:#94A3B8;">{tip}</div>', unsafe_allow_html=True)


def page_chat():
    sid = st.session_state.get("session_id")
    if not sid:
        st.markdown('<div style="text-align:center;padding:4rem;color:#334155;">Upload a dataset first.</div>', unsafe_allow_html=True); return

    st.markdown('<h1 style="font-size:1.75rem;margin-bottom:0.25rem;">AI Chat</h1><p style="color:#475569;margin-bottom:1.5rem;">Ask questions about your data in plain English.</p>', unsafe_allow_html=True)

    ctl1,_,ctl3 = st.columns([3,1,1])
    with ctl1:
        audience = st.selectbox("style", ["analyst","beginner","executive","technical"],
                                format_func=lambda x: {"analyst":"Data Analyst","beginner":"Beginner — plain language","executive":"Executive — brief","technical":"Technical — statistical"}[x],
                                label_visibility="collapsed")
    with ctl3:
        if st.button("Clear", use_container_width=True):
            st.session_state.chat_history = []; st.rerun()

    suggestions = (st.session_state.meta or {}).get("suggestions", [])
    if suggestions:
        with st.expander("Suggested questions", expanded=False):
            cols = st.columns(3)
            for i,s in enumerate(suggestions[:9]):
                if cols[i%3].button(s, key=f"sug_{i}", use_container_width=True):
                    st.session_state._q = s; st.rerun()

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div style="display:flex;justify-content:flex-end;margin:8px 0;"><div style="background:#1D2D5B;border:1px solid rgba(99,102,241,0.2);border-radius:14px 14px 0 14px;padding:0.7rem 1rem;max-width:70%;font-size:0.875rem;color:#E2E8F0;">{msg["content"]}</div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div style="display:flex;margin:8px 0;"><div style="background:#111118;border:1px solid rgba(255,255,255,0.07);border-radius:0 14px 14px 14px;padding:0.7rem 1rem;max-width:80%;font-size:0.875rem;color:#CBD5E1;line-height:1.6;">{msg["content"]}</div></div>', unsafe_allow_html=True)
            if msg.get("chart"): chart(msg["chart"], key=f"cc_{id(msg)}")
            if msg.get("sql"):
                with st.expander("Generated SQL"): st.code(msg["sql"], language="sql")
            if msg.get("sql_result"):
                with st.expander(f"Results — {len(msg['sql_result'])} rows"):
                    import pandas as pd
                    st.dataframe(pd.DataFrame(msg["sql_result"]), use_container_width=True, hide_index=True)

    pending  = getattr(st.session_state, "_q", None)
    question = st.chat_input("Ask anything about your data…") or pending
    if pending: st.session_state._q = None

    if question:
        st.session_state.chat_history.append({"role":"user","content":question})
        with st.spinner("Thinking…"):
            r = api("post", "/api/chat/", json={
                "session_id": sid, "question": question, "audience": audience,
                "history": [{"role":m["role"],"content":m["content"]} for m in st.session_state.chat_history[:-1]][-6:],
            })
        if r:
            d = r.json()
            st.session_state.chat_history.append({"role":"assistant","content":d.get("answer",""),
                                                   "chart":d.get("chart"),"sql":d.get("sql"),"sql_result":d.get("sql_result")})
            st.rerun()


def page_features():
    sid = st.session_state.get("session_id")
    if not sid:
        st.markdown('<div style="text-align:center;padding:4rem;color:#334155;">Upload a dataset first.</div>', unsafe_allow_html=True); return

    st.markdown('<h1 style="font-size:1.75rem;margin-bottom:0.25rem;">Deep Features</h1><p style="color:#475569;margin-bottom:1.5rem;">Advanced analytics modules.</p>', unsafe_allow_html=True)

    tabs = st.tabs(["BI Dashboard","Anomalies","Time Series","NL to SQL",
                    "Feature Engineering","ML Recommendations","SHAP / XAI",
                    "Lineage","Performance","Multi-File"])

    with tabs[0]:
        if st.button("Generate BI Report"):
            with st.spinner("Building report…"):
                r = api("get", f"/api/analysis/{sid}/bi")
            if r:
                bi = r.json()
                st.caption(bi.get("executive_summary",""))
                kpis = bi.get("kpis",[])
                if kpis:
                    cols = st.columns(min(3,len(kpis)))
                    for i,kpi in enumerate(kpis[:6]):
                        arrow = "↑" if kpi["trend_direction"]=="up" else "↓" if kpi["trend_direction"]=="down" else "→"
                        color = "#10B981" if kpi["trend_direction"]=="up" else "#EF4444" if kpi["trend_direction"]=="down" else "#64748B"
                        with cols[i%3]:
                            st.markdown(f'<div style="background:#111118;border:1px solid rgba(255,255,255,0.07);border-radius:12px;padding:1rem 1.25rem;margin-bottom:0.5rem;"><p style="color:#64748B;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.06em;margin:0 0 4px;">{kpi["column"]}</p><p style="color:#F1F5F9;font-size:1.4rem;font-weight:700;margin:0;">{kpi["mean"]:.2f} <span style="color:{color};font-size:0.9rem;">{arrow} {abs(kpi["trend_pct"])}%</span></p></div>', unsafe_allow_html=True)
                for c in bi.get("charts",[]): chart(c, key=f"bi_{id(c)}")
                for rec in bi.get("recommendations",[]): st.markdown(f'<div style="padding:0.45rem 0.75rem;background:#111118;border-radius:6px;font-size:0.82rem;color:#94A3B8;margin:4px 0;">{rec}</div>', unsafe_allow_html=True)

    with tabs[1]:
        if st.button("Run Anomaly Detection"):
            with st.spinner("Detecting…"):
                r = api("get", f"/api/analysis/{sid}/anomalies")
            if r:
                anom = r.json(); st.info(anom.get("summary",""))
                a1,a2,a3 = st.columns(3)
                a1.metric("Found", anom.get("total_anomalies",0))
                a2.metric("Method","Isolation Forest")
                a3.metric("Contamination","5%")
                for c in anom.get("charts",[]): chart(c, key=f"anom_{id(c)}")
                if anom.get("anomaly_rows"):
                    import pandas as pd
                    st.dataframe(pd.DataFrame(anom["anomaly_rows"]).head(10), use_container_width=True, hide_index=True)

    with tabs[2]:
        if st.button("Analyse Time Series"):
            with st.spinner("Analysing…"):
                r = api("get", f"/api/analysis/{sid}/timeseries")
            if r:
                ts = r.json()
                if not ts.get("has_time_series"): st.warning(ts.get("message","No date columns found."))
                else:
                    st.success(f"Date column: `{ts.get('date_column')}`")
                    for res in ts.get("results",[]):
                        color = "#10B981" if res["trend"]=="upward" else "#EF4444" if res["trend"]=="downward" else "#64748B"
                        st.markdown(stat_row(res["metric"], f"{res['trend']} · {res['growth_pct']:+.1f}%", color), unsafe_allow_html=True)
                    for c in ts.get("charts",[]): chart(c, key=f"ts_{id(c)}")

    with tabs[3]:
        nl_q = st.text_input("Question", placeholder='"Show top 5 by revenue"', label_visibility="collapsed")
        if st.button("Execute", key="nl_btn") and nl_q.strip():
            with st.spinner("Generating SQL…"):
                r = api("post", "/api/chat/nl-sql", json={"session_id":sid,"question":nl_q})
            if r:
                res = r.json(); st.code(res.get("sql",""), language="sql")
                if res.get("results"):
                    import pandas as pd
                    st.dataframe(pd.DataFrame(res["results"]), use_container_width=True, hide_index=True)
                    st.caption(f"{res.get('row_count',0)} rows returned")

    with tabs[4]:
        if st.button("Suggest Features"):
            with st.spinner("Analysing…"):
                r = api("get", f"/api/analysis/{sid}/features")
            if r:
                fe = r.json(); st.caption(fe.get("summary",""))
                for sug in fe.get("suggestions",[]):
                    pcolor = {"high":"#EF4444","medium":"#F59E0B","low":"#10B981"}.get(sug["priority"],"#475569")
                    with st.expander(f"{sug['type']} — {sug['feature']}"):
                        st.markdown(stat_row("Priority", sug["priority"].upper(), pcolor), unsafe_allow_html=True)
                        st.markdown(f'<p style="color:#94A3B8;font-size:0.82rem;margin:0.5rem 0;">{sug["rationale"]}</p>', unsafe_allow_html=True)
                        st.code(sug["code_hint"], language="python")

    with tabs[5]:
        if st.button("Get Recommendations"):
            with st.spinner("Analysing…"):
                r = api("get", f"/api/analysis/{sid}/recommendations")
            if r:
                recs = r.json(); st.success(f"Top: {recs.get('top_recommendation','EDA')}")
                for rec in recs.get("recommendations",[]):
                    with st.expander(f"{rec['technique']}  ·  {rec['confidence']*100:.0f}%"):
                        st.markdown(f'<p style="color:#94A3B8;font-size:0.82rem;">{rec["reason"]}</p>', unsafe_allow_html=True)
                        st.caption("Key columns: " + ", ".join(f"`{c}`" for c in rec["columns_needed"][:4]))

    with tabs[6]:
        if st.button("Run SHAP Analysis"):
            with st.spinner("Training model and computing SHAP values (~30s)…"):
                r = api("get", f"/api/analysis/{sid}/xai")
            if r:
                xai = r.json()
                if xai.get("error"): st.warning(xai["error"])
                else:
                    st.markdown(stat_row("Target", xai.get("target_column","")), unsafe_allow_html=True)
                    st.markdown(stat_row("Model",  xai.get("model_type","")), unsafe_allow_html=True)
                    st.caption(xai.get("explanation",""))
                    if xai.get("chart"): chart(xai["chart"], key="xai_chart")

    with tabs[7]:
        r = api("get", f"/api/analysis/{sid}/lineage")
        if r:
            lin = r.json(); st.caption(lin.get("summary",""))
            for step in lin.get("timeline",[]):
                st.markdown(
                    f'<div style="display:flex;gap:0.75rem;align-items:flex-start;padding:0.6rem 0;border-bottom:1px solid rgba(255,255,255,0.05);">'
                    f'<span style="background:#1E1E2E;border-radius:50%;width:28px;height:28px;display:flex;align-items:center;justify-content:center;font-size:0.75rem;color:#6366F1;font-weight:700;flex-shrink:0;">{step["step"]}</span>'
                    f'<div><p style="color:#CBD5E1;font-size:0.82rem;font-weight:500;margin:0;">{step["operation"]}</p>'
                    f'<p style="color:#334155;font-size:0.72rem;margin:2px 0 0;">{step["timestamp"]}</p></div></div>',
                    unsafe_allow_html=True,
                )

    with tabs[8]:
        r = api("get", f"/api/analysis/{sid}/performance")
        if r:
            perf = r.json()
            p1,p2,p3 = st.columns(3)
            p1.metric("Ingest",  f"{perf.get('ingest_sec',0):.2f}s")
            p2.metric("Clean",   f"{perf.get('clean_sec',0):.2f}s")
            p3.metric("EDA",     f"{perf.get('eda_sec',0):.2f}s")
            p4,p5,p6 = st.columns(3)
            p4.metric("Insights",f"{perf.get('insights_sec',0):.2f}s")
            p5.metric("Total",   f"{perf.get('total_sec',0):.2f}s")
            p6.metric("Memory",  f"{perf.get('current_memory_mb',0):.0f} MB")

    with tabs[9]:
        other = st.text_input("Second session ID", placeholder="Upload another file, copy its session ID here")
        strat = st.selectbox("Join strategy", ["auto","inner","left","outer"])
        if st.button("Analyse Together") and (other or "").strip():
            with st.spinner("Joining…"):
                r = api("post", "/api/analysis/multi-file", json={"session_ids":[sid,other.strip()],"join_strategy":strat})
            if r:
                mf = r.json()
                if mf.get("error"): st.error(mf["error"])
                else:
                    st.success(f"{mf.get('files_loaded')} files loaded")
                    st.caption("Common columns: " + ", ".join(f"`{c}`" for c in mf.get("common_columns",[])))
                    if mf.get("merged_summary") and not mf["merged_summary"].get("error"):
                        ms = mf["merged_summary"]
                        st.success(f"Merged: {ms['merged_rows']:,} rows × {ms['merged_columns']} cols")
                    import pandas as pd
                    st.dataframe(pd.DataFrame(mf.get("comparison",[])), use_container_width=True, hide_index=True)


def page_export():
    sid = st.session_state.get("session_id")
    if not sid:
        st.markdown('<div style="text-align:center;padding:4rem;color:#334155;">Upload a dataset first.</div>', unsafe_allow_html=True); return

    st.markdown('<h1 style="font-size:1.75rem;margin-bottom:0.25rem;">Export</h1><p style="color:#475569;margin-bottom:2rem;">Download your analysis results.</p>', unsafe_allow_html=True)

    c1,c2,c3 = st.columns(3, gap="large")
    for col, label, fmt, mime, ext in [
        (c1, "PDF Report",   "pdf",  "application/pdf", "pdf"),
        (c2, "Cleaned CSV",  "csv",  "text/csv",        "csv"),
        (c3, "JSON Export",  "json", "application/json","json"),
    ]:
        with col:
            st.markdown(f'<div style="background:#111118;border:1px solid rgba(255,255,255,0.07);border-radius:14px;padding:1.5rem;min-height:120px;margin-bottom:0.75rem;"><p style="color:#F1F5F9;font-weight:600;font-size:0.95rem;margin:0 0 6px;">{label}</p></div>', unsafe_allow_html=True)
            if st.button(f"Download {label}", use_container_width=True):
                with st.spinner("Preparing…"):
                    r = api("get", f"/api/export/{sid}/{fmt}")
                if r:
                    st.download_button(f"Save {label}", r.content,
                                       f"datasense_{sid[:8]}.{ext}", mime,
                                       use_container_width=True)


# ── Router ─────────────────────────────────────────────────────────────────────
{"Upload":page_upload,"Analysis":page_analysis,"AI Chat":page_chat,
 "Deep Features":page_features,"Export":page_export}[page]()
