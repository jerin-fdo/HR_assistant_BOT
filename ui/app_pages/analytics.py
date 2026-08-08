"""
Analytics dashboard — query history, confidence trends, guardrail stats, KG summary.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from datetime import datetime
import streamlit as st
import pandas as pd

from database.db_engine import get_db_session
from database.models import AuditLog
from knowledge_rag.knowledge_graph import get_knowledge_graph
from config.document_categories import CATEGORIES

st.title(":material/bar_chart: Analytics Dashboard")
st.caption("Query history, confidence trends, and knowledge graph statistics.")


@st.cache_data(ttl=60)
def load_audit_data():
    with get_db_session() as session:
        rows = session.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(500).all()
        return [
            {
                "timestamp": r.created_at,
                "query": r.query,
                "confidence": r.confidence_score,
                "latency_ms": r.latency_ms,
                "guardrail": r.guardrail_triggered,
                "guardrail_reason": r.guardrail_reason or "",
                "citations": r.citations or [],
            }
            for r in rows
        ]


@st.cache_data(ttl=120)
def load_kg_stats():
    kg = get_knowledge_graph()
    return kg.stats(), kg.get_category_summary()


audit_data = load_audit_data()
kg_stats, kg_cat_summary = load_kg_stats()

# ── KPI row ───────────────────────────────────────────────────────────────────
total_queries = len(audit_data)
guardrail_count = sum(1 for r in audit_data if r["guardrail"])
avg_confidence = (
    sum(r["confidence"] or 0 for r in audit_data) / total_queries
    if total_queries else 0
)
avg_latency = (
    sum(r["latency_ms"] or 0 for r in audit_data) / total_queries
    if total_queries else 0
)

with st.container(horizontal=True):
    st.metric("Total queries", total_queries, border=True)
    st.metric("Avg confidence", f"{avg_confidence:.0%}", border=True)
    st.metric("Avg latency", f"{avg_latency:.0f} ms", border=True)
    st.metric("Guardrail triggers", guardrail_count, border=True)

st.divider()

# ── Two-column layout ─────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("Confidence over time")
        if audit_data:
            df_conf = pd.DataFrame([
                {"time": r["timestamp"], "confidence": r["confidence"] or 0}
                for r in reversed(audit_data)
            ])
            st.line_chart(df_conf.set_index("time")["confidence"])
        else:
            st.info("No query data yet.")

with col2:
    with st.container(border=True):
        st.subheader("Guardrail trigger rate")
        if total_queries:
            df_guard = pd.DataFrame({
                "status": ["Passed", "Triggered"],
                "count": [total_queries - guardrail_count, guardrail_count],
            })
            st.bar_chart(df_guard.set_index("status")["count"])
        else:
            st.info("No query data yet.")

# ── Latency histogram ─────────────────────────────────────────────────────────
with st.container(border=True):
    st.subheader("Latency distribution (ms)")
    if audit_data:
        df_lat = pd.DataFrame({"latency_ms": [r["latency_ms"] or 0 for r in audit_data]})
        st.bar_chart(df_lat["latency_ms"].value_counts().sort_index())
    else:
        st.info("No data.")

# ── Knowledge graph stats ─────────────────────────────────────────────────────
st.divider()
st.subheader(":material/device_hub: Knowledge graph")

with st.container(horizontal=True):
    for node_type, count in kg_stats.items():
        if node_type != "total_edges":
            st.metric(node_type.capitalize() + " nodes", count, border=True)
    st.metric("Total edges", kg_stats.get("total_edges", 0), border=True)

if kg_cat_summary:
    st.subheader("Documents & entities per category")
    df_kg = pd.DataFrame([
        {"Category": CATEGORIES.get(k, {}).get("display_name", k),
         "Documents": v["documents"],
         "Unique entities": v["unique_entities"]}
        for k, v in kg_cat_summary.items()
    ])
    st.dataframe(df_kg, hide_index=True)

# ── Recent queries table ──────────────────────────────────────────────────────
st.divider()
st.subheader("Recent queries")
if audit_data:
    df_q = pd.DataFrame([
        {
            "Time": str(r["timestamp"])[:19],
            "Query": r["query"][:70] + ("…" if len(r["query"]) > 70 else ""),
            "Confidence": r["confidence"],
            "Latency (ms)": r["latency_ms"],
            "Guardrail": "Yes" if r["guardrail"] else "No",
        }
        for r in audit_data[:50]
    ])
    st.dataframe(
        df_q,
        hide_index=True,
        column_config={
            "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1),
        },
    )
else:
    st.info("No queries logged yet. Use the Chat tab to ask questions.")
