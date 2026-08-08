"""
HR Chat page — conversational interface with citation cards.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
from knowledge_rag.rag_pipeline import run_rag_pipeline
from config.document_categories import CATEGORIES

# ── Page header ───────────────────────────────────────────────────────────────
st.title(":material/policy: HR Policy Assistant")
st.caption("Ask any question about HR, Finance, IT, Operations, Security, Compliance, or Onboarding policies.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header(":material/tune: Options")
    show_confidence = st.toggle("Show confidence score", value=True)
    show_citations = st.toggle("Show citations", value=True)
    show_latency = st.toggle("Show response time", value=False)

    st.divider()
    st.subheader(":material/category: Policy Categories")
    for key, meta in CATEGORIES.items():
        st.markdown(f"- {meta['display_name']}")

    st.divider()
    if st.button(":material/delete: Clear chat", type="secondary"):
        st.session_state.messages = []
        st.rerun()

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Suggestion chips (shown before first message) ─────────────────────────────
SUGGESTIONS = {
    ":material/event_available: Annual leave": "How many days of annual leave am I entitled to?",
    ":material/home_work: Work from home": "What is the work from home policy?",
    ":material/medical_services: Sick leave": "What is the sick leave policy?",
    ":material/badge: Probation period": "How long is the probation period for new employees?",
    ":material/gavel: Code of conduct": "What does the code of conduct say about disciplinary action?",
}

if not st.session_state.messages:
    st.markdown("**Try asking:**")
    selected = st.pills(
        "Suggestions",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
    )
    if selected:
        st.session_state.messages.append({"role": "user", "content": SUGGESTIONS[selected]})
        st.rerun()

# ── Chat history ──────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=":material/policy:" if msg["role"] == "assistant" else None):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and show_citations and msg.get("citations"):
            with st.expander(f":material/library_books: {len(msg['citations'])} source(s)", expanded=False):
                for c in msg["citations"]:
                    st.markdown(
                        f"**{c['document_name']}** &nbsp;|&nbsp; "
                        f":material/category: {c.get('category', 'HR')} &nbsp;|&nbsp; "
                        f":material/description: {c['section']} &nbsp;|&nbsp; "
                        f"Page {c['page']} &nbsp;|&nbsp; "
                        f"Effective: {c['effective_date']}"
                    )

        if msg["role"] == "assistant":
            meta_parts = []
            if show_confidence and msg.get("confidence_score") is not None:
                score = msg["confidence_score"]
                color = "green" if score >= 0.7 else "orange" if score >= 0.4 else "red"
                meta_parts.append(f":{color}[Confidence: {score:.0%}]")
            if show_latency and msg.get("latency_ms") is not None:
                meta_parts.append(f":gray[{msg['latency_ms']}ms]")
            if msg.get("guardrail_triggered"):
                meta_parts.append(":orange[:material/shield: Guardrail triggered]")
            if meta_parts:
                st.caption(" &nbsp;·&nbsp; ".join(meta_parts))

# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask an HR policy question…", submit_mode="disable"):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=":material/policy:"):
        with st.spinner("Searching policies…"):
            result = run_rag_pipeline(prompt)

        answer = result["answer"]
        st.markdown(answer)

        citations = result.get("citations", [])
        if show_citations and citations:
            with st.expander(f":material/library_books: {len(citations)} source(s)", expanded=False):
                for c in citations:
                    st.markdown(
                        f"**{c['document_name']}** &nbsp;|&nbsp; "
                        f":material/category: {c.get('category', 'HR')} &nbsp;|&nbsp; "
                        f":material/description: {c['section']} &nbsp;|&nbsp; "
                        f"Page {c['page']} &nbsp;|&nbsp; "
                        f"Effective: {c['effective_date']}"
                    )

        meta_parts = []
        if show_confidence:
            score = result.get("confidence_score", 0)
            color = "green" if score >= 0.7 else "orange" if score >= 0.4 else "red"
            meta_parts.append(f":{color}[Confidence: {score:.0%}]")
        if show_latency:
            meta_parts.append(f":gray[{result.get('latency_ms', 0)}ms]")
        if result.get("guardrail_triggered"):
            meta_parts.append(":orange[:material/shield: Guardrail triggered]")
        if meta_parts:
            st.caption(" &nbsp;·&nbsp; ".join(meta_parts))

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "citations": citations,
        "confidence_score": result.get("confidence_score"),
        "latency_ms": result.get("latency_ms"),
        "guardrail_triggered": result.get("guardrail_triggered", False),
    })
