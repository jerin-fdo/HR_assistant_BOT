"""
DeepEval evaluation dashboard — run test suites and inspect metric scores.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd

from evaluation.evaluator import run_single_evaluation, run_full_suite, load_eval_history
from evaluation.test_cases import HR_TEST_CASES
from evaluation.metrics import METRIC_LABELS

# ── Page header ───────────────────────────────────────────────────────────────
st.title(":material/science: DeepEval — RAG Evaluation")
st.caption("Evaluate answer quality using Faithfulness, Relevancy, Precision, Recall, and Hallucination metrics.")

METRIC_NAMES = list(METRIC_LABELS.values())
CATEGORIES = sorted({c.category for c in HR_TEST_CASES})


# ── Helper renderers (defined before tabs reference them) ─────────────────────

def _score_badge(score) -> str:
    if score is None:
        return ":gray[N/A]"
    if score >= 0.7:
        return f":green[{score:.2f}]"
    if score >= 0.4:
        return f":orange[{score:.2f}]"
    return f":red[{score:.2f}]"


def _render_single_result(result: dict):
    """Display a single evaluation result."""
    metrics = result.get("metrics", {})
    overall = result.get("overall_score")

    with st.container(border=True):
        st.markdown(f"**Question:** {result['question']}")
        st.markdown(f"**Answer:** {result['actual_output']}")
        st.caption(
            f"Confidence: {result.get('confidence_score', 0):.0%} · "
            f"Latency: {result.get('latency_ms', 0)}ms · "
            f"Overall DeepEval score: {_score_badge(overall)}"
        )

    st.subheader("Metric scores")
    with st.container(horizontal=True):
        for metric_name, data in metrics.items():
            score = data.get("score")
            label = data.get("label", metric_name)
            delta_str = "PASS" if data.get("passed") else ("FAIL" if data.get("passed") is False else "N/A")
            st.metric(label, f"{score:.2f}" if score is not None else "N/A", delta_str, border=True)

    with st.expander(":material/info: Metric reasons"):
        for metric_name, data in metrics.items():
            reason = data.get("reason", "")
            if reason:
                st.markdown(f"**{data.get('label', metric_name)}:** {reason}")


def _render_suite_results(results: list):
    """Display suite results as a summary table + bar chart."""
    st.success(f":material/check_circle: Suite complete — {len(results)} cases evaluated")

    rows = []
    for r in results:
        row = {
            "Category": r.get("category", "—"),
            "Question": r.get("question", "")[:60] + "…",
            "Overall": r.get("overall_score"),
        }
        for metric_name, label in METRIC_LABELS.items():
            row[label] = r.get("metrics", {}).get(metric_name, {}).get("score")
        rows.append(row)

    df = pd.DataFrame(rows)

    st.subheader("Results table")
    st.dataframe(
        df,
        hide_index=True,
        column_config={
            "Overall": st.column_config.ProgressColumn("Overall", min_value=0, max_value=1),
            **{label: st.column_config.ProgressColumn(label, min_value=0, max_value=1)
               for label in METRIC_LABELS.values()},
        },
    )

    numeric_cols = [c for c in df.columns if c not in ("Category", "Question")]
    avg = df[numeric_cols].mean().dropna()
    if not avg.empty:
        st.subheader("Average scores")
        st.bar_chart(avg)


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_run, tab_history, tab_cases = st.tabs([
    ":material/play_circle: Run evaluation",
    ":material/history: Past results",
    ":material/list_alt: Test cases",
])

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — Run evaluation
# ═══════════════════════════════════════════════════════════════════════════
with tab_run:
    col_left, col_right = st.columns([1, 2])

    with col_left:
        with st.container(border=True):
            st.subheader(":material/settings: Run settings")
            run_mode = st.segmented_control(
                "Mode",
                ["Single question", "Full suite"],
                default="Single question",
            )

            if run_mode == "Full suite":
                cat_filter = st.selectbox(
                    "Category filter",
                    ["All categories"] + CATEGORIES,
                )
                max_cases = st.slider("Max test cases", 1, len(HR_TEST_CASES), len(HR_TEST_CASES))
                selected_cat = None if cat_filter == "All categories" else cat_filter
            else:
                preset_options = {f"[{c.category.upper()}] {c.input}": c for c in HR_TEST_CASES}
                preset_choice = st.selectbox("Pick a test case or type below", ["Custom…"] + list(preset_options.keys()))
                if preset_choice == "Custom…":
                    custom_q = st.text_area("Question", placeholder="Enter your HR question…")
                    custom_exp = st.text_area("Expected answer", placeholder="What should the ideal answer say?")
                else:
                    tc = preset_options[preset_choice]
                    custom_q = tc.input
                    custom_exp = tc.expected_output

            run_btn = st.button(":material/play_arrow: Run evaluation", type="primary")

    with col_right:
        if run_btn:
            if run_mode == "Single question":
                if not custom_q or not custom_exp:
                    st.warning("Please enter both a question and expected answer.")
                else:
                    with st.spinner("Running evaluation (this may take 1–2 minutes)…"):
                        result = run_single_evaluation(custom_q, custom_exp)
                    st.success(":material/check_circle: Evaluation complete")
                    _render_single_result(result)

            else:  # Full suite
                progress = st.progress(0, text="Starting…")
                status = st.empty()
                results_placeholder = st.empty()

                cases = HR_TEST_CASES
                if selected_cat:
                    cases = [c for c in cases if c.category == selected_cat]
                cases = cases[:max_cases]

                all_results = []
                for i, hr_case in enumerate(cases):
                    status.info(f"Evaluating [{i+1}/{len(cases)}]: {hr_case.input[:60]}…")
                    progress.progress((i + 1) / len(cases), text=f"{i+1}/{len(cases)}")
                    try:
                        r = run_single_evaluation(hr_case.input, hr_case.expected_output)
                        r["category"] = hr_case.category
                        all_results.append(r)
                    except Exception as e:
                        all_results.append({"question": hr_case.input, "error": str(e), "overall_score": None})

                status.empty()
                progress.empty()
                _render_suite_results(all_results)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — Past results
# ═══════════════════════════════════════════════════════════════════════════
with tab_history:
    history = load_eval_history(limit=100)

    if not history:
        st.info("No past evaluations yet. Run an evaluation to see results here.")
    else:
        rows = []
        for r in history:
            row = {
                "Timestamp": r.get("timestamp", "")[:19],
                "Category": r.get("category", "—"),
                "Question": r.get("question", "")[:55] + "…",
                "Overall": r.get("overall_score"),
                "Confidence": r.get("confidence_score"),
                "Latency (ms)": r.get("latency_ms"),
                "Guardrail": "Yes" if r.get("guardrail_triggered") else "No",
            }
            for metric_name, label in METRIC_LABELS.items():
                row[label] = r.get("metrics", {}).get(metric_name, {}).get("score")
            rows.append(row)

        df_hist = pd.DataFrame(rows)
        st.subheader(f"{len(df_hist)} evaluation records")
        st.dataframe(
            df_hist,
            hide_index=True,
            column_config={
                "Overall": st.column_config.ProgressColumn("Overall", min_value=0, max_value=1),
                "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1),
                **{label: st.column_config.ProgressColumn(label, min_value=0, max_value=1)
                   for label in METRIC_LABELS.values()},
            },
        )

        # Average scores chart
        numeric = df_hist[[l for l in METRIC_LABELS.values() if l in df_hist.columns]].mean().dropna()
        if not numeric.empty:
            st.subheader("Average metric scores (all history)")
            st.bar_chart(numeric)

        # Download
        csv = df_hist.to_csv(index=False).encode()
        st.download_button(
            ":material/download: Download CSV",
            csv,
            "eval_history.csv",
            "text/csv",
        )


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — Test cases
# ═══════════════════════════════════════════════════════════════════════════
with tab_cases:
    st.subheader(f"{len(HR_TEST_CASES)} pre-defined test cases")
    cat_tabs = st.tabs([cat.upper() for cat in CATEGORIES])
    for i, cat in enumerate(CATEGORIES):
        with cat_tabs[i]:
            for tc in [c for c in HR_TEST_CASES if c.category == cat]:
                with st.expander(tc.input):
                    st.markdown(f"**Expected answer:** {tc.expected_output}")
                    st.caption(f"Tags: {', '.join(tc.tags)}")
