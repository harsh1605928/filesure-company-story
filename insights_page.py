"""AI Business Insights & Downloadable Executive Reports page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.config import DEFAULT_GEMINI_MODEL
from core.database import DatabaseManager
from core.insights import generate_business_insights, render_report_html, render_report_markdown
from core.ui import render_empty_dataset_state, render_hero, render_insight_box, render_section_card


def render_insights(db: DatabaseManager) -> None:
    render_hero("AI Business Insights", "Executive Intelligence & Reports", "Clearly separates verified empirical facts from AI-generated strategic recommendations, with downloadable Markdown and HTML reports.")

    df: pd.DataFrame | None = st.session_state.get("df")
    if df is None:
        if render_empty_dataset_state("Load Dataset First"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        return

    dataset_name = st.session_state.get("dataset_name", "Dataset")
    api_key = st.session_state.get("gemini_api_key", "")
    model = st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL)

    if st.button("✦ Generate Complete Business Analytics Report", type="primary"):
        with st.spinner("Computing verified facts, trends, anomalies, and strategic recommendations..."):
            ins = generate_business_insights(df, dataset_name, api_key=api_key, model=model)
            md = render_report_markdown(ins, df)
            html_doc = render_report_html(ins, md)
            st.session_state["latest_insights"] = ins
            st.session_state["latest_report_md"] = md
            st.session_state["latest_report_html"] = html_doc
            db.save_report(dataset_name=dataset_name, title=f"Executive Report — {dataset_name}", markdown_content=md, session_id=st.session_state.get("session_id"))
            db.log_activity("REPORT", f"Generated business analytics report for '{dataset_name}'", session_id=st.session_state.get("session_id"), dataset_name=dataset_name)

    ins = st.session_state.get("latest_insights")
    if not ins:
        st.info("Click **Generate Complete Business Analytics Report** above to synthesize facts, trends, anomalies, and recommendations.")
        return

    st.markdown(f'<span class="dg-pill dg-pill-cyan">Engine: {ins["source"]}</span> <span class="dg-pill dg-pill-indigo">Generated: {ins["generated_at"]}</span>', unsafe_allow_html=True)
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    render_section_card("Executive Summary", f"Dataset: {ins['dataset_name']}")
    st.write(ins["executive_summary"])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Observed Facts (Verified Data)")
        st.caption("Computed directly from Python/pandas — zero estimation.")
        for f in ins["facts"]:
            render_insight_box(f, variant="fact")
        st.markdown("### Trend Summary")
        render_insight_box(ins["trend_summary"], variant="fact")

    with c2:
        st.markdown("### AI Recommendations & Strategy")
        st.caption("Distinct from observed facts: actionable suggestions to investigate or test.")
        for i, rec in enumerate(ins["recommendations"], start=1):
            render_insight_box(f"{i}. {rec}", variant="ai")
        st.markdown("### Unusual Patterns & Outliers")
        if ins["unusual_patterns"]:
            for u in ins["unusual_patterns"]:
                render_insight_box(u, variant="warn")
        else:
            st.success("No major unusual patterns flagged.")

    st.markdown("---")
    md_doc = st.session_state.get("latest_report_md", "")
    html_doc = st.session_state.get("latest_report_html", "")
    d1, d2, _ = st.columns([1.2, 1.2, 2])
    with d1:
        st.download_button("Download Markdown Report (.md)", data=md_doc.encode("utf-8"), file_name=f"datagenius_report_{dataset_name.replace(' ', '_').lower()}.md", mime="text/markdown", width="stretch")
    with d2:
        st.download_button("Download HTML Report (.html)", data=html_doc.encode("utf-8"), file_name=f"datagenius_report_{dataset_name.replace(' ', '_').lower()}.html", mime="text/html", width="stretch")
