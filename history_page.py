"""SQLite Chat History, Saved Reports, Activity Log, and Export Center page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.database import DatabaseManager
from core.ui import render_activity_row, render_hero, render_kpi_cards, render_section_card


def render_history(db: DatabaseManager) -> None:
    render_hero("Persistence & Exports", "Chat History & Export Center", "Browse SQLite-backed conversation sessions, saved analytical reports, activity logs, and download datasets or prediction artifacts.")

    stats = db.get_stats()
    render_kpi_cards(
        [
            {"label": "Sessions", "value": str(stats["sessions"]), "delta": "Saved in SQLite", "color": "#6366F1"},
            {"label": "Messages", "value": str(stats["messages"]), "delta": "Full Q&A history", "color": "#22D3EE"},
            {"label": "Activity Events", "value": str(stats["analyses"]), "delta": "Audit trail", "color": "#10B981"},
            {"label": "Saved Reports", "value": str(stats["reports"]), "delta": "Markdown exports", "color": "#8B5CF6"},
        ]
    )

    tab_sessions, tab_reports, tab_logs, tab_exports = st.tabs(["Chat Sessions", "Saved Reports", "Activity Log", "Quick Exports"])

    with tab_sessions:
        sessions = db.list_sessions()
        if not sessions:
            st.info("No chat sessions saved yet. Ask a question in **AI Data Analyst** to begin.")
        else:
            for s in sessions:
                c1, c2, c3 = st.columns([3.2, 0.9, 0.9])
                with c1:
                    st.markdown(f'<div class="dg-card" style="padding:0.75rem 1rem; margin-bottom:0.4rem;"><div class="dg-card-title">{s["title"]}</div><div class="dg-card-sub" style="margin-bottom:0;">Dataset: {s.get("dataset_name") or "N/A"} · {s["message_count"]} msgs · Updated {str(s["updated_at"])[:16]}</div></div>', unsafe_allow_html=True)
                with c2:
                    if st.button("Open", key=f"open_{s['session_id']}", width="stretch"):
                        st.session_state["session_id"] = s["session_id"]
                        st.session_state["current_page"] = "chatbot"
                        st.rerun()
                with c3:
                    if st.button("Delete", key=f"del_{s['session_id']}", width="stretch"):
                        db.delete_session(s["session_id"])
                        if st.session_state.get("session_id") == s["session_id"]:
                            st.session_state["session_id"] = None
                        st.rerun()
                with st.expander(f"Preview transcript ({s['session_id']})", expanded=False):
                    msgs = db.get_messages(s["session_id"])
                    if not msgs:
                        st.caption("Empty session.")
                    for m in msgs:
                        prefix = "**You:**" if m["role"] == "user" else "**DataGenius AI:**"
                        st.markdown(f"{prefix} {m['content'][:500]}")

    with tab_reports:
        reports = db.list_reports()
        if not reports:
            st.info("No saved reports yet. Generate one in **AI Insights**.")
        else:
            for r in reports:
                with st.expander(f"{r['title']} — {str(r['created_at'])[:16]}", expanded=False):
                    st.markdown(r["markdown_content"])
                    st.download_button("Download Report (.md)", data=r["markdown_content"].encode("utf-8"), file_name=f"report_{r['id']}.md", mime="text/markdown", key=f"dl_rep_{r['id']}")

    with tab_logs:
        logs = db.get_recent_activity(limit=50)
        if not logs:
            st.info("No analytical activity recorded yet.")
        else:
            for item in logs:
                render_activity_row(item["activity_type"], item["summary"], str(item["created_at"])[:16])

    with tab_exports:
        render_section_card("Export Center", "Download cleaned datasets, ML outputs, and analytics artifacts.")
        df: pd.DataFrame | None = st.session_state.get("df")
        dataset_name = st.session_state.get("dataset_name", "dataset").replace(" ", "_").lower()
        if df is not None:
            st.download_button("Download Active / Cleaned Dataset (CSV)", data=df.to_csv(index=False).encode("utf-8"), file_name=f"cleaned_{dataset_name}.csv", mime="text/csv")
        else:
            st.caption("Load a dataset to enable CSV export.")

        bundle = st.session_state.get("ml_bundle")
        if bundle:
            best = bundle["best_model_name"]
            st.download_button(f"Download Best Model Predictions — {best} (CSV)", data=bundle["models"][best]["predictions_df"].to_csv(index=False).encode("utf-8"), file_name=f"predictions_{bundle['target_col']}.csv", mime="text/csv")

        iso = st.session_state.get("anomaly_result")
        if iso:
            st.download_button("Download Detected Anomalies (CSV)", data=iso["anomalies_df"].to_csv(index=False).encode("utf-8"), file_name="anomalies.csv", mime="text/csv")

        km = st.session_state.get("kmeans_result")
        if km:
            st.download_button("Download K-Means Segmented Dataset (CSV)", data=km["clustered_df"].to_csv(index=False).encode("utf-8"), file_name="kmeans_segments.csv", mime="text/csv")
