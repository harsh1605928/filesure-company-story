"""Dashboard page: Executive KPIs, overview charts, quick actions, and recent activity."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.data_loader import get_dataset_profile
from core.database import DatabaseManager
from core.eda import find_key_columns, generate_factual_highlights
from core.ui import (
    format_number,
    render_activity_row,
    render_empty_dataset_state,
    render_hero,
    render_insight_box,
    render_kpi_cards,
    render_section_card,
)
from core.visualizer import build_chart_from_spec


def render_dashboard(db: DatabaseManager) -> None:
    render_hero(
        "Executive Analytics",
        "DataGenius AI Command Center",
        "Real-time dataset KPIs, interactive intelligence, automated anomaly tracking, and analytical activity.",
    )

    df: pd.DataFrame | None = st.session_state.get("df")
    dataset_name: str = st.session_state.get("dataset_name", "No dataset")

    if df is None:
        if render_empty_dataset_state("Upload Data or Load Demo"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        st.markdown("### Quick Workspace Stats")
        stats = db.get_stats()
        render_kpi_cards(
            [
                {"label": "Chat Sessions", "value": str(stats["sessions"]), "delta": "Stored in SQLite", "color": "#6366F1"},
                {"label": "Messages Logged", "value": str(stats["messages"]), "delta": "Conversation memory", "color": "#22D3EE"},
                {"label": "Analyses Run", "value": str(stats["analyses"]), "delta": "Activity records", "color": "#10B981"},
                {"label": "Saved Reports", "value": str(stats["reports"]), "delta": "Downloadable artifacts", "color": "#8B5CF6"},
            ]
        )
        return

    profile = get_dataset_profile(df)
    keys = find_key_columns(df)

    render_kpi_cards(
        [
            {"label": "Total Records", "value": f"{profile['rows']:,}", "delta": f"Memory: {profile['memory_mb']:.2f} MB", "color": "#6366F1"},
            {"label": "Total Columns", "value": str(profile["columns"]), "delta": f"{profile['numeric_count']} num · {profile['categorical_count']} cat · {profile['datetime_count']} date", "color": "#22D3EE"},
            {"label": "Missing Values", "value": f"{profile['missing_cells']:,}", "delta": f"{profile['missing_pct']:.2f}% of all cells", "color": "#F59E0B" if profile["missing_cells"] > 0 else "#10B981"},
            {"label": "Duplicate Rows", "value": f"{profile['duplicate_rows']:,}", "delta": "Clean" if profile["duplicate_rows"] == 0 else "Cleanup recommended", "color": "#F43F5E" if profile["duplicate_rows"] > 0 else "#10B981"},
        ]
    )

    biz_kpis = []
    if keys["revenue"] and keys["revenue"] in df.columns:
        biz_kpis.append({"label": f"Total {keys['revenue'].title()}", "value": format_number(df[keys["revenue"]].sum(skipna=True)), "delta": f"Avg {format_number(df[keys['revenue']].mean(skipna=True))} / row", "color": "#10B981"})
    if keys["profit"] and keys["profit"] in df.columns:
        total_prof = float(df[keys["profit"]].sum(skipna=True))
        margin_txt = f"Margin: {total_prof / float(df[keys['revenue']].sum(skipna=True)) * 100:.1f}%" if keys["revenue"] and df[keys["revenue"]].sum(skipna=True) else "Net sum"
        biz_kpis.append({"label": f"Total {keys['profit'].title()}", "value": format_number(total_prof), "delta": margin_txt, "color": "#8B5CF6"})
    if keys["quantity"] and keys["quantity"] in df.columns:
        biz_kpis.append({"label": f"Total {keys['quantity'].title()}", "value": format_number(df[keys["quantity"]].sum(skipna=True)), "delta": f"Median {format_number(df[keys['quantity']].median(skipna=True))}", "color": "#22D3EE"})
    if keys["rating"] and keys["rating"] in df.columns:
        biz_kpis.append({"label": f"Avg {keys['rating'].replace('_', ' ').title()}", "value": f"{df[keys['rating']].mean(skipna=True):.2f}", "delta": f"Range: {df[keys['rating']].min(skipna=True):.1f} – {df[keys['rating']].max(skipna=True):.1f}", "color": "#F59E0B"})
    if biz_kpis:
        render_kpi_cards(biz_kpis)

    col_left, col_right = st.columns([1.35, 1])
    num_cols = profile["col_types"]["numeric"]
    cat_cols = profile["col_types"]["categorical"]
    date_col = keys["date"]
    primary_num = keys["revenue"] or (num_cols[0] if num_cols else None)

    with col_left:
        if date_col and primary_num:
            fig = build_chart_from_spec(df, {"type": "line", "x": date_col, "y": primary_num, "agg": "sum", "freq": "ME", "title": f"Monthly {primary_num.replace('_', ' ').title()} Trend"}, height=360)
            if fig:
                st.plotly_chart(fig, width="stretch")
        elif primary_num and cat_cols:
            fig = build_chart_from_spec(df, {"type": "bar", "x": cat_cols[0], "y": primary_num, "agg": "sum", "title": f"{primary_num.replace('_', ' ').title()} by {cat_cols[0]}"}, height=360)
            if fig:
                st.plotly_chart(fig, width="stretch")
        elif primary_num:
            fig = build_chart_from_spec(df, {"type": "histogram", "x": primary_num, "title": f"Distribution of {primary_num}"}, height=360)
            if fig:
                st.plotly_chart(fig, width="stretch")

    with col_right:
        donut_cat = keys["region"] or keys["category"] or (cat_cols[0] if cat_cols else None)
        if donut_cat and primary_num:
            fig2 = build_chart_from_spec(df, {"type": "pie", "x": donut_cat, "y": primary_num, "agg": "sum", "title": f"{primary_num.replace('_', ' ').title()} Share by {donut_cat.replace('_', ' ').title()}"}, height=360)
            if fig2:
                st.plotly_chart(fig2, width="stretch")
        elif len(num_cols) >= 2:
            fig2 = build_chart_from_spec(df, {"type": "heatmap", "title": "Feature Correlation"}, height=360)
            if fig2:
                st.plotly_chart(fig2, width="stretch")

    c_ins, c_act = st.columns([1.2, 1])
    with c_ins:
        render_section_card("Verified Key Highlights", f"Observed directly from {dataset_name}")
        for h in generate_factual_highlights(df):
            render_insight_box(h, variant="fact")
        qa1, qa2, qa3 = st.columns(3)
        with qa1:
            if st.button("✦ Ask AI Analyst", width="stretch", type="primary"):
                st.session_state["current_page"] = "chatbot"
                st.rerun()
        with qa2:
            if st.button("⬡ Open ML Lab", width="stretch"):
                st.session_state["current_page"] = "ml_lab"
                st.rerun()
        with qa3:
            if st.button("◆ Generate Report", width="stretch"):
                st.session_state["current_page"] = "insights"
                st.rerun()

    with c_act:
        render_section_card("Recent Analytical Activity", "Live log persisted in SQLite")
        activities = db.get_recent_activity(limit=8)
        if not activities:
            st.caption("No activity recorded yet.")
        else:
            for item in activities:
                render_activity_row(item["activity_type"], item["summary"], str(item["created_at"])[:16])

    with st.expander(f"Preview Active Dataset: {dataset_name} (first 25 rows)", expanded=False):
        st.dataframe(df.head(25), width="stretch", height=320)
