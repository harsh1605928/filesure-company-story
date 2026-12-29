"""Intelligent Visualization studio with smart recommendations, custom builder, and chart exports."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.data_loader import get_column_types
from core.database import DatabaseManager
from core.ui import render_empty_dataset_state, render_hero, render_section_card
from core.visualizer import build_chart_from_spec, figure_to_html_bytes, figure_to_png_bytes, recommend_charts


def render_visualizations(db: DatabaseManager) -> None:
    render_hero("Intelligent Visualization", "Interactive Chart Studio", "Explore AI-recommended Plotly visuals or design custom bar, line, pie, scatter, histogram, heatmap, and box plots with export.")

    df: pd.DataFrame | None = st.session_state.get("df")
    if df is None:
        if render_empty_dataset_state("Load Dataset First"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        return

    types = get_column_types(df)
    all_cols = list(df.columns)
    tab_rec, tab_build = st.tabs(["Smart Recommended Charts", "Custom Chart Builder"])

    with tab_rec:
        recs = recommend_charts(df)
        if not recs:
            st.info("Could not auto-recommend charts for this schema.")
        else:
            for i in range(0, len(recs), 2):
                cols = st.columns(2)
                for j in range(2):
                    if i + j >= len(recs):
                        break
                    spec = recs[i + j]
                    with cols[j]:
                        st.markdown(f'<div class="dg-card" style="padding:0.75rem 1rem; margin-bottom:0.4rem;"><div class="dg-card-title">{spec.get("title", "Chart")}</div><div class="dg-card-sub" style="margin-bottom:0;">{spec.get("reason", "")}</div></div>', unsafe_allow_html=True)
                        fig = build_chart_from_spec(df, spec, height=340)
                        if fig:
                            st.plotly_chart(fig, width="stretch", key=f"rec_chart_{i}_{j}")
                            st.download_button("Export HTML", data=figure_to_html_bytes(fig), file_name=f"{spec.get('type', 'chart')}_{i+j}.html", mime="text/html", key=f"dl_rec_{i}_{j}")

    with tab_build:
        render_section_card("Custom Interactive Chart", "Configure axes, aggregation, grouping, and download as HTML or PNG.")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            chart_type = st.selectbox("Chart type", ["bar", "line", "pie", "scatter", "histogram", "box", "heatmap"])
        with c2:
            x_col = st.selectbox("X axis / Category", all_cols, disabled=(chart_type == "heatmap"))
        with c3:
            y_options = ["(None)"] + (types["numeric"] if types["numeric"] else all_cols)
            y_choice = st.selectbox("Y axis / Metric", y_options, index=1 if len(y_options) > 1 and chart_type != "histogram" else 0, disabled=(chart_type in ("heatmap", "histogram")))
        with c4:
            color_choice = st.selectbox("Color / Group (optional)", ["(None)"] + types["categorical"], disabled=(chart_type == "heatmap"))

        o1, o2, o3 = st.columns(3)
        with o1:
            agg = st.selectbox("Aggregation", ["sum", "mean", "count"], disabled=(chart_type not in ("bar", "line", "pie")))
        with o2:
            top_n = st.slider("Top N categories", 3, 30, 12, disabled=(chart_type not in ("bar", "pie")))
        with o3:
            custom_title = st.text_input("Chart title (optional)", value="")

        spec = {
            "type": chart_type,
            "x": x_col if chart_type != "heatmap" else None,
            "y": y_choice if y_choice != "(None)" and chart_type not in ("heatmap", "histogram") else None,
            "color": color_choice if color_choice != "(None)" and chart_type != "heatmap" else None,
            "agg": agg,
            "top_n": top_n,
            "title": custom_title or f"{chart_type.title()} Chart",
        }
        fig = build_chart_from_spec(df, spec, height=460)
        if fig:
            st.plotly_chart(fig, width="stretch", key="custom_builder_fig")
            dl1, dl2, _ = st.columns([1, 1, 2])
            with dl1:
                st.download_button("Download Interactive HTML", data=figure_to_html_bytes(fig), file_name=f"datagenius_{chart_type}.html", mime="text/html", width="stretch")
            with dl2:
                png_bytes = figure_to_png_bytes(fig)
                if png_bytes:
                    st.download_button("Download PNG", data=png_bytes, file_name=f"datagenius_{chart_type}.png", mime="image/png", width="stretch")
                else:
                    st.caption("PNG export requires `kaleido`. HTML export works natively.")
        else:
            st.warning("Unable to render this chart combination. Please pick compatible X and Y columns.")
