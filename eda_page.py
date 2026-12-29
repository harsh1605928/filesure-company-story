"""Automated Exploratory Data Analysis (EDA) suite page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.data_loader import get_column_types
from core.database import DatabaseManager
from core.eda import (
    compute_categorical_summary,
    compute_correlation_matrix,
    compute_descriptive_stats,
    compute_missing_analysis,
    detect_outliers_iqr,
    generate_factual_highlights,
)
from core.ui import render_empty_dataset_state, render_hero, render_insight_box, render_section_card
from core.visualizer import build_chart_from_spec, build_missing_values_chart


def render_eda(db: DatabaseManager) -> None:
    render_hero("Automated EDA", "Exploratory Data Analysis", "Descriptive statistics, missingness audits, correlation matrices, distributions, IQR outliers, and categorical breakdowns.")

    df: pd.DataFrame | None = st.session_state.get("df")
    if df is None:
        if render_empty_dataset_state("Load Dataset First"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        return

    types = get_column_types(df)
    dataset_name = st.session_state.get("dataset_name", "Dataset")
    tabs = st.tabs(["Key Insights", "Descriptive Stats", "Missing Values", "Correlations", "Distributions", "Outliers (IQR)", "Categorical"])

    with tabs[0]:
        render_section_card("Verified Statistical Highlights", f"Auto-computed facts for {dataset_name}")
        for h in generate_factual_highlights(df):
            render_insight_box(h, variant="fact")

    with tabs[1]:
        stats_df = compute_descriptive_stats(df)
        if stats_df.empty:
            st.info("No numeric columns found for descriptive statistics.")
        else:
            render_section_card("Numeric Summary Statistics", "Includes mean, median, std, quartiles, IQR, and skewness")
            st.dataframe(stats_df, width="stretch")

    with tabs[2]:
        miss_df = compute_missing_analysis(df)
        fig = build_missing_values_chart(miss_df)
        if fig:
            st.plotly_chart(fig, width="stretch")
        else:
            st.success("Zero missing values detected across all columns!")
        st.dataframe(miss_df, width="stretch", hide_index=True)

    with tabs[3]:
        if len(types["numeric"]) < 2:
            st.info("Need at least 2 numeric columns to compute a correlation matrix.")
        else:
            method = st.radio("Correlation method", ["pearson", "spearman", "kendall"], horizontal=True)
            corr = compute_correlation_matrix(df, method=method)
            fig = build_chart_from_spec(df, {"type": "heatmap", "title": f"{method.title()} Correlation Heatmap"}, height=460)
            if method != "pearson" and fig is not None:
                fig.data[0].z = corr.values
                fig.data[0].text = corr.values
            if fig:
                st.plotly_chart(fig, width="stretch")
            st.dataframe(corr, width="stretch")

    with tabs[4]:
        if not types["numeric"]:
            st.info("No numeric columns available for distribution charts.")
        else:
            selected = st.selectbox("Select numeric column", types["numeric"])
            c1, c2 = st.columns(2)
            with c1:
                fig_h = build_chart_from_spec(df, {"type": "histogram", "x": selected, "nbins": 30, "title": f"Histogram: {selected}"}, height=360)
                if fig_h:
                    st.plotly_chart(fig_h, width="stretch")
            with c2:
                fig_b = build_chart_from_spec(df, {"type": "box", "x": types["categorical"][0] if types["categorical"] else None, "y": selected, "title": f"Box Plot: {selected}"}, height=360)
                if fig_b:
                    st.plotly_chart(fig_b, width="stretch")

    with tabs[5]:
        mult = st.slider("IQR multiplier (standard = 1.5)", 1.0, 3.0, 1.5, 0.1)
        out_df, details = detect_outliers_iqr(df, multiplier=mult)
        if out_df.empty:
            st.info("No numeric columns available for outlier detection.")
        else:
            st.dataframe(out_df, width="stretch", hide_index=True)
            cols_with_outliers = out_df[out_df["Outlier Count"] > 0]["Column"].tolist()
            if cols_with_outliers:
                inspect_col = st.selectbox("Inspect outlier rows for column", cols_with_outliers)
                idxs = details[inspect_col]["indices"]
                st.caption(f"Showing {len(idxs)} outlier rows for `{inspect_col}`")
                st.dataframe(df.loc[idxs].head(50), width="stretch")
            else:
                st.success("No univariate IQR outliers found at this threshold.")

    with tabs[6]:
        cat_summaries = compute_categorical_summary(df)
        if not cat_summaries:
            st.info("No categorical columns found.")
        else:
            chosen = st.selectbox("Select categorical column", list(cat_summaries.keys()))
            c1, c2 = st.columns([1.2, 1])
            with c1:
                fig_c = build_chart_from_spec(df, {"type": "bar", "x": chosen, "title": f"Top Values in {chosen}", "top_n": 12}, height=360)
                if fig_c:
                    st.plotly_chart(fig_c, width="stretch")
            with c2:
                st.dataframe(cat_summaries[chosen], width="stretch", hide_index=True)

    db_key = f"eda_logged_{dataset_name}"
    if not st.session_state.get(db_key):
        db.log_activity("EDA", f"Opened automated EDA for '{dataset_name}'", session_id=st.session_state.get("session_id"), dataset_name=dataset_name)
        st.session_state[db_key] = True
