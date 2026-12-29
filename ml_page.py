"""Machine Learning Lab: Supervised Prediction, Forecasting, K-Means Segmentation, and Isolation Forest."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.config import CHART_COLORS
from core.data_loader import get_column_types
from core.database import DatabaseManager
from core.eda import find_key_columns
from core.ml_lab import (
    detect_task_type,
    forecast_time_series,
    predict_single_row,
    run_isolation_forest,
    run_kmeans_segmentation,
    train_supervised_models,
)
from core.ui import render_empty_dataset_state, render_hero, render_kpi_cards, render_section_card
from core.visualizer import apply_dark_theme, build_forecast_chart


def render_ml_lab(db: DatabaseManager) -> None:
    render_hero("Machine Learning Lab", "Predictive Modeling & Discovery", "Leakage-free pipelines comparing Linear/Logistic Regression & Random Forest, plus K-Means clustering, Isolation Forest anomalies, and sales forecasting.")

    df: pd.DataFrame | None = st.session_state.get("df")
    if df is None:
        if render_empty_dataset_state("Load Dataset First"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        return

    types = get_column_types(df)
    keys = find_key_columns(df)
    dataset_name = st.session_state.get("dataset_name", "Dataset")
    session_id = st.session_state.get("session_id")
    tab_sup, tab_fc, tab_km, tab_iso = st.tabs(["Supervised Prediction", "Sales Forecasting", "K-Means Segmentation", "Anomaly Detection"])

    with tab_sup:
        render_section_card("Train & Compare Models (Leakage-Free Pipeline)", "Imputation, scaling, and encoding are fit exclusively inside the training fold using scikit-learn Pipelines.")
        all_cols = list(df.columns)
        default_target = "churned" if "churned" in all_cols else (keys["revenue"] if keys["revenue"] in all_cols else all_cols[-1])

        c1, c2, c3 = st.columns([1.1, 1.8, 0.8])
        with c1:
            target_col = st.selectbox("Target variable", all_cols, index=all_cols.index(default_target))
            auto_task = detect_task_type(df[target_col])
            task_override = st.selectbox("Task type", ["auto", "regression", "classification"], index=0)
            chosen_task = auto_task if task_override == "auto" else task_override
            st.caption(f"Detected task: **{chosen_task.upper()}**")
        with c2:
            candidate_feats = [c for c in all_cols if c != target_col and not c.lower().endswith("_id") and c.lower() != "id"]
            default_feats = [c for c in candidate_feats if c in types["numeric"] or (c in types["categorical"] and df[c].nunique(dropna=True) <= 25)]
            feature_cols = st.multiselect("Feature columns", candidate_feats, default=default_feats[:8])
        with c3:
            test_size = st.slider("Test split %", 10, 40, 20, 5) / 100.0
            n_est = st.slider("RF trees", 50, 300, 150, 50)

        if st.button("Train & Compare Models", type="primary"):
            if not feature_cols:
                st.warning("Please select at least one feature column.")
            else:
                with st.spinner("Training models with strict train/test isolation & cross-validation..."):
                    try:
                        bundle = train_supervised_models(df, target_col, feature_cols, task_type=chosen_task, test_size=test_size, n_estimators=n_est)
                        st.session_state["ml_bundle"] = bundle
                        db.log_activity("ML", f"Trained {chosen_task} models for '{target_col}' (best: {bundle['best_model_name']})", session_id=session_id, dataset_name=dataset_name)
                        st.success(f"Training complete! Best model: **{bundle['best_model_name']}**")
                    except Exception as exc:
                        st.error(f"Training error: {exc}")

        bundle = st.session_state.get("ml_bundle")
        if bundle:
            st.markdown("#### Model Performance Comparison")
            render_kpi_cards(
                [
                    {"label": "Best Model", "value": bundle["best_model_name"].replace(" Regressor", "").replace(" Classifier", ""), "delta": bundle["task_type"].title(), "color": "#10B981"},
                    {"label": "Train Rows", "value": f"{bundle['train_rows']:,}", "delta": "Cross-validated", "color": "#6366F1"},
                    {"label": "Holdout Test Rows", "value": f"{bundle['test_rows']:,}", "delta": "Unseen evaluation set", "color": "#22D3EE"},
                ]
            )
            st.dataframe(bundle["metrics_df"], width="stretch", hide_index=True)

            model_names = list(bundle["models"].keys())
            selected_model = st.selectbox("Inspect model details", model_names, index=model_names.index(bundle["best_model_name"]))
            m_info = bundle["models"][selected_model]

            vc1, vc2 = st.columns(2)
            with vc1:
                fi = m_info["feature_importance"]
                if not fi.empty:
                    fig_fi = px.bar(fi.iloc[::-1], x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#6366F1"])
                    st.plotly_chart(apply_dark_theme(fig_fi, title=f"Top Feature Importance ({selected_model})", height=360), width="stretch")
            with vc2:
                if bundle["task_type"] == "classification":
                    cm = m_info["confusion_matrix"]
                    labels = m_info["class_names"]
                    fig_cm = go.Figure(data=go.Heatmap(z=cm, x=[f"Pred {l}" for l in labels], y=[f"True {l}" for l in labels], colorscale=[[0, "#0F172A"], [1, "#6366F1"]], text=cm, texttemplate="%{text}"))
                    st.plotly_chart(apply_dark_theme(fig_cm, title="Confusion Matrix", height=360), width="stretch")
                else:
                    pdf = m_info["predictions_df"]
                    fig_sc = px.scatter(pdf, x="Actual", y="Predicted", opacity=0.78, color_discrete_sequence=["#22D3EE"])
                    min_v, max_v = float(min(pdf["Actual"].min(), pdf["Predicted"].min())), float(max(pdf["Actual"].max(), pdf["Predicted"].max()))
                    fig_sc.add_shape(type="line", x0=min_v, y0=min_v, x1=max_v, y1=max_v, line=dict(color="#F43F5E", dash="dash"))
                    st.plotly_chart(apply_dark_theme(fig_sc, title="Actual vs Predicted", height=360), width="stretch")

            with st.expander("Download Holdout Test Predictions", expanded=False):
                preds_df = m_info["predictions_df"]
                st.dataframe(preds_df.head(50), width="stretch", hide_index=True)
                st.download_button("Download Predictions CSV", data=preds_df.to_csv(index=False).encode("utf-8"), file_name=f"predictions_{bundle['target_col']}.csv", mime="text/csv")

            with st.expander("Predict on New Data (Interactive Simulator)", expanded=False):
                input_vals: dict = {}
                pcols = st.columns(3)
                for idx, feat in enumerate(bundle["raw_model_features"]):
                    with pcols[idx % 3]:
                        if feat in df.columns and pd.api.types.is_numeric_dtype(df[feat]):
                            med = float(df[feat].median(skipna=True)) if df[feat].notna().any() else 0.0
                            input_vals[feat] = st.number_input(feat, value=round(med, 2), key=f"pred_{feat}")
                        elif feat in df.columns:
                            opts = sorted(df[feat].dropna().astype(str).unique().tolist())[:50] or ["Unknown"]
                            input_vals[feat] = st.selectbox(feat, opts, key=f"pred_{feat}")
                        else:
                            input_vals[feat] = st.number_input(feat, value=1.0, key=f"pred_{feat}")
                if st.button("Run Live Prediction", type="primary"):
                    pred_val = predict_single_row(bundle, selected_model, input_vals)
                    st.success(f"Predicted **{bundle['target_col']}** ({selected_model}): **{f'{pred_val:,.2f}' if isinstance(pred_val, float) else pred_val}**")

    with tab_fc:
        if not types["datetime"] or not types["numeric"]:
            st.info("Upload a dataset containing at least one date column and one numeric column to forecast future values.")
        else:
            f1, f2, f3, f4 = st.columns(4)
            with f1:
                fc_date = st.selectbox("Date column", types["datetime"])
            with f2:
                default_num_idx = types["numeric"].index(keys["revenue"]) if keys["revenue"] in types["numeric"] else 0
                fc_target = st.selectbox("Target metric", types["numeric"], index=default_num_idx)
            with f3:
                fc_freq = st.selectbox("Frequency", ["ME", "W", "QE"], format_func=lambda x: {"ME": "Monthly", "W": "Weekly", "QE": "Quarterly"}[x])
            with f4:
                fc_periods = st.slider("Periods ahead", 2, 18, 6)

            if st.button("Generate Forecast", type="primary"):
                try:
                    fc = forecast_time_series(df, fc_date, fc_target, periods=fc_periods, freq=fc_freq)
                    st.session_state["fc_result"] = (fc, fc_date, fc_target)
                    db.log_activity("ML", f"Generated {fc_periods}-period forecast for '{fc_target}'", session_id=session_id, dataset_name=dataset_name)
                except Exception as exc:
                    st.error(f"Forecast error: {exc}")

            if st.session_state.get("fc_result"):
                fc, fc_d, fc_t = st.session_state["fc_result"]
                render_kpi_cards(
                    [
                        {"label": "Forecast Total", "value": f"{fc['total_forecast']:,.2f}", "delta": f"Next {len(fc['forecast_df'])} periods", "color": "#22D3EE"},
                        {"label": "Trend Slope", "value": f"{fc['slope_per_period']:+,.2f}", "delta": "Per period change", "color": "#10B981" if fc["slope_per_period"] >= 0 else "#F43F5E"},
                        {"label": "Historical Fit (R²)", "value": f"{fc['r2_fit']:.3f}", "delta": "Linear + seasonal trend", "color": "#6366F1"},
                    ]
                )
                st.plotly_chart(build_forecast_chart(fc["history_df"], fc_d, fc_t, fc["forecast_df"], title=f"Forecast: {fc_t}"), width="stretch")
                fc_disp = fc["forecast_df"].copy()
                fc_disp[fc_d] = pd.to_datetime(fc_disp[fc_d]).dt.strftime("%Y-%m-%d")
                st.dataframe(fc_disp, width="stretch", hide_index=True)
                st.download_button("Download Forecast CSV", data=fc_disp.to_csv(index=False).encode("utf-8"), file_name=f"forecast_{fc_t}.csv", mime="text/csv")

    with tab_km:
        if len(types["numeric"]) < 2:
            st.info("Need at least 2 numeric columns for K-Means segmentation.")
        else:
            k1, k2 = st.columns([2, 1])
            with k1:
                km_feats = st.multiselect("Numeric features for segmentation", types["numeric"], default=types["numeric"][: min(5, len(types["numeric"]))], key="km_feats")
            with k2:
                n_clusters = st.slider("Number of clusters (K)", 2, 8, 4)

            if st.button("Run K-Means Clustering", type="primary"):
                try:
                    km_res = run_kmeans_segmentation(df, km_feats, n_clusters=n_clusters)
                    st.session_state["kmeans_result"] = km_res
                    db.log_activity("ML", f"Ran K-Means clustering (K={n_clusters}, silhouette={km_res['silhouette']})", session_id=session_id, dataset_name=dataset_name)
                except Exception as exc:
                    st.error(f"Clustering failed: {exc}")

            km_res = st.session_state.get("kmeans_result")
            if km_res:
                render_kpi_cards(
                    [
                        {"label": "Silhouette Score", "value": f"{km_res['silhouette']:.3f}", "delta": "Closer to 1 = sharper clusters", "color": "#10B981"},
                        {"label": "Inertia (SSE)", "value": f"{km_res['inertia']:,.1f}", "delta": "Within-cluster variance", "color": "#6366F1"},
                        {"label": "PCA Variance Explained", "value": f"{sum(km_res['pca_variance']):.1f}%", "delta": f"PC1 {km_res['pca_variance'][0]}% · PC2 {km_res['pca_variance'][1]}%", "color": "#22D3EE"},
                    ]
                )
                c_p, c_e = st.columns([1.3, 1])
                with c_p:
                    fig_pca = px.scatter(km_res["clustered_df"], x="pca_1", y="pca_2", color="cluster", color_discrete_sequence=CHART_COLORS, opacity=0.82)
                    st.plotly_chart(apply_dark_theme(fig_pca, title="Cluster Map (2D PCA Projection)", height=360), width="stretch")
                with c_e:
                    fig_el = go.Figure(go.Scatter(x=km_res["k_range"], y=km_res["inertias"], mode="lines+markers", name="Inertia", line=dict(color="#6366F1", width=3)))
                    st.plotly_chart(apply_dark_theme(fig_el, title="Elbow Method Curve", height=360), width="stretch")
                st.markdown("#### Cluster Profiles (Mean Feature Values)")
                st.dataframe(km_res["profile_df"], width="stretch", hide_index=True)
                st.download_button("Download Segmented Dataset CSV", data=km_res["clustered_df"].to_csv(index=False).encode("utf-8"), file_name=f"kmeans_segments_{n_clusters}.csv", mime="text/csv")

    with tab_iso:
        if not types["numeric"]:
            st.info("Need at least 1 numeric column for Isolation Forest anomaly detection.")
        else:
            i1, i2 = st.columns([2, 1])
            with i1:
                iso_feats = st.multiselect("Features to inspect", types["numeric"], default=types["numeric"][: min(6, len(types["numeric"]))], key="iso_feats")
            with i2:
                contam = st.slider("Expected anomaly rate %", 1, 20, 5) / 100.0

            if st.button("Detect Anomalies (Isolation Forest)", type="primary"):
                try:
                    iso_res = run_isolation_forest(df, iso_feats, contamination=contam)
                    st.session_state["anomaly_result"] = iso_res
                    db.log_activity("ML", f"Isolation Forest flagged {iso_res['anomaly_count']} anomalies", session_id=session_id, dataset_name=dataset_name)
                except Exception as exc:
                    st.error(f"Anomaly detection failed: {exc}")

            iso_res = st.session_state.get("anomaly_result")
            if iso_res:
                render_kpi_cards(
                    [
                        {"label": "Flagged Anomalies", "value": f"{iso_res['anomaly_count']:,}", "delta": f"{iso_res['anomaly_pct']:.2f}% of dataset", "color": "#F43F5E"},
                        {"label": "Normal Records", "value": f"{len(iso_res['result_df']) - iso_res['anomaly_count']:,}", "delta": "Within expected manifold", "color": "#10B981"},
                    ]
                )
                res_df = iso_res["result_df"]
                if "pca_1" in res_df.columns:
                    fig_iso = px.scatter(res_df, x="pca_1", y="pca_2", color="anomaly_flag", color_discrete_map={"Normal": "#6366F1", "Anomaly": "#F43F5E"}, opacity=0.82)
                    st.plotly_chart(apply_dark_theme(fig_iso, title="Isolation Forest Anomaly Map (PCA)", height=360), width="stretch")
                st.markdown("#### Most Unusual Records (Lowest Anomaly Score First)")
                st.dataframe(iso_res["anomalies_df"].head(40), width="stretch", hide_index=True)
                st.download_button("Download Flagged Anomalies CSV", data=iso_res["anomalies_df"].to_csv(index=False).encode("utf-8"), file_name="detected_anomalies.csv", mime="text/csv")
