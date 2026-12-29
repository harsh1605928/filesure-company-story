"""Smart File Upload, validation, schema profiling, and data cleaning page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.data_loader import (
    DataValidationError,
    clean_dataset,
    get_dataset_profile,
    get_schema_table,
    list_excel_sheets,
    load_dataframe,
)
from core.database import DatabaseManager
from core.ui import render_hero, render_kpi_cards, render_section_card
from data.sample_loader import SAMPLE_DATASETS


def _activate_dataset(db: DatabaseManager, df: pd.DataFrame, name: str, source_label: str) -> None:
    st.session_state["df"] = df
    st.session_state["raw_df"] = df.copy()
    st.session_state["dataset_name"] = name
    st.session_state["cleaning_log"] = []
    st.session_state["ml_bundle"] = None
    st.session_state["kmeans_result"] = None
    st.session_state["anomaly_result"] = None
    st.session_state["latest_insights"] = None

    session_id = st.session_state.get("session_id")
    if session_id:
        db.update_session(session_id, dataset_name=name, row_count=int(df.shape[0]), col_count=int(df.shape[1]))
    db.log_activity("UPLOAD", f"Loaded '{name}' ({df.shape[0]:,} rows × {df.shape[1]} cols) via {source_label}", session_id=session_id, dataset_name=name)


def render_upload(db: DatabaseManager) -> None:
    render_hero("Smart Ingestion", "Upload & Clean Dataset", "Upload CSV or Excel files with automatic validation, schema inspection, missing-value imputation, and duplicate removal.")
    tab_upload, tab_demo = st.tabs(["Upload CSV / Excel", "Try Built-In Sample Datasets"])

    with tab_upload:
        uploaded = st.file_uploader("Drop your CSV, XLSX, or XLS file here (max 50 MB)", type=["csv", "xlsx", "xls"], help="Automatically detects encodings, validates structure, and parses date columns.")
        if uploaded is not None:
            file_bytes = uploaded.getvalue()
            sheets = list_excel_sheets(uploaded.name, file_bytes)
            sheet_name = st.selectbox("Select Excel sheet", sheets) if len(sheets) > 1 else (sheets[0] if sheets else None)
            if st.button("Validate & Load Dataset", type="primary"):
                with st.spinner("Validating file and profiling schema..."):
                    try:
                        df = load_dataframe(uploaded.name, file_bytes, sheet_name=sheet_name)
                        label = f"{uploaded.name}" + (f" [{sheet_name}]" if sheet_name else "")
                        _activate_dataset(db, df, label, "File Upload")
                        st.success(f"Loaded **{label}** successfully ({df.shape[0]:,} rows × {df.shape[1]} columns).")
                    except DataValidationError as exc:
                        st.error(f"Validation failed: {exc}")
                    except Exception as exc:
                        st.error(f"Unexpected error while loading file: {exc}")

    with tab_demo:
        st.caption("Explore DataGenius AI instantly with curated, realistic business datasets.")
        cols = st.columns(len(SAMPLE_DATASETS))
        for idx, (label, loader) in enumerate(SAMPLE_DATASETS.items()):
            with cols[idx]:
                desc_txt = "600+ orders with seasonal trends, missing values, duplicates & injected anomalies." if "Sales" in label else "500 SaaS accounts labeled for churn prediction & segmentation."
                st.markdown(f'<div class="dg-card"><div class="dg-card-title">{label}</div><div class="dg-card-sub">{desc_txt}</div></div>', unsafe_allow_html=True)
                if st.button(f"Load {label}", key=f"demo_{idx}", width="stretch", type="primary" if idx == 0 else "secondary"):
                    df = loader()
                    if "order_date" in df.columns:
                        df["order_date"] = pd.to_datetime(df["order_date"])
                    _activate_dataset(db, df, label, "Built-in Demo")
                    st.success(f"Loaded **{label}**!")
                    st.rerun()

    df: pd.DataFrame | None = st.session_state.get("df")
    if df is None:
        return

    st.markdown("---")
    profile = get_dataset_profile(df)
    dataset_name = st.session_state.get("dataset_name", "Dataset")
    render_kpi_cards(
        [
            {"label": "Dimensions", "value": f"{profile['rows']:,} × {profile['columns']}", "delta": f"{profile['memory_mb']:.2f} MB in RAM", "color": "#6366F1"},
            {"label": "Missing Cells", "value": f"{profile['missing_cells']:,}", "delta": f"{profile['missing_pct']:.2f}% missing", "color": "#F59E0B" if profile["missing_cells"] else "#10B981"},
            {"label": "Duplicate Rows", "value": f"{profile['duplicate_rows']:,}", "delta": "Exact row matches", "color": "#F43F5E" if profile["duplicate_rows"] else "#10B981"},
            {"label": "Date Columns", "value": str(profile["datetime_count"]), "delta": f"{profile['numeric_count']} numeric · {profile['categorical_count']} categorical", "color": "#22D3EE"},
        ]
    )

    tab_schema, tab_preview, tab_clean = st.tabs(["Schema & Types", "Data Preview", "Clean & Transform"])
    with tab_schema:
        render_section_card("Column Schema & Health", f"Detailed type and missingness profile for {dataset_name}")
        st.dataframe(get_schema_table(df), width="stretch", hide_index=True)

    with tab_preview:
        n_rows = st.slider("Rows to preview", min_value=5, max_value=min(200, len(df)), value=min(25, len(df)))
        st.dataframe(df.head(n_rows), width="stretch", height=400)

    with tab_clean:
        render_section_card("Interactive Data Cleaner", "Apply safe transformations and download the cleaned CSV anytime.")
        c1, c2 = st.columns(2)
        with c1:
            drop_dups = st.checkbox(f"Remove exact duplicate rows ({profile['duplicate_rows']} found)", value=profile["duplicate_rows"] > 0)
            strip_ws = st.checkbox("Trim leading/trailing whitespace in text columns", value=True)
            drop_missing_rows = st.checkbox("Drop any row containing missing values (instead of imputing)", value=False)
        with c2:
            num_strat = st.selectbox("Numeric missing-value strategy", ["median", "mean", "zero", "none"], index=0, disabled=drop_missing_rows)
            cat_strat = st.selectbox("Categorical missing-value strategy", ["mode", "unknown", "none"], index=0, disabled=drop_missing_rows)
            drop_cols = st.multiselect("Drop specific columns (optional)", options=list(df.columns))

        btn_apply, btn_reset, btn_dl = st.columns([1.2, 1, 1.2])
        with btn_apply:
            if st.button("Apply Cleaning Pipeline", type="primary", width="stretch"):
                cleaned, actions = clean_dataset(df, drop_duplicates=drop_dups, numeric_strategy=num_strat, categorical_strategy=cat_strat, drop_missing_rows=drop_missing_rows, selected_drop_cols=drop_cols, strip_text_whitespace=strip_ws)
                st.session_state["df"] = cleaned
                st.session_state["cleaning_log"].extend(actions)
                st.session_state["ml_bundle"] = None
                db.log_activity("CLEAN", f"Cleaned '{dataset_name}': {'; '.join(actions)}", session_id=st.session_state.get("session_id"), dataset_name=dataset_name)
                st.success("Cleaning applied successfully!")
                st.rerun()
        with btn_reset:
            if st.button("Reset to Original Upload", width="stretch"):
                raw = st.session_state.get("raw_df")
                if raw is not None:
                    st.session_state["df"] = raw.copy()
                    st.session_state["cleaning_log"] = ["Restored original uploaded dataset."]
                    st.rerun()
        with btn_dl:
            st.download_button("Download Cleaned CSV", data=df.to_csv(index=False).encode("utf-8"), file_name=f"cleaned_{dataset_name.replace(' ', '_').lower()}.csv", mime="text/csv", width="stretch")

        for step in st.session_state.get("cleaning_log", []):
            st.markdown(f"- {step}")
