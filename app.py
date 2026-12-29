"""DataGenius AI — Main Streamlit entry point and SaaS navigation shell."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from core.ai_engine import test_gemini_connection
from core.config import APP_NAME, APP_TAGLINE, DEFAULT_GEMINI_MODEL, NAV_PAGES
from core.database import DatabaseManager
from core.ui import inject_css
from data.sample_loader import load_sample_sales_data
from pages_ui.chatbot import render_chatbot
from pages_ui.dashboard import render_dashboard
from pages_ui.eda_page import render_eda
from pages_ui.history_page import render_history
from pages_ui.insights_page import render_insights
from pages_ui.ml_page import render_ml_lab
from pages_ui.upload import render_upload
from pages_ui.visualizations import render_visualizations

load_dotenv()

st.set_page_config(page_title=f"{APP_NAME} — {APP_TAGLINE}", page_icon="✦", layout="wide", initial_sidebar_state="expanded")
inject_css()


@st.cache_resource
def get_db() -> DatabaseManager:
    return DatabaseManager()


def _init_state(db: DatabaseManager) -> None:
    st.session_state.setdefault("current_page", "dashboard")
    st.session_state.setdefault("df", None)
    st.session_state.setdefault("raw_df", None)
    st.session_state.setdefault("dataset_name", None)
    st.session_state.setdefault("cleaning_log", [])
    st.session_state.setdefault("ml_bundle", None)
    st.session_state.setdefault("kmeans_result", None)
    st.session_state.setdefault("anomaly_result", None)
    st.session_state.setdefault("latest_insights", None)
    st.session_state.setdefault("gemini_model", os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
    env_key = os.getenv("GEMINI_API_KEY", "")
    st.session_state.setdefault("gemini_api_key", "" if env_key == "your_gemini_api_key_here" else env_key)
    if not st.session_state.get("session_id"):
        st.session_state["session_id"] = db.create_session(title="DataGenius Session")


def _render_sidebar(db: DatabaseManager) -> None:
    with st.sidebar:
        st.markdown(f'<div class="dg-brand"><div class="dg-logo">✦</div><div><div class="dg-brand-name">{APP_NAME}</div><div class="dg-brand-sub">{APP_TAGLINE}</div></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="dg-side-label" style="margin:6px 0 4px 6px;">Navigation</div>', unsafe_allow_html=True)
        current = st.session_state["current_page"]
        for page in NAV_PAGES:
            is_active = current == page["id"]
            if st.button(f"{page['icon']}  {page['label']}", key=f"nav_{page['id']}", type="primary" if is_active else "secondary", width="stretch"):
                st.session_state["current_page"] = page["id"]
                st.rerun()

        df: pd.DataFrame | None = st.session_state.get("df")
        if df is not None:
            st.markdown(f'<div class="dg-side-box"><div class="dg-side-label">Active Dataset</div><div class="dg-side-value">{st.session_state.get("dataset_name", "Dataset")}</div><div class="dg-side-meta">{df.shape[0]:,} rows × {df.shape[1]} columns</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="dg-side-box"><div class="dg-side-label">Active Dataset</div><div class="dg-side-value" style="color:#94A3B8;">None loaded</div><div class="dg-side-meta">Upload CSV/Excel or load demo</div></div>', unsafe_allow_html=True)
            if st.button("⚡ Load Demo Sales Data", width="stretch"):
                demo_df = load_sample_sales_data()
                demo_df["order_date"] = pd.to_datetime(demo_df["order_date"])
                st.session_state["df"] = demo_df
                st.session_state["raw_df"] = demo_df.copy()
                st.session_state["dataset_name"] = "E-Commerce Sales (Demo)"
                db.update_session(st.session_state["session_id"], dataset_name="E-Commerce Sales (Demo)", row_count=int(demo_df.shape[0]), col_count=int(demo_df.shape[1]))
                db.log_activity("UPLOAD", f"Loaded demo dataset ({demo_df.shape[0]:,} rows × {demo_df.shape[1]} cols)", session_id=st.session_state["session_id"], dataset_name="E-Commerce Sales (Demo)")
                st.rerun()

        with st.expander("✦ Gemini AI Settings", expanded=False):
            key_val = st.text_input("Gemini API Key", value=st.session_state.get("gemini_api_key", ""), type="password", placeholder="AIza...", help="Stored only in session memory. Works locally even without a key.")
            st.session_state["gemini_api_key"] = key_val.strip()
            model_opts = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]
            curr_model = st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL)
            if curr_model not in model_opts:
                model_opts.insert(0, curr_model)
            st.session_state["gemini_model"] = st.selectbox("Model", model_opts, index=model_opts.index(curr_model))
            if st.button("Test Connection", width="stretch"):
                ok, msg = test_gemini_connection(st.session_state["gemini_api_key"], st.session_state["gemini_model"])
                (st.success if ok else st.error)(msg)

        status_color = "#10B981" if st.session_state.get("gemini_api_key") else "#6366F1"
        status_label = "Gemini Connected" if st.session_state.get("gemini_api_key") else "Local Python Engine"
        st.markdown(f'<div style="display:flex; align-items:center; gap:8px; padding:8px 6px; font-size:0.76rem; color:#94A3B8;"><span style="width:7px; height:7px; border-radius:50%; background:{status_color}; box-shadow:0 0 8px {status_color};"></span><span>{status_label}</span></div>', unsafe_allow_html=True)


def main() -> None:
    db = get_db()
    _init_state(db)
    _render_sidebar(db)
    routes = {
        "dashboard": render_dashboard,
        "upload": render_upload,
        "chatbot": render_chatbot,
        "eda": render_eda,
        "visualizations": render_visualizations,
        "ml_lab": render_ml_lab,
        "insights": render_insights,
        "history": render_history,
    }
    routes.get(st.session_state["current_page"], render_dashboard)(db)


if __name__ == "__main__":
    main()
