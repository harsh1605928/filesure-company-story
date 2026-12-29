"""Conversational AI Data Analyst Chatbot with SQLite memory, live charts, and verified calculations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.ai_engine import ask_data_analyst
from core.config import DEFAULT_GEMINI_MODEL
from core.database import DatabaseManager
from core.ui import render_empty_dataset_state, render_hero
from core.visualizer import build_chart_from_spec, build_forecast_chart

SUGGESTED_PROMPTS = [
    "What is the total revenue?",
    "Which product has the highest sales?",
    "Show monthly sales trends",
    "Which region performs best?",
    "Find missing values and duplicate records",
    "Identify unusual transactions",
    "Predict future sales",
    "Generate a complete business analytics report",
]


def _ensure_session(db: DatabaseManager, dataset_name: str, df: pd.DataFrame) -> str:
    session_id = st.session_state.get("session_id")
    if not session_id or not db.get_session(session_id):
        session_id = db.create_session(title=f"Analysis: {dataset_name[:28]}", dataset_name=dataset_name, row_count=int(df.shape[0]), col_count=int(df.shape[1]))
        st.session_state["session_id"] = session_id
    return session_id


def render_chatbot(db: DatabaseManager) -> None:
    render_hero("Conversational AI", "AI Data Analyst Chatbot", "Ask natural-language questions backed by live Python execution, interactive Plotly charts, and full calculation transparency.")

    df: pd.DataFrame | None = st.session_state.get("df")
    if df is None:
        if render_empty_dataset_state("Load Dataset First"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        return

    dataset_name = st.session_state.get("dataset_name", "Dataset")
    session_id = _ensure_session(db, dataset_name, df)
    api_key = st.session_state.get("gemini_api_key", "")
    model = st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL)

    bar_l, bar_r = st.columns([2.2, 1])
    with bar_l:
        badge_cls = "dg-pill-green" if api_key else "dg-pill-indigo"
        badge_txt = f"Gemini Active ({model})" if api_key else "Verified Local Python Engine (Add Gemini key in sidebar)"
        st.markdown(f'<span class="dg-pill {badge_cls}">✦ {badge_txt}</span> <span class="dg-pill dg-pill-cyan">Session: {session_id}</span>', unsafe_allow_html=True)
    with bar_r:
        b1, b2 = st.columns(2)
        with b1:
            if st.button("New Chat", width="stretch"):
                st.session_state["session_id"] = db.create_session(title=f"Analysis: {dataset_name[:28]}", dataset_name=dataset_name, row_count=int(df.shape[0]), col_count=int(df.shape[1]))
                st.session_state["chat_runtime_cache"] = {}
                st.rerun()
        with b2:
            if st.button("Clear Chat", width="stretch"):
                db.clear_messages(session_id)
                st.session_state["chat_runtime_cache"] = {}
                st.rerun()

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    clicked_prompt: str | None = None
    with st.expander("Suggested Questions (click to ask)", expanded=len(db.get_messages(session_id)) == 0):
        qcols = st.columns(4)
        for idx, p in enumerate(SUGGESTED_PROMPTS):
            with qcols[idx % 4]:
                if st.button(p, key=f"qp_{idx}", width="stretch"):
                    clicked_prompt = p

    messages = db.get_messages(session_id)
    runtime_cache: dict[int, dict] = st.session_state.setdefault("chat_runtime_cache", {})

    for msg in messages:
        role = msg["role"]
        with st.chat_message("user" if role == "user" else "assistant"):
            st.markdown(msg["content"])
            if role == "assistant":
                cached = runtime_cache.get(msg["id"], {})
                fc_info = cached.get("forecast_bundle")
                if fc_info:
                    st.plotly_chart(build_forecast_chart(fc_info["bundle"]["history_df"], fc_info["date_col"], fc_info["target_col"], fc_info["bundle"]["forecast_df"], title=f"6-Month Forecast: {fc_info['target_col']}"), width="stretch", key=f"fc_msg_{msg['id']}")
                elif msg.get("chart_spec"):
                    fig = build_chart_from_spec(df, msg["chart_spec"], height=350)
                    if fig:
                        st.plotly_chart(fig, width="stretch", key=f"chart_msg_{msg['id']}")
                tbl = cached.get("table")
                if isinstance(tbl, pd.DataFrame) and not tbl.empty:
                    st.dataframe(tbl, width="stretch", hide_index=True)
                if msg.get("explanation") or msg.get("code_used"):
                    with st.expander("Calculation Explanation & Python Code", expanded=False):
                        if msg.get("explanation"):
                            st.caption(msg["explanation"])
                        if msg.get("code_used"):
                            st.code(msg["code_used"], language="python")
                        st.caption(f"Engine: `{msg.get('mode', 'local')}`")

    question = clicked_prompt or st.chat_input("Ask anything about your data (e.g., 'Which region has the highest profit?')...")
    if question:
        if not messages:
            db.update_session(session_id, title=question[:44])
        db.add_message(session_id, "user", question)
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing actual dataset and computing verified metrics..."):
                result = ask_data_analyst(df, question, history=db.get_messages(session_id)[:-1], api_key=api_key, model=model)
            st.markdown(result["answer"])
            if result.get("forecast_bundle"):
                fc_info = result["forecast_bundle"]
                st.plotly_chart(build_forecast_chart(fc_info["bundle"]["history_df"], fc_info["date_col"], fc_info["target_col"], fc_info["bundle"]["forecast_df"], title=f"6-Month Forecast: {fc_info['target_col']}"), width="stretch")
            elif result.get("chart_spec"):
                fig = build_chart_from_spec(df, result["chart_spec"], height=350)
                if fig:
                    st.plotly_chart(fig, width="stretch")
            if isinstance(result.get("table"), pd.DataFrame) and not result["table"].empty:
                st.dataframe(result["table"], width="stretch", hide_index=True)
            with st.expander("Calculation Explanation & Python Code", expanded=False):
                st.caption(result.get("explanation", ""))
                if result.get("code"):
                    st.code(result["code"], language="python")
                st.caption(f"Engine: `{result.get('mode', 'local')}`")

        msg_id = db.add_message(session_id, "assistant", result["answer"], explanation=result.get("explanation"), code_used=result.get("code"), chart_spec=result.get("chart_spec"), mode=result.get("mode", "local"))
        runtime_cache[msg_id] = {"table": result.get("table"), "forecast_bundle": result.get("forecast_bundle")}
        db.log_activity("CHAT", f"Answered: '{question[:60]}' ({result.get('mode', 'local')})", session_id=session_id, dataset_name=dataset_name)
