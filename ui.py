"""Premium dark SaaS UI system (Linear / Vercel / OpenAI inspired) for Streamlit."""

from __future__ import annotations

import html
import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-primary: #06080F;
    --bg-secondary: #0A0E19;
    --bg-card: rgba(15, 22, 38, 0.78);
    --bg-card-hover: rgba(20, 29, 49, 0.92);
    --border-subtle: rgba(148, 163, 184, 0.12);
    --border-accent: rgba(99, 102, 241, 0.45);
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
    --indigo: #6366F1;
    --violet: #8B5CF6;
    --cyan: #22D3EE;
    --emerald: #10B981;
    --amber: #F59E0B;
    --rose: #F43F5E;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse 80% 50% at 20% -10%, rgba(99, 102, 241, 0.16), transparent 60%),
        radial-gradient(ellipse 60% 45% at 85% 0%, rgba(34, 211, 238, 0.10), transparent 55%),
        radial-gradient(ellipse 70% 50% at 50% 100%, rgba(139, 92, 246, 0.08), transparent 60%),
        #06080F !important;
    color: var(--text-primary);
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: none !important;
}

.block-container {
    padding-top: 1.6rem !important;
    padding-bottom: 3rem !important;
    max-width: 1420px !important;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #070B14 0%, #090D18 100%) !important;
    border-right: 1px solid var(--border-subtle) !important;
}

section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.2rem;
}

.dg-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 6px 16px 6px;
    margin-bottom: 8px;
    border-bottom: 1px solid var(--border-subtle);
}

.dg-logo {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 55%, #22D3EE 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #fff;
    font-weight: 800;
    font-size: 18px;
    box-shadow: 0 0 24px rgba(99, 102, 241, 0.40);
    flex-shrink: 0;
}

.dg-brand-name {
    font-size: 1.08rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    line-height: 1.15;
}

.dg-brand-sub {
    font-size: 0.72rem;
    color: #64748B;
    font-weight: 500;
}

section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    text-align: left !important;
    justify-content: flex-start !important;
    background: transparent !important;
    color: #94A3B8 !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    padding: 0.56rem 0.85rem !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    transition: all 0.18s ease !important;
    box-shadow: none !important;
    margin-bottom: 2px !important;
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(148, 163, 184, 0.08) !important;
    color: #F8FAFC !important;
    border-color: rgba(148, 163, 184, 0.14) !important;
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, rgba(99, 102, 241, 0.22), rgba(139, 92, 246, 0.12)) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(99, 102, 241, 0.45) !important;
    box-shadow: 0 0 18px rgba(99, 102, 241, 0.16) !important;
}

.dg-hero {
    position: relative;
    padding: 1.35rem 1.6rem;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(15, 22, 38, 0.88) 0%, rgba(12, 18, 32, 0.72) 100%);
    border: 1px solid var(--border-subtle);
    backdrop-filter: blur(12px);
    margin-bottom: 1.25rem;
    overflow: hidden;
    animation: fadeUp 0.35s ease;
}

.dg-hero::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(99, 102, 241, 0.7), rgba(34, 211, 238, 0.55), transparent);
}

.dg-hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #A5B4FC;
    background: rgba(99, 102, 241, 0.14);
    border: 1px solid rgba(99, 102, 241, 0.32);
    margin-bottom: 0.55rem;
}

.dg-hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #F8FAFC;
    margin: 0;
    line-height: 1.2;
}

.dg-hero-sub {
    color: #94A3B8;
    font-size: 0.94rem;
    margin: 0.35rem 0 0 0;
}

.dg-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 14px;
    margin-bottom: 1.25rem;
}

.dg-kpi {
    position: relative;
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease, border-color 0.2s ease, background 0.2s ease;
    animation: fadeUp 0.4s ease;
}

.dg-kpi:hover {
    transform: translateY(-2px);
    border-color: var(--border-accent);
    background: var(--bg-card-hover);
}

.dg-kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.5rem;
}

.dg-kpi-label {
    font-size: 0.78rem;
    font-weight: 500;
    color: #94A3B8;
    letter-spacing: 0.02em;
    text-transform: uppercase;
}

.dg-kpi-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
}

.dg-kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #F8FAFC;
    line-height: 1.15;
}

.dg-kpi-delta {
    margin-top: 0.35rem;
    font-size: 0.78rem;
    color: #64748B;
}

.dg-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(10px);
}

.dg-card-title {
    font-size: 0.96rem;
    font-weight: 600;
    color: #F1F5F9;
    margin-bottom: 0.25rem;
    letter-spacing: -0.01em;
}

.dg-card-sub {
    font-size: 0.82rem;
    color: #64748B;
    margin-bottom: 0.65rem;
}

.dg-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    border: 1px solid;
}

.dg-pill-green { color: #6EE7B7; background: rgba(16, 185, 129, 0.12); border-color: rgba(16, 185, 129, 0.35); }
.dg-pill-indigo { color: #A5B4FC; background: rgba(99, 102, 241, 0.12); border-color: rgba(99, 102, 241, 0.35); }
.dg-pill-amber { color: #FCD34D; background: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.35); }
.dg-pill-rose { color: #FDA4AF; background: rgba(244, 63, 94, 0.12); border-color: rgba(244, 63, 94, 0.35); }
.dg-pill-cyan { color: #67E8F9; background: rgba(34, 211, 238, 0.12); border-color: rgba(34, 211, 238, 0.35); }

.dg-side-box {
    background: rgba(15, 22, 38, 0.72);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.75rem 0.9rem;
    margin: 0.6rem 0;
}

.dg-side-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #64748B;
    margin-bottom: 4px;
}

.dg-side-value { font-size: 0.84rem; font-weight: 600; color: #E2E8F0; word-break: break-word; }
.dg-side-meta { font-size: 0.74rem; color: #94A3B8; margin-top: 2px; }

[data-testid="stChatMessage"] {
    background: rgba(15, 22, 38, 0.68) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    padding: 0.95rem 1.15rem !important;
    margin-bottom: 0.75rem !important;
}

.stButton > button, .stDownloadButton > button {
    border-radius: 10px !important;
    font-weight: 500 !important;
    transition: all 0.18s ease !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #7C3AED 100%) !important;
    border: 1px solid rgba(165, 180, 252, 0.35) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 18px rgba(99, 102, 241, 0.30) !important;
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 24px rgba(99, 102, 241, 0.45) !important;
}

.stButton > button[kind="secondary"], .stDownloadButton > button {
    background: rgba(15, 22, 38, 0.82) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    color: #E2E8F0 !important;
}

.stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
    border-color: rgba(99, 102, 241, 0.50) !important;
    color: #FFFFFF !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: rgba(10, 14, 25, 0.65);
    padding: 5px;
    border-radius: 12px;
    border: 1px solid var(--border-subtle);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 500;
    font-size: 0.85rem;
    color: #94A3B8;
}

.stTabs [aria-selected="true"] {
    background: rgba(99, 102, 241, 0.22) !important;
    color: #FFFFFF !important;
}

.stTextInput input, .stTextArea textarea, .stNumberInput input {
    background: rgba(11, 15, 26, 0.90) !important;
    border: 1px solid rgba(148, 163, 184, 0.20) !important;
    border-radius: 10px !important;
    color: #F8FAFC !important;
}

.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: #6366F1 !important;
    box-shadow: 0 0 0 1px #6366F1 !important;
}

[data-testid="stFileUploader"] {
    background: rgba(15, 22, 38, 0.55);
    border: 1px dashed rgba(99, 102, 241, 0.45);
    border-radius: 14px;
    padding: 0.75rem;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    overflow: hidden;
}

.dg-activity {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    padding: 0.65rem 0.85rem;
    border-radius: 10px;
    background: rgba(11, 15, 26, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.08);
    margin-bottom: 0.45rem;
}

.dg-activity-title { font-size: 0.84rem; color: #E2E8F0; font-weight: 500; }
.dg-activity-meta { font-size: 0.73rem; color: #64748B; white-space: nowrap; }

.dg-insight-item {
    padding: 0.75rem 0.95rem;
    border-radius: 11px;
    background: rgba(15, 22, 38, 0.65);
    border-left: 3px solid #6366F1;
    border-top: 1px solid var(--border-subtle);
    border-right: 1px solid var(--border-subtle);
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 0.55rem;
    font-size: 0.88rem;
    color: #E2E8F0;
    line-height: 1.45;
}

.dg-insight-fact { border-left-color: #22D3EE; }
.dg-insight-ai { border-left-color: #8B5CF6; }
.dg-insight-warn { border-left-color: #F59E0B; }

code, pre { font-family: 'JetBrains Mono', monospace !important; }

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}
</style>
"""


def inject_css() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(badge: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="dg-hero">
            <div class="dg-hero-badge">✦ {html.escape(badge)}</div>
            <h1 class="dg-hero-title">{html.escape(title)}</h1>
            <p class="dg-hero-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(items: list[dict[str, str]]) -> None:
    cards_html = []
    for item in items:
        color = item.get("color", "#6366F1")
        label = html.escape(str(item.get("label", "")))
        value = html.escape(str(item.get("value", "")))
        delta = html.escape(str(item.get("delta", "")))
        cards_html.append(
            f"""
            <div class="dg-kpi">
                <div class="dg-kpi-top">
                    <span class="dg-kpi-label">{label}</span>
                    <span class="dg-kpi-dot" style="background:{color}; box-shadow: 0 0 10px {color};"></span>
                </div>
                <div class="dg-kpi-value">{value}</div>
                <div class="dg-kpi-delta">{delta}</div>
            </div>
            """
        )
    st.markdown(f'<div class="dg-kpi-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_section_card(title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="dg-card-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="dg-card" style="padding:0.85rem 1.15rem; margin-bottom:0.75rem;">
            <div class="dg-card-title">{html.escape(title)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_box(text: str, variant: str = "fact") -> None:
    cls = {
        "fact": "dg-insight-item dg-insight-fact",
        "ai": "dg-insight-item dg-insight-ai",
        "warn": "dg-insight-item dg-insight-warn",
    }.get(variant, "dg-insight-item")
    st.markdown(f'<div class="{cls}">{html.escape(text)}</div>', unsafe_allow_html=True)


def render_empty_dataset_state(cta_label: str = "Go to Upload & Clean") -> bool:
    st.markdown(
        """
        <div class="dg-card" style="text-align:center; padding: 2.6rem 1.5rem;">
            <div style="font-size:2.2rem; margin-bottom:0.6rem; color:#6366F1;">⇪</div>
            <div style="font-size:1.2rem; font-weight:700; color:#F8FAFC; margin-bottom:0.4rem;">
                No dataset loaded yet
            </div>
            <div style="font-size:0.9rem; color:#94A3B8; max-width:460px; margin:0 auto 1rem auto;">
                Upload a CSV or Excel file, or load a built-in realistic business dataset to unlock
                AI analysis, automated EDA, interactive charts, and machine learning.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, c2, _ = st.columns([1.2, 1, 1.2])
    with c2:
        return st.button(cta_label, type="primary", width="stretch")


def render_activity_row(activity_type: str, summary: str, created_at: str) -> None:
    color_map = {
        "UPLOAD": "cyan",
        "CLEAN": "green",
        "CHAT": "indigo",
        "ML": "amber",
        "INSIGHT": "indigo",
        "REPORT": "green",
        "EXPORT": "cyan",
        "EDA": "indigo",
    }
    pill_cls = color_map.get(activity_type.upper(), "indigo")
    st.markdown(
        f"""
        <div class="dg-activity">
            <div>
                <span class="dg-pill dg-pill-{pill_cls}" style="font-size:0.67rem; padding:1px 7px; margin-right:6px;">
                    {html.escape(activity_type.upper())}
                </span>
                <span class="dg-activity-title">{html.escape(summary)}</span>
            </div>
            <span class="dg-activity-meta">{html.escape(created_at)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_number(val: float | int) -> str:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return str(val)
    abs_v = abs(v)
    if abs_v >= 1_000_000_000:
        return f"{v / 1_000_000_000:,.2f}B"
    if abs_v >= 1_000_000:
        return f"{v / 1_000_000:,.2f}M"
    if abs_v >= 10_000:
        return f"{v:,.0f}"
    if v == int(v):
        return f"{int(v):,}"
    return f"{v:,.2f}"
