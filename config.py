"""Core configuration, theme tokens, and app metadata for DataGenius AI."""

from pathlib import Path

APP_NAME = "DataGenius AI"
APP_TAGLINE = "Your Personal AI Data Scientist"
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "datagenius.db"

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
MAX_UPLOAD_SIZE_MB = 50
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

PALETTE = {
    "bg_primary": "#06080F",
    "bg_secondary": "#0B0F1A",
    "bg_surface": "#0F1626",
    "bg_elevated": "#141D31",
    "border_subtle": "rgba(148, 163, 184, 0.12)",
    "border_strong": "rgba(148, 163, 184, 0.24)",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "accent_indigo": "#6366F1",
    "accent_violet": "#8B5CF6",
    "accent_cyan": "#22D3EE",
    "accent_emerald": "#10B981",
    "accent_amber": "#F59E0B",
    "accent_rose": "#F43F5E",
}

CHART_COLORS = [
    "#6366F1",
    "#22D3EE",
    "#8B5CF6",
    "#10B981",
    "#F59E0B",
    "#F43F5E",
    "#3B82F6",
    "#14B8A6",
    "#EC4899",
    "#A855F7",
]

NAV_PAGES = [
    {"id": "dashboard", "label": "Dashboard", "icon": "◈"},
    {"id": "upload", "label": "Upload & Clean", "icon": "⇪"},
    {"id": "chatbot", "label": "AI Data Analyst", "icon": "✦"},
    {"id": "eda", "label": "Automated EDA", "icon": "◎"},
    {"id": "visualizations", "label": "Visualizations", "icon": "▤"},
    {"id": "ml_lab", "label": "ML Lab", "icon": "⬡"},
    {"id": "insights", "label": "AI Insights", "icon": "◆"},
    {"id": "history", "label": "History & Export", "icon": "◷"},
]
