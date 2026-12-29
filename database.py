"""SQLite persistence for sessions, chat history, datasets, and analysis logs."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import DB_PATH


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class DatabaseManager:
    """Thread-safe lightweight SQLite repository for DataGenius AI."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    dataset_name TEXT,
                    row_count INTEGER DEFAULT 0,
                    col_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    explanation TEXT,
                    code_used TEXT,
                    chart_spec_json TEXT,
                    mode TEXT DEFAULT 'local',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS analysis_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    activity_type TEXT NOT NULL,
                    dataset_name TEXT,
                    summary TEXT NOT NULL,
                    details_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    dataset_name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    markdown_content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
                CREATE INDEX IF NOT EXISTS idx_logs_created ON analysis_logs(id DESC);
                """
            )

    def create_session(
        self,
        title: str = "New Analysis Session",
        dataset_name: str | None = None,
        row_count: int = 0,
        col_count: int = 0,
    ) -> str:
        session_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, title, dataset_name, row_count, col_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, title, dataset_name, row_count, col_count, now, now),
            )
        return session_id

    def update_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        dataset_name: str | None = None,
        row_count: int | None = None,
        col_count: int | None = None,
    ) -> None:
        fields = ["updated_at = ?"]
        params: list[Any] = [_utc_now()]
        if title is not None:
            fields.append("title = ?")
            params.append(title)
        if dataset_name is not None:
            fields.append("dataset_name = ?")
            params.append(dataset_name)
        if row_count is not None:
            fields.append("row_count = ?")
            params.append(row_count)
        if col_count is not None:
            fields.append("col_count = ?")
            params.append(col_count)
        params.append(session_id)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE sessions SET {', '.join(fields)} WHERE session_id = ?",
                params,
            )

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.session_id) AS message_count
                FROM sessions s
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return dict(row) if row else None

    def delete_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        explanation: str | None = None,
        code_used: str | None = None,
        chart_spec: dict[str, Any] | None = None,
        mode: str = "local",
    ) -> int:
        now = _utc_now()
        chart_json = json.dumps(chart_spec) if chart_spec else None
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (session_id, role, content, explanation, code_used, chart_spec_json, mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content, explanation, code_used, chart_json, mode, now),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            return int(cur.lastrowid)

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            if item.get("chart_spec_json"):
                try:
                    item["chart_spec"] = json.loads(item["chart_spec_json"])
                except json.JSONDecodeError:
                    item["chart_spec"] = None
            else:
                item["chart_spec"] = None
            results.append(item)
        return results

    def clear_messages(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (_utc_now(), session_id),
            )

    def log_activity(
        self,
        activity_type: str,
        summary: str,
        *,
        session_id: str | None = None,
        dataset_name: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analysis_logs (session_id, activity_type, dataset_name, summary, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    activity_type,
                    dataset_name,
                    summary,
                    json.dumps(details) if details else None,
                    _utc_now(),
                ),
            )

    def get_recent_activity(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM analysis_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        items = []
        for r in rows:
            d = dict(r)
            if d.get("details_json"):
                try:
                    d["details"] = json.loads(d["details_json"])
                except json.JSONDecodeError:
                    d["details"] = {}
            else:
                d["details"] = {}
            items.append(d)
        return items

    def save_report(
        self,
        dataset_name: str,
        title: str,
        markdown_content: str,
        session_id: str | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO reports (session_id, dataset_name, title, markdown_content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, dataset_name, title, markdown_content, _utc_now()),
            )
            return int(cur.lastrowid)

    def list_reports(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reports ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> dict[str, int]:
        with self._connect() as conn:
            sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            messages = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            logs = conn.execute("SELECT COUNT(*) FROM analysis_logs").fetchone()[0]
            reports = conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
        return {
            "sessions": int(sessions),
            "messages": int(messages),
            "analyses": int(logs),
            "reports": int(reports),
        }
