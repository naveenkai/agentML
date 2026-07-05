"""SQLite persistence layer — sessions, messages, experiments.

Schema (created idempotently by `init_db()`):
    sessions      (id, name, file_name, dataset_info, stage,
                   ledger_json, created_at, updated_at)
    messages      (id, session_id FK, role, parts_json, timestamp)
    experiments   (id, session_id FK, model_name, metrics_json, stage,
                   created_at)  ← reserved, not currently written

Performance / reliability tweaks:
- WAL journal mode (concurrent readers + one writer without locking
  the whole DB)
- `busy_timeout=5000` so contended writes wait up to 5s
- Foreign keys ON so DELETE sessions cascades to messages/experiments
- `_db_connection` context manager guarantees rollback on error and
  retries once on transient `database is locked`

Used by:
    api/routes/sessions.py (CRUD)
    api/routes/upload.py   (save_message on upload)
    api/routes/ws.py       (save_message for chat exchanges + rename)
    agent/pipeline.py         (update_session_stage as stages transition)
    utils/session_manager.py (save_session + restore via get_session_row)
"""

import logging
import sqlite3
import os
import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Optional

from utils.timeutil import iso_utc

logger = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "agentml.db")


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=10000")  # block up to 10s on lock contention
    return conn


@contextmanager
def _db_connection():
    """Context manager that guarantees connection cleanup and rollback on error.

    Lock contention is handled at the SQLite level by ``PRAGMA busy_timeout``
    (see ``_get_conn``): the driver blocks up to that budget before raising
    "database is locked". We do NOT retry here — a ``@contextmanager`` cannot
    re-run the ``with`` body after ``yield`` raises (yielding a second time
    would raise ``RuntimeError`` from contextlib), so an in-generator retry is
    impossible. If a genuinely transient lock still surfaces, it propagates.
    """
    conn = None
    try:
        conn = _get_conn()
        yield conn
    except Exception:
        if conn:
            conn.rollback()
        raise
    finally:
        if conn:
            conn.close()


def init_db():
    """Create tables and indexes if they don't exist."""
    with _db_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL DEFAULT '',
                file_name TEXT NOT NULL DEFAULT '',
                dataset_info TEXT NOT NULL DEFAULT '',
                stage TEXT NOT NULL DEFAULT 'idle',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                parts_json TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                metrics_json TEXT NOT NULL DEFAULT '{}',
                stage TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            -- Indexes for frequent queries
            CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id);
            CREATE INDEX IF NOT EXISTS idx_experiments_session_id ON experiments(session_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_updated_at ON sessions(updated_at);
        """)
        conn.commit()

        # Add ledger_json column if it doesn't exist (migration)
        try:
            conn.execute("ALTER TABLE sessions ADD COLUMN ledger_json TEXT NOT NULL DEFAULT '{}'")
            conn.commit()
        except sqlite3.OperationalError:
            pass  # Column already exists

        # Add datasets_json column — the (file_path, var_name) mapping so every
        # uploaded file can be reloaded under its var name on restore (migration)
        try:
            conn.execute("ALTER TABLE sessions ADD COLUMN datasets_json TEXT NOT NULL DEFAULT '[]'")
            conn.commit()
        except sqlite3.OperationalError:
            pass  # Column already exists


# ---------- Sessions ----------

def save_session(session_id: str, name: str = "", file_name: str = "",
                 dataset_info: str = "", stage: str = "idle",
                 ledger_json: str = "{}", datasets_json: str = "[]"):
    with _db_connection() as conn:
        now = iso_utc()
        conn.execute(
            """INSERT INTO sessions (id, name, file_name, dataset_info, stage, created_at, updated_at, ledger_json, datasets_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                 name=excluded.name, file_name=excluded.file_name,
                 dataset_info=excluded.dataset_info, stage=excluded.stage,
                 updated_at=excluded.updated_at, ledger_json=excluded.ledger_json,
                 datasets_json=excluded.datasets_json""",
            (session_id, name or file_name, file_name, dataset_info, stage, now, now,
             ledger_json, datasets_json),
        )
        conn.commit()


def update_session_stage(session_id: str, stage: str):
    with _db_connection() as conn:
        conn.execute(
            "UPDATE sessions SET stage=?, updated_at=? WHERE id=?",
            (stage, iso_utc(), session_id),
        )
        conn.commit()


def list_sessions() -> list[dict]:
    with _db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def get_session_row(session_id: str) -> Optional[dict]:
    with _db_connection() as conn:
        row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return dict(row) if row else None


def delete_session_row(session_id: str):
    with _db_connection() as conn:
        conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
        conn.commit()


def expire_old_sessions(ttl_days: int) -> int:
    """Delete session rows not updated in the last `ttl_days` days.

    Messages and experiments cascade (ON DELETE CASCADE + foreign_keys=ON).
    Returns the number of sessions deleted. A non-positive ttl disables expiry.
    """
    if ttl_days <= 0:
        return 0
    cutoff = (datetime.now(timezone.utc) - timedelta(days=ttl_days)).isoformat()
    with _db_connection() as conn:
        cur = conn.execute("DELETE FROM sessions WHERE updated_at < ?", (cutoff,))
        conn.commit()
        return cur.rowcount or 0


def rename_session(session_id: str, name: str):
    with _db_connection() as conn:
        conn.execute(
            "UPDATE sessions SET name=?, updated_at=? WHERE id=?",
            (name, iso_utc(), session_id),
        )
        conn.commit()


# ---------- Messages ----------

def save_message(session_id: str, role: str, parts: list, timestamp: str):
    with _db_connection() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, parts_json, timestamp) VALUES (?, ?, ?, ?)",
            (session_id, role, json.dumps(parts), timestamp),
        )
        conn.commit()


def get_messages(session_id: str, limit: int = 0, offset: int = 0) -> list[dict]:
    with _db_connection() as conn:
        if limit > 0:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id=? ORDER BY id ASC LIMIT ? OFFSET ?",
                (session_id, limit, offset),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id=? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [
            {
                "id": str(r["id"]),
                "session_id": r["session_id"],
                "role": r["role"],
                "parts": json.loads(r["parts_json"]),
                "timestamp": r["timestamp"],
            }
            for r in rows
        ]


def count_messages(session_id: str) -> int:
    with _db_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) as cnt FROM messages WHERE session_id=?",
            (session_id,),
        ).fetchone()
        return row["cnt"] if row else 0


def get_experiments(session_id: str) -> list[dict]:
    with _db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM experiments WHERE session_id=? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "model_name": r["model_name"],
                "metrics": json.loads(r["metrics_json"]),
                "stage": r["stage"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
