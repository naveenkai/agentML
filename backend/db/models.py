"""Pydantic record models for database rows.

Mirrors the SQLite schema in `db/database.py`. These are used when an
API endpoint needs typed access to a row (rather than the raw dict
returned by sqlite3.Row). Currently used sparingly — most routes just
return the dict form directly.
"""

from pydantic import BaseModel


class SessionInfo(BaseModel):
    id: str
    name: str
    file_name: str
    dataset_info: str = ""
    stage: str = "idle"
    created_at: str
    updated_at: str


class MessageRecord(BaseModel):
    id: str
    session_id: str
    role: str
    parts: list
    timestamp: str
