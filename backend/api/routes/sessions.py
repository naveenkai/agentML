"""Session CRUD endpoints — what powers the sidebar.

Endpoints:
    POST   /api/sessions          — create empty session (no-upload chat)
    GET    /api/sessions          — list all (for sidebar)
    GET    /api/sessions/{id}     — detail + paginated messages
    DELETE /api/sessions/{id}     — destroy session + delete DB row
    PATCH  /api/sessions/{id}     — rename

Session detail also returns `is_read_only=true` when the underlying CSV
is no longer on disk — the frontend uses this to show a banner and
disable code-execution affordances.
"""

import uuid
from fastapi import APIRouter, HTTPException, Query

# Internal: schemas, DB CRUD, session lifecycle
from api.schemas import RenameRequest, SESSION_ID_PATTERN
from db.database import (
    list_sessions, get_session_row, delete_session_row,
    rename_session, get_messages, get_experiments, count_messages,
)
from utils.session_manager import create_session, destroy_session, get_session

router = APIRouter()


def _validate_session_id(session_id: str):
    """Raise 400 if session_id is not a valid UUID."""
    if not SESSION_ID_PATTERN.match(session_id):
        raise HTTPException(status_code=400, detail="Invalid session ID format")


@router.post("/sessions")
async def create_new_session():
    """Create a new session without file upload — for chat-only mode."""
    session_id = str(uuid.uuid4())
    create_session(session_id)
    return {"session_id": session_id, "status": "ok"}


@router.get("/sessions")
async def get_sessions():
    """List all sessions for the sidebar."""
    sessions = list_sessions()
    return {"sessions": sessions}


@router.get("/sessions/{session_id}")
async def get_session_detail(
    session_id: str,
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
):
    """Get a session with its message history (paginated)."""
    _validate_session_id(session_id)
    row = get_session_row(session_id)
    if not row:
        raise HTTPException(status_code=404, detail="Session not found")

    messages = get_messages(session_id, limit=limit, offset=offset)
    total = count_messages(session_id)
    experiments = get_experiments(session_id)

    # Check if session is read-only (expired — no CSV file on disk)
    live_session = get_session(session_id)
    is_read_only = live_session.read_only if live_session else False

    return {
        "session": row,
        "messages": messages,
        "experiments": experiments,
        "is_read_only": is_read_only,
        "pagination": {
            "total": total,
            "limit": limit,
            "offset": offset,
        },
    }


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and its data."""
    _validate_session_id(session_id)
    row = get_session_row(session_id)
    if not row:
        raise HTTPException(status_code=404, detail="Session not found")

    destroy_session(session_id)
    delete_session_row(session_id)
    return {"status": "ok"}


@router.patch("/sessions/{session_id}")
async def patch_session(session_id: str, req: RenameRequest):
    """Rename a session."""
    _validate_session_id(session_id)
    row = get_session_row(session_id)
    if not row:
        raise HTTPException(status_code=404, detail="Session not found")

    rename_session(session_id, req.name)
    return {"status": "ok", "name": req.name}
