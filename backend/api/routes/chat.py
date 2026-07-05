"""Legacy synchronous chat endpoint — HTTP fallback when WebSocket fails.

Endpoint: `POST /api/chat`

The primary chat channel is the WebSocket at `/ws/{session_id}` (see
api/routes/ws.py). This HTTP endpoint exists so that:
  1. The frontend can fall back if the WS handshake fails
  2. Simple CLI / curl clients can hit the agent without WS plumbing

Trade-offs vs the WebSocket path:
  - No streaming — the client gets one response after the full graph run
  - No HITL support (HITL requires the bidirectional channel)
  - Same code execution + session model as the WS path
"""

import logging
from fastapi import APIRouter, HTTPException

# Internal: schema, agent entry point, settings, session lock
from api.schemas import ChatRequest, ChatResponse
from agent.driver import run_agent
from config import settings
from utils.session_manager import get_session, get_session_lock

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    # Pre-flight: verify provider has an API key
    key_error = settings.validate_provider_key()
    if key_error:
        raise HTTPException(status_code=400, detail=key_error)

    session = get_session(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Please upload a dataset first.")

    # Prevent concurrent agent runs on the same session
    lock = get_session_lock(req.session_id)
    if lock.locked():
        raise HTTPException(status_code=409, detail="Agent is already processing a request. Please wait.")

    try:
        async with lock:
            parts = await run_agent(req.session_id, req.message)
    except Exception as e:
        logger.exception("Agent run failed")
        error_msg = str(e)
        if "api_key" in error_msg.lower() or "auth" in error_msg.lower():
            raise HTTPException(
                status_code=400,
                detail="LLM API key not configured or invalid. Please set it in Settings."
            )
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during agent execution. Please try again.",
        )

    return ChatResponse(session_id=req.session_id, parts=parts)
