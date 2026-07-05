"""WebSocket endpoint — primary streaming channel between UI and agents.

Endpoint: `/ws/{session_id}`

Inbound message types (from frontend):
    chat            — run the agent with the given user message
    stop            — cancel any in-flight agent run for this session
    hitl_response   — resume an agent that's blocked on an HITL gate
    ping            — keepalive (server replies with pong)

Outbound event types (forwarded from EventEmitter as JSON):
    user_echo, thinking, decision, code, text, debate_turn,
    debate_verdict, stage_update, hitl_request, hitl_resume, error,
    done, session_renamed, ping, pong

Key design points:
- Heartbeat task pings every 30s to keep proxies/load balancers happy
- A single `ws_send_lock` serializes all writes to the socket so the
  streaming task and the main receive loop can't tangle
- Agent runs in a background task; the stream task drains the emitter
  queue and forwards events; on completion, `_run_and_persist` writes
  the collected parts to SQLite
- HITL coordination via `_hitl_events` dict + `_hitl_lock`
- Auto-titling: after the first user↔agent exchange, fires a tiny LLM
  call (`_maybe_auto_title`) to generate a 3-6 word session title and
  pushes `session_renamed` to the WS so the sidebar updates
"""

# ── stdlib ─────────────────────────────────────────────────────────
import asyncio
import json
import logging
from utils.timeutil import iso_utc

# ── FastAPI WebSocket primitives ───────────────────────────────────
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

# ── Internal: session lifecycle, agent execution, DB, guardrails ───
from utils.session_manager import get_session, get_session_lock
from agent.events import EventEmitter
from agent.driver import run_agent_streaming, run_readonly_agent
from agent.routing import STAGES
from db.database import save_message, rename_session, count_messages
from guardrails.rate_limiter import WSMessageRateLimiter
from api.schemas import SESSION_ID_PATTERN

router = APIRouter()
logger = logging.getLogger(__name__)

# Active HITL waiters: session_id -> asyncio.Event + response data
_hitl_events: dict[str, dict] = {}
_hitl_lock = asyncio.Lock()

# Sessions that have already been auto-titled (avoid repeat LLM calls).
# Bounded so it can't grow without limit for the life of the process — eviction
# is harmless because re-titling only ever fires on a session's first exchange.
_titled_sessions: set[str] = set()
_titled_lock = asyncio.Lock()
_MAX_TITLED = 5000


def _mark_titled(session_id: str):
    """Record a session as titled, capping the set size. Call under _titled_lock."""
    if session_id not in _titled_sessions and len(_titled_sessions) >= _MAX_TITLED:
        _titled_sessions.pop()  # drop an arbitrary old entry
    _titled_sessions.add(session_id)


def set_hitl_response(session_id: str, response: dict):
    """Called when user sends an HITL approval via WebSocket.

    Note: This is called from the same asyncio event loop, so direct dict
    access is safe (GIL + single-threaded async). The lock is used in the
    async counterpart for structured access patterns.
    """
    entry = _hitl_events.get(session_id)
    if entry:
        entry["response"] = response
        entry["event"].set()


async def wait_for_hitl(session_id: str, timeout: float = 600) -> dict:
    """Block until user responds to an HITL request. Returns the response dict."""
    evt = asyncio.Event()
    async with _hitl_lock:
        _hitl_events[session_id] = {"event": evt, "response": None}
    try:
        await asyncio.wait_for(evt.wait(), timeout=timeout)
        async with _hitl_lock:
            entry = _hitl_events.get(session_id)
            return (entry["response"] if entry else None) or {"action": "approve"}
    except asyncio.TimeoutError:
        return {"action": "approve", "timeout": True}
    finally:
        async with _hitl_lock:
            _hitl_events.pop(session_id, None)


async def _maybe_auto_title(session_id: str, user_text: str, all_parts: list,
                            websocket: WebSocket, ws_send_lock: asyncio.Lock):
    """Generate a concise LLM-based session title after the first agent response.

    Fire-and-forget: failures are silently ignored.
    """
    async with _titled_lock:
        if session_id in _titled_sessions:
            return

    try:
        # Only auto-title on the first exchange (≤3 messages: system upload + user + agent)
        msg_count = count_messages(session_id)
        if msg_count > 4:
            async with _titled_lock:
                _mark_titled(session_id)
            return

        # Extract first text content from agent response
        agent_text = ""
        for p in all_parts:
            if p.get("type") == "text" and p.get("content"):
                agent_text = p["content"][:300]
                break

        session = get_session(session_id)
        file_name = session.file_name if session else ""

        context = ""
        if file_name:
            context += f"Dataset: {file_name}\n"
        context += f"User: {user_text[:200]}"
        if agent_text:
            context += f"\nAssistant: {agent_text}"

        prompt = (
            "Generate a short title (3-6 words) for this data analysis session. "
            "Be specific to the dataset/topic. No quotes, no period at end.\n\n"
            f"{context}\n\nTitle:"
        )

        from config import settings
        from langchain_core.messages import HumanMessage as HM

        llm = None
        if settings.llm_provider == "anthropic" and settings.get_api_key("anthropic"):
            from langchain_anthropic import ChatAnthropic
            llm = ChatAnthropic(model="claude-sonnet-4-5-20250514",
                                api_key=settings.get_api_key("anthropic"),
                                max_tokens=30, temperature=0.3)
        elif settings.get_api_key("openai"):
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model="gpt-4o-mini",
                             api_key=settings.get_api_key("openai"),
                             max_tokens=30, temperature=0.3)
        elif settings.llm_provider == "ollama":
            from langchain_ollama import ChatOllama
            llm = ChatOllama(model=settings.ollama_model,
                             base_url=settings.ollama_base_url,
                             temperature=0.3,
                             num_predict=30,
                             keep_alive="30m")

        if llm:
            resp = await asyncio.wait_for(
                asyncio.to_thread(llm.invoke, [HM(content=prompt)]),
                timeout=15.0,
            )
            title = resp.content.strip().strip('"').strip("'").strip()[:50]
        else:
            # Fallback: use truncated user text
            title = (user_text or file_name or "Untitled").strip().replace("\n", " ")[:40]

        if title:
            rename_session(session_id, title)
            async with _titled_lock:
                _mark_titled(session_id)
            logger.info("Session %s auto-titled: %s", session_id, title)
            # Notify frontend so sidebar updates
            try:
                async with ws_send_lock:
                    await websocket.send_text(json.dumps({
                        "type": "session_renamed",
                        "data": {"name": title},
                    }))
            except Exception:
                pass

    except Exception as e:
        logger.debug("Auto-title failed for %s: %s", session_id, e)
        async with _titled_lock:
            _mark_titled(session_id)  # Don't retry


async def _heartbeat(websocket: WebSocket, ws_send_lock: asyncio.Lock = None):
    """Send periodic pings to keep the WebSocket connection alive."""
    try:
        while True:
            await asyncio.sleep(30)
            if ws_send_lock:
                async with ws_send_lock:
                    await websocket.send_text(json.dumps({"type": "ping"}))
            else:
                await websocket.send_text(json.dumps({"type": "ping"}))
    except Exception:
        pass  # Socket closed — stop silently


async def _stream_events(websocket: WebSocket, emitter: EventEmitter,
                         ws_send_lock: asyncio.Lock, session_id: str = "",
                         timeout: float = 300) -> list:
    """Stream events from the emitter queue to the WebSocket.

    Returns the list of collected parts for DB persistence.
    Handles CancelledError gracefully — returns parts collected so far.
    """
    all_parts = []
    try:
        while True:
            try:
                event = await asyncio.wait_for(emitter.queue.get(), timeout=timeout)
            except asyncio.TimeoutError:
                try:
                    async with ws_send_lock:
                        await websocket.send_text(json.dumps({
                            "type": "error",
                            "data": {"message": "Agent execution timed out"},
                        }))
                except Exception:
                    pass
                break

            try:
                async with ws_send_lock:
                    await websocket.send_text(event.to_json())
            except Exception:
                pass  # WS may have closed — still collect the part

            # Collect parts for persistence (all event types in order)
            if event.type in ("text", "code", "thinking", "decision",
                              "stage_update", "hitl_request",
                              "debate_turn", "debate_verdict"):
                all_parts.append({
                    "type": event.type,
                    **event.data,
                    "stage": event.stage,
                })

            if event.type == "done":
                break

    except asyncio.CancelledError:
        # Stop requested — return what we have. No error needed.
        logger.info("Stream cancelled for session %s (%d parts collected)", session_id, len(all_parts))
    except Exception:
        logger.exception("Error streaming events")
        try:
            async with ws_send_lock:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "data": {"message": "An unexpected error occurred. Please try again."},
                }))
        except Exception:
            pass

    return all_parts


async def _run_and_persist(session_id: str, agent_task: asyncio.Task,
                           websocket: WebSocket, emitter: EventEmitter,
                           ws_send_lock: asyncio.Lock,
                           user_text: str = ""):
    """Stream events to WS, wait for agent, then persist to DB.

    Handles cancellation gracefully — saves whatever parts were collected.
    """
    all_parts = []
    try:
        all_parts = await _stream_events(websocket, emitter, ws_send_lock,
                                          session_id=session_id, timeout=300)

        # Wait for agent task to finish (it may still be cleaning up)
        try:
            await agent_task
        except asyncio.CancelledError:
            logger.info("Agent task cancelled during persist for %s", session_id)
        except Exception:
            logger.exception("Agent task failed")

    except asyncio.CancelledError:
        # Stop requested — close emitter so agent stops emitting
        logger.info("Run-and-persist cancelled for %s, saving %d parts", session_id, len(all_parts))
        emitter.close()
        # Cancel the agent task too
        if not agent_task.done():
            agent_task.cancel()
            try:
                await agent_task
            except (asyncio.CancelledError, Exception):
                pass

    finally:
        # ALWAYS save whatever we collected — even partial results
        if all_parts:
            try:
                save_message(session_id, "agent", all_parts, iso_utc())
            except Exception:
                logger.exception("Failed to persist agent parts for %s", session_id)

        # Auto-title session after first exchange (fire-and-forget, best-effort)
        if all_parts and session_id not in _titled_sessions:  # fast non-locked check, lock inside
            try:
                asyncio.create_task(
                    _maybe_auto_title(session_id, user_text, all_parts, websocket, ws_send_lock)
                )
            except Exception:
                pass


MAX_WS_MESSAGE_BYTES = 51200  # 50KB


@router.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    # Accept first — CORSMiddleware blocks if we don't accept early
    await websocket.accept()

    # Validate session ID format
    if not SESSION_ID_PATTERN.match(session_id):
        try:
            await websocket.send_text(json.dumps({
                "type": "error",
                "data": {"message": "Invalid session ID format."},
            }))
            await websocket.close(code=4400, reason="Invalid session ID")
        except Exception:
            pass
        return

    session = get_session(session_id)
    if not session:
        try:
            await websocket.send_text(json.dumps({
                "type": "error",
                "data": {"message": "Session not found. Please upload a dataset first."},
            }))
            await websocket.close(code=4004, reason="Session not found")
        except Exception:
            pass
        return
    logger.info(f"WebSocket connected: {session_id}")

    # Reset stage to idle when reconnecting — prevents auto-resuming pipeline
    # User must explicitly request to continue the pipeline
    if session.current_stage in STAGES:
        session.current_stage = "idle"

    # Lock for WebSocket sends — prevents concurrent writes from
    # the streaming task and the main loop (heartbeat, pong, errors)
    ws_send_lock = asyncio.Lock()

    # Start heartbeat to keep connection alive during long agent runs
    heartbeat_task = asyncio.create_task(_heartbeat(websocket, ws_send_lock))
    agent_task = None
    stream_task = None
    ws_rate_limiter = WSMessageRateLimiter(max_messages=20, window=60)

    try:
        while True:
            raw = await websocket.receive_text()
            if len(raw) > MAX_WS_MESSAGE_BYTES:
                async with ws_send_lock:
                    await websocket.send_text(json.dumps({
                        "type": "error",
                        "data": {"message": "Message too large. Maximum size is 50KB."},
                    }))
                continue
            data = json.loads(raw)
            msg_type = data.get("type", "")

            # Rate-limit user-initiated messages (chat, hitl_response)
            if msg_type in ("chat", "hitl_response") and not ws_rate_limiter.is_allowed():
                async with ws_send_lock:
                    await websocket.send_text(json.dumps({
                        "type": "error",
                        "data": {"message": "Too many messages. Please slow down."},
                    }))
                continue

            if msg_type == "chat":
                # User sent a chat message
                user_text = data.get("message", "")
                if not user_text:
                    continue

                # Mode removed — unified smart mode (agent_mode kept for backward compat)

                # Read-only mode — use lightweight agent (no code execution)
                if session.read_only:
                    emitter = EventEmitter()
                    agent_task = asyncio.create_task(
                        _run_readonly_agent(session_id, user_text, emitter, get_session_lock(session_id))
                    )
                    # Stream events — no HITL in read-only, so inline is fine
                    all_parts = []
                    try:
                        while True:
                            try:
                                event = await asyncio.wait_for(emitter.queue.get(), timeout=120)
                            except asyncio.TimeoutError:
                                break
                            await websocket.send_text(event.to_json())
                            if event.type in ("text", "error"):
                                all_parts.append({"type": event.type, **event.data, "stage": event.stage})
                            if event.type == "done":
                                break
                    except Exception:
                        logger.exception("Error in read-only streaming")
                    try:
                        await agent_task
                    except Exception:
                        pass
                    agent_task = None
                    if all_parts:
                        save_message(session_id, "agent", all_parts, iso_utc())
                    continue

                # Check concurrency lock — prevent double agent runs
                lock = get_session_lock(session_id)
                if lock.locked():
                    async with ws_send_lock:
                        await websocket.send_text(json.dumps({
                            "type": "error",
                            "data": {"message": "Agent is already processing a request. Please wait."},
                        }))
                    continue

                # Save user message to DB
                timestamp = iso_utc()
                save_message(session_id, "user",
                             [{"type": "text", "content": user_text}], timestamp)

                # Send back user message echo
                async with ws_send_lock:
                    await websocket.send_text(json.dumps({
                        "type": "user_echo",
                        "data": {
                            "role": "user",
                            "parts": [{"type": "text", "content": user_text}],
                            "timestamp": timestamp,
                        },
                    }))

                # Run agent with streaming (under lock)
                emitter = EventEmitter()

                # Start agent in background task
                agent_task = asyncio.create_task(
                    _run_agent_streaming(session_id, user_text, emitter, lock)
                )

                # Stream events in a SEPARATE task so the main WS loop
                # can still receive hitl_response messages while the agent
                # is paused waiting for HITL approval.
                # When streaming finishes, _run_and_persist saves to DB.
                stream_task = asyncio.create_task(
                    _run_and_persist(session_id, agent_task, websocket, emitter,
                                     ws_send_lock, user_text=user_text)
                )

            elif msg_type == "stop":
                # User clicked stop — cancel running agent without disconnecting
                logger.info(f"Stop requested for session: {session_id}")
                if stream_task and not stream_task.done():
                    stream_task.cancel()
                    try:
                        await asyncio.wait_for(stream_task, timeout=5.0)
                    except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                        pass
                    stream_task = None
                if agent_task and not agent_task.done():
                    agent_task.cancel()
                    try:
                        await asyncio.wait_for(agent_task, timeout=3.0)
                    except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                        pass
                    agent_task = None
                # Clear any pending HITL
                _hitl_events.pop(session_id, None)
                # Confirm stop to frontend
                try:
                    async with ws_send_lock:
                        await websocket.send_text(json.dumps({
                            "type": "stopped",
                            "data": {"message": "Agent stopped."},
                        }))
                except Exception:
                    pass

            elif msg_type == "hitl_response":
                # User responded to an HITL request — unblock the waiting agent
                set_hitl_response(session_id, data.get("response", {}))

            elif msg_type == "pong":
                pass

            elif msg_type == "ping":
                async with ws_send_lock:
                    await websocket.send_text(json.dumps({"type": "pong"}))

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected: {session_id}")
    except Exception:
        logger.exception(f"WebSocket error: {session_id}")
    finally:
        # Clean up: cancel heartbeat, stream task, and any running agent task
        heartbeat_task.cancel()
        # Cancel stream task first (it will cancel agent task internally)
        if stream_task and not stream_task.done():
            stream_task.cancel()
            try:
                await asyncio.wait_for(stream_task, timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        # Belt-and-suspenders: cancel agent task if stream didn't
        if agent_task and not agent_task.done():
            agent_task.cancel()
            try:
                await asyncio.wait_for(agent_task, timeout=3.0)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        # Clean up any HITL waiter
        _hitl_events.pop(session_id, None)


async def _run_agent_streaming(session_id: str, message: str, emitter: EventEmitter,
                               lock: asyncio.Lock):
    """Run the agent and emit events. Uses session lock to prevent concurrent runs."""
    try:
        # Pre-flight: verify provider has an API key
        from config import settings as _settings
        key_error = _settings.validate_provider_key()
        if key_error:
            await emitter.emit_error(key_error)
            return

        async with lock:
            await run_agent_streaming(session_id, message, emitter)
    except asyncio.CancelledError:
        logger.info(f"Agent task cancelled for session: {session_id}")
        # Don't try to emit on a potentially closed emitter — just log
    except Exception:
        logger.exception("Agent streaming failed")
        try:
            await emitter.emit_error("Agent encountered an error. Please try again.")
        except Exception:
            pass
    finally:
        try:
            await emitter.emit_done()
        except Exception:
            pass
        emitter.close()


async def _run_readonly_agent(session_id: str, message: str, emitter: EventEmitter,
                              lock: asyncio.Lock):
    """Run lightweight agent for expired sessions — no code execution."""
    try:
        async with lock:
            await run_readonly_agent(session_id, message, emitter)
    except asyncio.CancelledError:
        logger.info(f"Readonly agent cancelled for session: {session_id}")
    except Exception as e:
        logger.exception("Readonly agent failed")
        try:
            await emitter.emit_error(str(e))
        except Exception:
            pass
    finally:
        try:
            await emitter.emit_done()
        except Exception:
            pass
        emitter.close()
