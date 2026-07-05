"""Entry points that drive the compiled LangGraph pipeline.

    run_agent_streaming(session_id, message, emitter)   # async, WS-driven
    run_agent(session_id, message) -> list[dict]        # async HTTP fallback
    run_readonly_agent(session_id, message, emitter)    # expired sessions

State lives in the LangGraph checkpointer (thread_id == session_id), so each
turn only injects the new HumanMessage plus the volatile session fields
(dataset_info, current_stage, ...). The driver reconstructs UI events from the
graph's `updates`/`custom` streams:

- `updates`: react-agent `agent` nodes yield AIMessages (parsed into
  thinking/decision/text); `tools` nodes yield ToolMessages whose `.artifact`
  carries the rich result (plots/tables) for code events.
- `custom`: stage/debate events emitted from inside nodes via
  `get_stream_writer()`.

HITL: if the graph interrupts, the pending `Interrupt` payload is surfaced as
an `hitl_request`; the driver blocks on `wait_for_hitl` and resumes the graph
with `Command(resume=...)`.
"""

# ── stdlib ─────────────────────────────────────────────────────────
import logging
import re

# ── LangChain / LangGraph ──────────────────────────────────────────
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.types import Command

# ── Agent internals ────────────────────────────────────────────────
from agent.common import _get_llm, DEBATE_STAGES, build_execution_context, display_stage
from agent.parser import parse_agent_text, extract_stage_directive
from agent.llm_utils import ainvoke_with_retry
from agent.events import EventEmitter
from agent.pipeline import get_graph

# ── Cross-module ───────────────────────────────────────────────────
from utils.session_manager import get_session, persist_session
from db.database import update_session_stage
from guardrails.prompt_sanitizer import sanitize_user_message

logger = logging.getLogger(__name__)

# How many times to transparently re-run a turn after a transient Ollama
# tool-call parse glitch (see _is_ollama_tool_parse_error).
MAX_TURN_RETRIES = 2

# ── Tool-capability guardrail ──────────────────────────────────────
# Some models (e.g. qwen2.5-coder via Ollama) don't call the `execute_code`
# tool — they write analysis code as a fenced text block, OR emit the tool call
# itself as text (```json {"name":"execute_code","arguments":{"code":...}}```).
# Either way nothing runs and the user sees code but no results. When a chat
# turn ends this way we surface an honest note. Pipeline stages already have
# their own "no executed code" honesty guardrail (see pipeline.py).
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9]*\s*\n([\s\S]+?)```")
_TOOL_AS_TEXT_RE = re.compile(r'["\']name["\']\s*:\s*["\']execute_code["\']')

TOOL_CAPABILITY_NOTE = (
    "⚠️ The selected model wrote code but didn't run it, so there are no computed "
    "results above. This model doesn't reliably support tool-calling in chat. For "
    "live execution, switch to a cloud model (e.g. GPT-4o) or a tool-capable local "
    "model (e.g. gpt-oss, llama3) using the model selector."
)


def _looks_like_unrun_code(text: str) -> bool:
    """True if `text` looks like code the model wrote but never executed."""
    if not text:
        return False
    # The model emitted the tool call itself as text instead of calling it.
    if _TOOL_AS_TEXT_RE.search(text):
        return True
    if "```" not in text:
        return False
    for m in _CODE_FENCE_RE.finditer(text):
        body = m.group(1)
        if any(tok in body for tok in ("import ", "print(", "=", "(", "def ", "execute_code")):
            return True
    return False


def _is_ollama_tool_parse_error(e: Exception) -> bool:
    """Detect Ollama's intermittent gpt-oss tool-call JSON parse failure.

    Ollama's harmony parser sometimes emits malformed JSON for a model's
    tool call (e.g. a `<|message|>` delimiter leaking into the args, or raw
    newlines in a string literal), raising a ResponseError *server-side*
    before the args ever reach our tool. It's non-deterministic, so a plain
    re-run usually succeeds.
    """
    s = str(e).lower()
    if "parsing tool call" in s or "error parsing tool" in s:
        return True
    if type(e).__name__ == "ResponseError" and ("tool call" in s or "string literal" in s):
        return True
    return False


def _friendly_error(e: Exception) -> str:
    """Turn an internal exception into a user-facing, actionable message."""
    if _is_ollama_tool_parse_error(e):
        return (
            "The local model produced a malformed tool call that Ollama couldn't "
            "parse — a known intermittent issue with gpt-oss tool calling. I retried "
            "automatically but it kept happening. Please try again, or re-pull the "
            "model (`ollama pull gpt-oss:20b`) / switch to another model in Settings."
        )
    return f"Agent error: {str(e)[:300]}"


def _text_of(msg) -> str:
    """Flatten an AIMessage's content (str or content-blocks) to text."""
    if isinstance(msg.content, str):
        return msg.content
    if isinstance(msg.content, list):
        return "".join(
            b["text"] for b in msg.content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def _reasoning_of(msg) -> str:
    """The model's reasoning-channel text, if any (e.g. Ollama gpt-oss thinking).

    Providers that expose a separate reasoning channel put it on
    ``additional_kwargs['reasoning_content']`` rather than in the message
    content, so it's invisible unless we surface it explicitly.
    """
    return (getattr(msg, "additional_kwargs", None) or {}).get("reasoning_content", "") or ""


def _fallback_result(msg: ToolMessage) -> dict:
    content = msg.content if isinstance(msg.content, str) else str(msg.content)
    return {
        "success": "ERROR" not in content,
        "stdout": content,
        "stderr": "",
        "error": None,
        "plots": [],
        "tables": [],
    }


async def _emit_message_parts(text: str, stage: str, emitter: EventEmitter):
    """Emit thinking/decision/text parts of a message (skipping internal ones)."""
    if not text or text.startswith("[HUNGRY AGENT REVIEW"):
        return
    parsed = parse_agent_text(text)
    if extract_stage_directive(parsed) == "complete":
        return  # orchestrator completion routing — not user-facing
    for part in parsed:
        if part["type"] == "thinking":
            await emitter.emit_thinking(part["content"], stage=stage)
        elif part["type"] == "decision":
            await emitter.emit_decision(part["content"],
                                        importance=part.get("importance", "normal"),
                                        stage=stage)
        elif part["type"] == "text" and part["content"]:
            await emitter.emit_text(part["content"], stage=stage)


async def _forward_custom(payload: dict, emitter: EventEmitter):
    """Forward a custom-stream event from a node onto the WS emitter."""
    if not isinstance(payload, dict):
        return
    kind = payload.get("kind")
    stage = payload.get("stage", "")
    if kind == "stage_update":
        await emitter.emit_stage_update(payload.get("stage", ""), payload.get("progress", 0.0))
    elif kind == "code":
        await emitter.emit_code(code=payload.get("code", ""), result=payload.get("result", {}),
                                description=payload.get("description", ""), stage=stage)
    elif kind == "text":
        await emitter.emit_text(payload.get("content", ""), stage=stage)
    elif kind == "thinking":
        await emitter.emit_thinking(payload.get("content", ""), stage=stage)
    elif kind == "decision":
        await emitter.emit_decision(payload.get("content", ""),
                                    importance=payload.get("importance", "normal"), stage=stage)
    elif kind == "debate_turn":
        await emitter.emit_debate_turn(agent=payload.get("agent", ""),
                                       content=payload.get("content", ""),
                                       round_num=payload.get("round", 0),
                                       round_title=payload.get("round_title", ""))
    elif kind == "debate_verdict":
        await emitter.emit_debate_verdict(winner=payload.get("winner", ""),
                                          winner_team=payload.get("winner_team", ""),
                                          model_name=payload.get("model_name", ""),
                                          reasoning=payload.get("reasoning", ""))


async def _process_updates(ns: tuple, payload: dict, session, emitter: EventEmitter,
                           pending_code: dict, turn_state: dict = None):
    """Translate a `updates` chunk into UI events.

    `turn_state` (optional) accumulates signals for the tool-capability guardrail:
    `code_ran` (did any execute_code result come back) and the last agent text +
    stage (to detect a code-block-without-execution chat reply).
    """
    turn_state = turn_state if turn_state is not None else {}
    for node, delta in payload.items():
        if not isinstance(delta, dict):
            continue
        msgs = delta.get("messages") or []

        if ns:  # inside a react-agent subgraph
            stage_node = ns[-1].split(":")[0]
            disp = display_stage(stage_node)
            if node == "agent":
                for m in msgs:
                    if not isinstance(m, AIMessage):
                        continue
                    for tc in (getattr(m, "tool_calls", None) or []):
                        if tc.get("name") == "execute_code":
                            pending_code[tc.get("id")] = (tc.get("args") or {}).get("code", "")
                    reasoning = _reasoning_of(m)
                    if reasoning:
                        await emitter.emit_thinking(reasoning, stage=disp)
                    text = _text_of(m)
                    turn_state["last_text"] = text
                    turn_state["last_stage"] = disp
                    await _emit_message_parts(text, disp, emitter)
            elif node == "tools":
                for m in msgs:
                    if isinstance(m, ToolMessage):
                        turn_state["code_ran"] = True
                        rich = getattr(m, "artifact", None) or _fallback_result(m)
                        # Prefer the code carried on the artifact (robust); fall
                        # back to the id-keyed stash for older/other tool paths.
                        code = (rich.get("code") if isinstance(rich, dict) else "") \
                            or pending_code.pop(m.tool_call_id, "")
                        await emitter.emit_code(code=code, result=rich, description="", stage=disp)
            continue

        # top-level nodes
        if node == "orchestrator":
            for m in msgs:
                if isinstance(m, AIMessage):
                    reasoning = _reasoning_of(m)
                    if reasoning:
                        await emitter.emit_thinking(reasoning, stage="orchestrator")
                    await _emit_message_parts(_text_of(m), "orchestrator", emitter)
        elif node == "halt":
            halt_stage = delta.get("current_stage", "")
            for m in msgs:
                if isinstance(m, AIMessage):
                    await _emit_message_parts(_text_of(m), halt_stage, emitter)
        # rollup stage nodes, debate, hungry_review, dispatch, start_pipeline → skip


def _build_input_state(session, message: str) -> dict:
    return {
        "messages": [HumanMessage(content=sanitize_user_message(message))],
        "session_id": session.session_id,
        "dataset_info": session.dataset_info or "",
        "current_stage": session.current_stage or "idle",
        "problem_statement": session.problem_statement or "",
        "stage_history": list(session.stage_history),
    }


def _config_for(session_id: str) -> dict:
    return {
        "configurable": {"thread_id": session_id, "session_id": session_id},
        "recursion_limit": 100,
    }


async def _sync_session_from_state(session, config):
    """Pull final pipeline state out of the checkpointer back onto the session."""
    try:
        snap = await get_graph().aget_state(config)
    except Exception:
        return
    vals = (snap.values if snap else None) or {}
    cs = vals.get("current_stage")
    if cs:
        session.current_stage = "modeling" if cs in DEBATE_STAGES else cs
    if vals.get("problem_statement"):
        session.problem_statement = vals["problem_statement"]
    if vals.get("stage_history"):
        session.stage_history = vals["stage_history"]
    if vals.get("analysis_type"):
        session.analysis_type = vals["analysis_type"]
    try:
        update_session_stage(session.session_id, session.current_stage)
    except Exception:
        pass
    persist_session(session)


# ─────────────────────── Streaming (WebSocket) ───────────────────────

async def run_agent_streaming(session_id: str, message: str, emitter: EventEmitter):
    """Run the multi-agent pipeline with real-time event streaming."""
    session = get_session(session_id)
    if not session:
        await emitter.emit_error("Session not found.")
        return

    graph = get_graph()
    config = _config_for(session_id)
    current_input = _build_input_state(session, message)
    pending_code: dict = {}
    turn_state: dict = {}

    logger.info("STREAM_START: session=%s, stage=%s", session_id, session.current_stage)

    attempt = 0
    try:
        while True:  # turn-level retry for transient Ollama tool-parse glitches
            try:
                # ── HITL-aware drive loop ──
                while True:
                    async for ns, mode, payload in graph.astream(
                        current_input, config, stream_mode=["updates", "custom"], subgraphs=True
                    ):
                        if mode == "custom":
                            await _forward_custom(payload, emitter)
                        else:  # "updates"
                            await _process_updates(ns, payload, session, emitter,
                                                   pending_code, turn_state)

                    # HITL: resume if the graph paused on an interrupt
                    snap = await graph.aget_state(config)
                    interrupts = getattr(snap, "interrupts", None) or []
                    if interrupts:
                        val = getattr(interrupts[0], "value", None) or {}
                        await emitter.emit_hitl_request(
                            question=val.get("question", "Approve to continue?"),
                            options=val.get("options", []),
                            context=val.get("context", ""),
                            stage=val.get("stage", ""),
                        )
                        from api.routes.ws import wait_for_hitl
                        response = await wait_for_hitl(session_id)
                        current_input = Command(resume=response)
                        continue
                    break

                # ── Tool-capability guardrail (chat mode only) ──
                # If a chat reply ended with code but nothing executed, the model
                # wrote code as text instead of calling execute_code. Say so, so
                # the user isn't left with code and no results. Pipeline stages
                # have their own honesty guardrail, so scope this to `general`.
                if (turn_state.get("last_stage") == "general"
                        and not turn_state.get("code_ran")
                        and _looks_like_unrun_code(turn_state.get("last_text", ""))):
                    logger.info("Tool-capability guardrail fired (model wrote code, ran none)")
                    await emitter.emit_text(TOOL_CAPABILITY_NOTE, stage="general")

                break  # turn completed successfully

            except Exception as e:
                if _is_ollama_tool_parse_error(e) and attempt < MAX_TURN_RETRIES:
                    attempt += 1
                    logger.warning("Ollama tool-parse glitch — retrying turn (%d/%d): %s",
                                   attempt, MAX_TURN_RETRIES, str(e)[:160])
                    # Resume from the checkpoint (input=None) so the failed node
                    # re-runs without re-appending the user's message.
                    current_input = None
                    continue
                raise

    except Exception as e:
        logger.exception("Agent streaming error")
        try:
            await emitter.emit_error(_friendly_error(e))
        except Exception:
            logger.warning("Failed to emit error to client")
    finally:
        await _sync_session_from_state(session, config)


# ─────────────────────── Read-Only Agent (expired sessions) ───────────────────────

_READONLY_SYS = """You are AgentML, a data science assistant. This session has EXPIRED — the code execution environment is no longer available.

You CAN:
- Discuss insights and findings from the previous analysis
- Answer questions about the data, models, and results
- Explain decisions that were made during the pipeline
- Suggest next steps and improvements
- Talk numbers — reference specific metrics, correlations, and results from the previous analysis

You CANNOT:
- Execute any code (the kernel is gone)
- Access the dataset directly
- Train models or create new visualizations

If the user wants to run code or continue active analysis, tell them: "To run code, please re-upload your dataset. Your conversation history and insights will be preserved."
"""


async def run_readonly_agent(session_id: str, message: str, emitter: EventEmitter):
    """Handle conversation for expired sessions — no code execution, insights only."""
    session = get_session(session_id)
    if not session:
        await emitter.emit_error("Session not found.")
        return

    llm = _get_llm()
    sys_content = _READONLY_SYS

    # One snapshot of the checkpointed thread: logical analysis context + history.
    snap_values: dict = {}
    try:
        snap = await get_graph().aget_state({"configurable": {"thread_id": session_id}})
        snap_values = (snap.values if snap else None) or {}
    except Exception:
        snap_values = {}

    ctx = build_execution_context(snap_values, session)
    if ctx:
        sys_content += f"\n\n## Previous Analysis Context\n{ctx}"
    if session.dataset_info:
        sys_content += f"\n\n## Dataset Info (from previous session)\n{session.dataset_info}"

    # Prefer the checkpointer thread history; fall back to the DB parts table.
    history: list = [
        m for m in (snap_values.get("messages") or [])
        if isinstance(m, (HumanMessage, AIMessage))
    ][-20:]

    if not history:
        from db.database import get_messages
        for m in get_messages(session_id, limit=20):
            parts = m.get("parts", [])
            if m.get("role") == "user":
                text = parts[0].get("content", "") if parts else ""
                history.append(HumanMessage(content=text))
            elif m.get("role") == "agent":
                text_parts = [p.get("content", "") for p in parts if p.get("type") == "text"]
                if text_parts:
                    history.append(AIMessage(content="\n".join(text_parts)))

    history.append(HumanMessage(content=message))
    messages = [SystemMessage(content=sys_content)] + history[-20:]
    response = await ainvoke_with_retry(llm, messages)
    await emitter.emit_text(_text_of(response), stage="readonly")


# ─────────────────────── Sync HTTP fallback ───────────────────────

async def run_agent(session_id: str, user_message: str) -> list[dict]:
    """Non-streaming agent run (HTTP fallback). Returns rendered parts.

    HITL gates can't be answered interactively over plain HTTP (only the
    streaming/WS path surfaces them to the user). So if the graph pauses on an
    interrupt, we auto-approve and resume — otherwise the pipeline would halt at
    the first gate and silently return a truncated result. A bounded loop keeps
    a misbehaving graph from spinning forever.
    """
    session = get_session(session_id)
    if not session:
        return [{"type": "text", "content": "Error: Session not found."}]

    graph = get_graph()
    config = _config_for(session_id)
    result = await graph.ainvoke(_build_input_state(session, user_message), config)

    # Auto-approve any HITL interrupts (the HTTP path is non-interactive).
    for _ in range(20):
        snap = await graph.aget_state(config)
        if not (getattr(snap, "interrupts", None) or []):
            break
        result = await graph.ainvoke(
            Command(resume={"action": "approve", "auto": True}), config
        )

    # Single source of truth: project the checkpointer's final state onto the
    # session (same path the streaming driver uses).
    await _sync_session_from_state(session, config)

    return _extract_response_parts(result.get("messages", []))


def _extract_response_parts(messages: list) -> list[dict]:
    """Walk messages from the last HumanMessage, extracting UI parts."""
    parts: list[dict] = []
    last_human = -1
    for i, m in enumerate(messages):
        if isinstance(m, HumanMessage):
            last_human = i
    if last_human == -1:
        return parts

    sub = messages[last_human + 1:]
    tool_by_id = {m.tool_call_id: m for m in sub if isinstance(m, ToolMessage)}

    for m in sub:
        if not isinstance(m, AIMessage):
            continue
        reasoning = _reasoning_of(m)
        if reasoning:
            parts.append({"type": "thinking", "content": reasoning})
        text = _text_of(m)
        if text and not text.startswith("[HUNGRY AGENT REVIEW"):
            for part in parse_agent_text(text):
                if part["type"] in ("thinking", "decision", "text"):
                    parts.append(part)
        for tc in (getattr(m, "tool_calls", None) or []):
            if tc.get("name") != "execute_code":
                continue
            tm = tool_by_id.get(tc.get("id"))
            rich = getattr(tm, "artifact", None) if tm else None
            if not rich:
                rich = _fallback_result(tm) if tm else {
                    "success": True, "stdout": "", "stderr": "",
                    "error": None, "plots": [], "tables": [],
                }
            # Prefer the code carried on the artifact (robust); fall back to the
            # tool-call args.
            code = (rich.get("code") if isinstance(rich, dict) else "") \
                or (tc.get("args") or {}).get("code", "")
            parts.append({"type": "code", "code": code, "result": rich})

    return parts
