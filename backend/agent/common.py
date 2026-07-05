"""Shared building blocks for the LangGraph multi-agent pipeline.

This module holds the cross-cutting pieces that both the graph definition
(`agent/pipeline.py`) and the streaming driver (`agent/driver.py`) depend on:

- Stage lists and loop/error thresholds
- Message-history utilities (sanitize tool-call/ToolMessage pairs, sliding
  window, consecutive-error detection, stage summaries/evidence)
- `_get_llm()` — builds the provider client from current settings

Agent system prompts live in the `agent/prompts/` package (fetched via
`prompts.get_prompt(stage)`); stage routing lives in `agent/routing.py`.

The actual graph topology and agents live in `agent/pipeline.py`; the
WebSocket/HTTP entry points live in `agent/driver.py`.
"""

# ── stdlib ─────────────────────────────────────────────────────────
import logging

# ── LangChain message types + provider bindings ────────────────────
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama

# ── Agent internals ────────────────────────────────────────────────
from agent.parser import parse_agent_text

# ── Stage routing (deterministic forward order) ────────────────────
from agent.routing import STAGES

# ── Cross-module: config, guardrails ───────────────────────────────
from config import settings
from guardrails.prompt_sanitizer import sanitize_stage_findings

logger = logging.getLogger(__name__)

# Message window settings
MAX_WINDOW_MESSAGES = 30  # Start windowing after this many messages
KEEP_INITIAL = 2  # Always keep first N messages (user's original request)
KEEP_RECENT = 20  # Always keep last N messages (recent context + tool results)

# Error loop thresholds
ERROR_RECOVERY_THRESHOLD = 2  # Inject recovery prompt after N consecutive errors
ERROR_ESCALATION_THRESHOLD = 3  # Force return to orchestrator after N

# Kernel-specific thresholds (separate from code errors)
KERNEL_RESTART_THRESHOLD = 2  # Force stop after N consecutive kernel restarts

# Max times the Hungry Agent may send a single stage back for rework before the
# pipeline is forced to proceed (prevents hungry_review ⇄ stage infinite loops).
MAX_HUNGRY_INTERVENTIONS = 1

# Max times the honesty guardrail retries a stage that ran no code before it
# halts honestly instead of pretending the stage completed.
MAX_STAGE_RETRIES = 2

# All stages including general conversation mode
ALL_STAGES = ["general"] + STAGES

# Debate sub-stages — these are part of the "modeling" stage conceptually
# but implemented as separate graph nodes
DEBATE_STAGES = ["modeling_a", "modeling_b", "debate"]


def display_stage(stage: str) -> str:
    """Map internal debate sub-stage node names to the user-facing 'modeling'.

    Lives here (not in pipeline.py) so both pipeline and hitl can import it
    without an import cycle.
    """
    return "modeling" if stage in DEBATE_STAGES else stage



# ─────────────────────── Message Utilities ───────────────────────

def _sanitize_messages(messages: list) -> list:
    """Ensure tool_calls and ToolMessages are always paired.

    OpenAI requires:
    1. Every AIMessage with tool_calls must have matching ToolMessages after it.
    2. Every ToolMessage must follow an AIMessage with matching tool_calls.

    After message windowing, either side can be orphaned. We fix both:
    - Orphan AIMessage (tool_calls without ToolMessages) → strip tool_calls
    - Orphan ToolMessage (no parent AIMessage with tool_calls) → remove it
    """
    if not messages:
        return messages

    # Pass 1: collect all tool_call IDs that have ToolMessage responses
    answered_ids = set()
    for msg in messages:
        if isinstance(msg, ToolMessage) and hasattr(msg, "tool_call_id"):
            answered_ids.add(msg.tool_call_id)

    # Pass 2: collect all tool_call IDs that have AIMessage parents
    offered_ids = set()
    for msg in messages:
        if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                offered_ids.add(tc.get("id"))

    # Pass 3: fix orphans
    sanitized = []
    for msg in messages:
        if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls") and msg.tool_calls:
            # Check if all tool_calls have matching ToolMessages
            all_answered = all(
                tc.get("id") in answered_ids for tc in msg.tool_calls
            )
            if not all_answered:
                msg = msg.copy()
                msg.tool_calls = []
                if not msg.content:
                    msg.content = "[Tool execution was interrupted]"
            sanitized.append(msg)
        elif isinstance(msg, ToolMessage):
            # Check if this ToolMessage has a parent AIMessage
            if hasattr(msg, "tool_call_id") and msg.tool_call_id in offered_ids:
                sanitized.append(msg)
            else:
                # Orphan ToolMessage — skip it (would cause OpenAI 400 error)
                logger.debug("Dropping orphan ToolMessage (id=%s)", getattr(msg, "tool_call_id", "?"))
        else:
            sanitized.append(msg)

    return sanitized


def _apply_message_window(messages: list) -> list:
    """Apply sliding window to keep message history bounded.

    Keeps the first KEEP_INITIAL messages (original context) and the last
    KEEP_RECENT messages (recent work), with a bridging summary in between.

    The cut point is adjusted to never split a tool_call/ToolMessage pair —
    if the recent window starts on a ToolMessage, we pull it back to include
    the parent AIMessage with tool_calls.
    """
    if len(messages) <= MAX_WINDOW_MESSAGES:
        return messages

    initial = messages[:KEEP_INITIAL]

    # Calculate where the "recent" window starts
    recent_start = len(messages) - KEEP_RECENT

    # Adjust: never start on a ToolMessage (it needs its parent AIMessage)
    while recent_start > KEEP_INITIAL and isinstance(messages[recent_start], ToolMessage):
        recent_start -= 1

    recent = messages[recent_start:]
    dropped = messages[KEEP_INITIAL:recent_start]

    if not dropped:
        return messages  # Nothing to drop

    # Build a compact summary of what was dropped
    tool_calls = sum(
        1 for m in dropped
        if isinstance(m, ToolMessage)
    )
    errors = sum(
        1 for m in dropped
        if isinstance(m, ToolMessage) and isinstance(m.content, str) and "ERROR" in m.content
    )
    ai_msgs = sum(1 for m in dropped if isinstance(m, AIMessage))

    summary = (
        f"[{len(dropped)} earlier messages omitted: "
        f"{ai_msgs} agent responses, {tool_calls} code executions"
    )
    if errors:
        summary += f", {errors} errors"
    summary += ". See Execution State for current variable status.]"

    return initial + [SystemMessage(content=summary)] + recent


def _count_consecutive_errors(messages: list) -> tuple[int, list[str], int]:
    """Count consecutive ERROR results in recent ToolMessages.

    Returns (error_count, error_summaries, kernel_restart_count) where:
    - error_count: total consecutive errors (including kernel restarts)
    - error_summaries: last few error messages (truncated)
    - kernel_restart_count: how many of those errors were kernel restarts/fatals
    """
    consecutive = 0
    kernel_restarts = 0
    summaries = []

    # Walk backwards through messages looking at ToolMessages
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            if "KERNEL_FATAL" in content:
                # Fatal kernel error — counted separately and always escalates
                consecutive += 1
                kernel_restarts += 1
                summaries.append(content[:150])
            elif "KERNEL_RESTART" in content or "KERNEL RESTART" in content:
                consecutive += 1
                kernel_restarts += 1
                summaries.append(content[:150])
            elif "ERROR" in content:
                consecutive += 1
                summaries.append(content[:150])
            else:
                break  # First success breaks the streak
        elif isinstance(msg, HumanMessage):
            break  # Don't look past the user's message

    summaries.reverse()
    return consecutive, summaries, kernel_restarts


def _build_stage_summary(messages: list, stage: str) -> str:
    """Build a compact text summary of what happened during a stage.

    No extra LLM call — just counts and key info from messages.
    """
    code_cells = 0
    errors = 0
    decisions = []

    for msg in messages:
        if isinstance(msg, ToolMessage):
            code_cells += 1
            content = msg.content if isinstance(msg.content, str) else ""
            if "ERROR" in content:
                errors += 1
        elif isinstance(msg, AIMessage):
            content = msg.content if isinstance(msg.content, str) else ""
            # Extract decisions from parsed content
            parsed = parse_agent_text(content)
            for part in parsed:
                if part["type"] == "decision":
                    decisions.append(part["content"][:100])

    parts = [f"{stage}: {code_cells} code executions"]
    if errors:
        parts.append(f"{errors} errors")
    if decisions:
        parts.append("Key decisions: " + "; ".join(decisions[:3]))

    return ", ".join(parts)


def build_execution_context(state, session=None) -> str:
    """Assemble the execution-state text block for agent prompts.

    Combines checkpointed logical memory (completed stages, per-stage summaries
    and findings, from `state`) with the live kernel-variable mirror (from
    `session.ledger`). This is the single builder every prompt site shares, so
    logical state has one owner: the checkpointer.
    """
    lines: list[str] = []

    completed = state.get("completed_stages") or []
    if completed:
        lines.append(f"Completed stages: {', '.join(completed)}")

    summaries = state.get("stage_summaries") or {}
    if summaries:
        lines.append("")
        for stage, summary in summaries.items():
            lines.append(f"[{stage}] {summary}")

    findings = state.get("stage_findings") or {}
    if findings:
        lines.append("")
        lines.append("## Findings from Previous Stages")
        lines.append("READ THESE CAREFULLY. Use them to guide your work. "
                     "Do NOT redo analysis that was already done.")
        for stage, text in findings.items():
            lines.append(f"\n### {stage.upper()}")
            lines.append(sanitize_stage_findings(text))

    if session and session.ledger:
        artifacts = session.ledger.artifacts_context_str()
        if artifacts:
            lines.append("")
            lines.append(artifacts)

    return "\n".join(lines) if lines else ""


def _extract_stage_evidence(messages: list, stage: str, exec_context: str = "") -> str:
    """Extract concrete evidence from a stage's work for Hungry Agent review.

    Walks backward through messages to find the current stage's outputs,
    pulling decisions, metrics, and key results into a compact evidence block.
    """
    evidence_parts = [f"## Stage Under Review: {stage}"]

    # Find messages from this stage (stop at the last orchestrator <stage> directive)
    stage_messages = []
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            content = msg.content if isinstance(msg.content, str) else ""
            if "<stage>" in content and msg not in stage_messages:
                break  # Hit the orchestrator's routing message
            stage_messages.insert(0, msg)
        elif isinstance(msg, ToolMessage):
            stage_messages.insert(0, msg)
        elif isinstance(msg, (HumanMessage, SystemMessage)):
            break

    # Extract decisions from <decision> tags
    decisions = []
    for msg in stage_messages:
        if isinstance(msg, AIMessage):
            content = msg.content if isinstance(msg.content, str) else ""
            if isinstance(msg.content, list):
                content = "".join(
                    b["text"] for b in msg.content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            parsed = parse_agent_text(content)
            for part in parsed:
                if part["type"] == "decision":
                    imp = part.get("importance", "normal")
                    decisions.append(f"[{imp}] {part['content'][:200]}")

    if decisions:
        evidence_parts.append("\n### Decisions Made")
        for d in decisions[-8:]:
            evidence_parts.append(f"- {d}")

    # Extract metric lines from tool outputs
    _METRIC_KEYWORDS = {
        "accuracy", "precision", "recall", "f1", "auc", "roc",
        "rmse", "mae", "r2", "r²", "mse", "score", "baseline",
        "cross-val", "cv ", "mean", "std", "class_weight",
        "stratif", "balanced", "imbalance", "shape", "features",
        "columns", "dropped", "removed", "missing", "null",
        "correlation", "outlier", "variance", "train", "test",
    }
    metrics_found = []
    for msg in stage_messages:
        if isinstance(msg, ToolMessage):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            for line in content.split("\n"):
                line_lower = line.lower()
                if any(kw in line_lower for kw in _METRIC_KEYWORDS):
                    cleaned = line.strip()[:200]
                    if cleaned and not cleaned.startswith(("#", "import", "from", "def ")):
                        metrics_found.append(cleaned)

    if metrics_found:
        evidence_parts.append("\n### Key Outputs & Metrics")
        for m in metrics_found[-15:]:
            evidence_parts.append(f"  {m}")

    # Execution summary
    errors = sum(
        1 for msg in stage_messages
        if isinstance(msg, ToolMessage)
        and isinstance(msg.content, str)
        and "ERROR" in msg.content
    )
    code_cells = sum(1 for msg in stage_messages if isinstance(msg, ToolMessage))
    evidence_parts.append("\n### Execution Summary")
    evidence_parts.append(f"- Code cells executed: {code_cells}")
    if errors:
        evidence_parts.append(f"- Errors encountered: {errors}")

    # Execution state (checkpointed logical memory + live kernel mirror)
    if exec_context:
        evidence_parts.append("\n### Current Execution State")
        evidence_parts.append(exec_context)

    return "\n".join(evidence_parts)


# ─────────────────────── LLM Configuration ───────────────────────

# Cache: ollama model name → whether it supports a reasoning/thinking channel.
# Detected via /api/show capabilities; passing think=True to a model that
# doesn't support it makes Ollama 400, so we must gate on real capability.
_ollama_thinking_cache: dict[str, bool] = {}


def _ollama_supports_thinking(model: str, base_url: str) -> bool:
    """True if the Ollama model exposes a reasoning channel (cached)."""
    if model in _ollama_thinking_cache:
        return _ollama_thinking_cache[model]
    supported = False
    try:
        import json as _json
        import urllib.request
        req = urllib.request.Request(
            base_url.rstrip("/") + "/api/show",
            data=_json.dumps({"model": model}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            caps = _json.loads(r.read()).get("capabilities", []) or []
        supported = "thinking" in caps
    except Exception as e:
        logger.warning("Could not detect thinking capability for %s: %s", model, e)
    _ollama_thinking_cache[model] = supported
    logger.info("Ollama model %s thinking support: %s", model, supported)
    return supported


def _get_llm():
    """Build the LLM based on current settings."""
    if settings.llm_provider == "anthropic":
        return ChatAnthropic(
            model=settings.anthropic_model,
            api_key=settings.get_api_key("anthropic"),
            max_tokens=4096,
            temperature=0,
        )
    elif settings.llm_provider == "ollama":
        kwargs = dict(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0,
            num_ctx=8192,
            num_predict=2048,
            keep_alive="30m",
        )
        # Surface the model's reasoning channel when it has one — the driver
        # streams it to the UI as visible thinking (transparency).
        if _ollama_supports_thinking(settings.ollama_model, settings.ollama_base_url):
            kwargs["reasoning"] = True
        return ChatOllama(**kwargs)
    else:
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.get_api_key("openai"),
            max_tokens=4096,
            temperature=0,
        )
