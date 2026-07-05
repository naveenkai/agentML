"""LangGraph topology + agents for the multi-agent ML pipeline.

The graph is compiled ONCE at app startup (see `compile_graph`) with an
`AsyncSqliteSaver` checkpointer. State (messages, current_stage,
problem_statement, stage_history) is owned by the checkpointer, keyed on
`thread_id == session_id`; each user turn sends only the new HumanMessage.

Topology:

    START ─▶ entry_router ─▶ general (react agent) ─▶ start_pipeline ─▶ dispatch
                          └▶ dispatch  (resume active pipeline)

    dispatch ─▶ {preprocessing, eda, feature_engineering, modeling_a, evaluation}
             └──(hard stop)──▶ halt ─▶ END

    stage (react) ─▶ hungry_review ─▶ (INTERVENE) ─▶ redo the stage
    modeling_a ─▶ modeling_b ─▶ debate ─▶ hungry_review ─▶ (PROCEED) ─▶ stage_gate

    stage_gate ─▶ (approve) ─▶ orchestrator
               └▶ (modify/reject) ─▶ dispatch  (re-run current stage)

    orchestrator ──Command(goto)──▶ dispatch   (next stage; forward is
                 └──Command(goto=END)            deterministic — LLM is only
                                                 consulted after evaluation to
                                                 finish vs. revisit)

Control flow is deterministic except at two judgment points: the Hungry Agent's
INTERVENE verdict (per-stage rework) and the orchestrator's post-evaluation
finish-vs-revisit decision. The forward stage order never calls an LLM.

Per-stage agents are built with `create_react_agent`; the dynamic system
prompt (dataset info, findings, execution state, recovery notices) is
assembled by a `prompt` callable. The `execute_code` tool returns
`(content, artifact)` so rich results ride on `ToolMessage.artifact`.

Live UI events are emitted from inside nodes via `get_stream_writer()`
(custom stream channel) and reconstructed from `updates` by
`agent/driver.py`.
"""

# ── stdlib ─────────────────────────────────────────────────────────
import asyncio
import logging

# ── LangChain / LangGraph ──────────────────────────────────────────
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command
from langgraph.config import get_stream_writer

# ── Agent internals ────────────────────────────────────────────────
from agent.state import AgentState
from agent.tools import execute_code, run_code
from agent.parser import (
    parse_agent_text, extract_stage_directive, extract_problem_statement,
    extract_stage_findings, extract_analysis_type, extract_hungry_verdict,
)
from agent.llm_utils import ainvoke_with_retry
from agent.common import (
    _get_llm, _apply_message_window, _sanitize_messages, _count_consecutive_errors,
    _build_stage_summary, _extract_stage_evidence, build_execution_context, display_stage,
    ERROR_RECOVERY_THRESHOLD, ERROR_ESCALATION_THRESHOLD, KERNEL_RESTART_THRESHOLD,
    MAX_HUNGRY_INTERVENTIONS, MAX_STAGE_RETRIES, DEBATE_STAGES,
)
from agent.routing import STAGES, get_next_stage
from agent.prompts import get_prompt, get_general_prompt, BASE_INSTRUCTIONS, QUIRKY_PERSONA
from agent.prompts.hungry import HUNGRY_AGENT_PROMPT
from agent.hitl import stage_gate_node

# ── Cross-module: config, session state, DB, sanitizers ────────────
from config import settings
from utils.session_manager import get_session
from db.database import update_session_stage
from guardrails.prompt_sanitizer import (
    sanitize_dataset_info, sanitize_problem_statement,
)

logger = logging.getLogger(__name__)

# The single tool every agent shares. Session is resolved from RunnableConfig.
TOOLS = [execute_code]

# Stages that go through the (LLM-backed) Hungry Agent review
HUNGRY_REVIEW_STAGES = {"preprocessing", "eda", "feature_engineering", "modeling", "debate", "evaluation"}

# Which node re-runs a stage on an INTERVENE verdict or an honesty-guardrail
# retry. Modeling/debate rewind to the head of the debate chain so the whole
# train→debate sequence repeats. Preprocessing/eda are only redone by the
# guardrail (they're not Hungry-reviewed), so they're included here too.
_HUNGRY_REDO_NODE = {
    "preprocessing": "preprocessing",
    "eda": "eda",
    "feature_engineering": "feature_engineering",
    "evaluation": "evaluation",
    "modeling": "modeling_a",
    "debate": "modeling_a",
}

# Backward-navigation targets the orchestrator may pick after evaluation, and how
# many evaluation passes are allowed before the pipeline is forced to complete.
_REVISIT_STAGES = {"feature_engineering", "modeling"}
MAX_EVAL_ATTEMPTS = 2

# Non-modeling pipeline stage nodes (modeling is expanded into modeling_a/b/debate)
NONMODELING_STAGES = [s for s in STAGES if s != "modeling"]


# ─────────────────────── Custom stream helper ───────────────────────

def _emit(payload: dict):
    """Best-effort push onto the LangGraph custom stream channel.

    No-ops if not running inside a streaming context (e.g. the sync HTTP
    fallback), so nodes can call it unconditionally.
    """
    try:
        writer = get_stream_writer()
        if writer:
            writer(payload)
    except Exception:
        pass


# ─────────────────────── Dynamic model + prompts ───────────────────────

def _dynamic_model(state: AgentState, runtime=None):
    """Resolve the LLM fresh each call so live settings changes take effect.

    Returns the model with `TOOLS` BOUND. This is required: `create_react_agent`
    only binds tools for *static* models — for a dynamic (callable) model it uses
    the returned model as-is (LangGraph 1.x, chat_agent_executor). Without binding
    here, providers that only emit tool calls when `tools` is in the request
    (OpenAI, Anthropic) never receive the schema and just narrate "I'll run the
    code" instead of calling `execute_code`. (Ollama/harmony models happen to emit
    tool-call-shaped text regardless, which masked this.)

    Accepts an optional second positional arg for cross-version compatibility
    with LangGraph's dynamic-model callable signature.
    """
    return _get_llm().bind_tools(TOOLS)


def _build_system_prompt(stage_name: str, state: AgentState) -> str:
    """Assemble the dynamic system prompt for a stage/general agent."""
    if stage_name == "general":
        sys_content = get_general_prompt() + BASE_INSTRUCTIONS
    else:
        sys_content = get_prompt(stage_name) + BASE_INSTRUCTIONS

    if settings.persona == "quirky":
        sys_content += QUIRKY_PERSONA

    problem_stmt = state.get("problem_statement")
    if problem_stmt and stage_name != "general":
        sys_content += f"\n\n## Problem Statement\n{sanitize_problem_statement(problem_stmt)}"

    dataset_info_val = state.get("dataset_info", "")
    if dataset_info_val:
        sys_content += f"\n\n## Current Dataset Info\n{sanitize_dataset_info(dataset_info_val)}"

    # Findings from prior stages + the live kernel-variable mirror are assembled
    # once by build_execution_context — the single owner of logical state, which
    # sanitizes findings before injection (avoids a duplicate, unsanitized copy).
    session = get_session(state.get("session_id", ""))
    ctx = build_execution_context(state, session)
    if ctx:
        sys_content += f"\n\n## Current Execution State\n{ctx}"

    # Recovery notice (2+ consecutive errors, below escalation threshold)
    consecutive, summaries, _ = _count_consecutive_errors(state.get("messages") or [])
    if ERROR_RECOVERY_THRESHOLD <= consecutive < ERROR_ESCALATION_THRESHOLD:
        sys_content += (
            f"\n\nIMPORTANT: You have encountered {consecutive} consecutive errors. "
            "Recent errors:\n" + "\n".join(f"- {s}" for s in summaries[-3:])
            + "\n\nYou MUST try a fundamentally DIFFERENT approach. "
            "Do NOT repeat code that already failed. "
            "If recovery is not possible, explain what is blocking you."
        )

    return sys_content


def _make_prompt_fn(stage_name: str):
    """Build the `prompt` callable create_react_agent invokes each model step."""
    def prompt_fn(state: AgentState):
        sys_content = _build_system_prompt(stage_name, state)
        history = _apply_message_window(state.get("messages") or [])
        history = _sanitize_messages(history)
        return [SystemMessage(content=sys_content)] + history
    return prompt_fn


def make_stage_agent(stage_name: str):
    """Create a react agent (LLM + execute_code loop) for a pipeline stage."""
    return create_react_agent(
        model=_dynamic_model,
        tools=TOOLS,
        prompt=_make_prompt_fn(stage_name),
        state_schema=AgentState,
        name=stage_name,
    )


# ─────────────────────── Routing / control nodes ───────────────────────

def entry_router(state: AgentState) -> str:
    """Zero-cost entry router: general conversation vs. resuming a pipeline.

    A new turn on an active pipeline re-dispatches the current stage (so the
    user's message reaches the running stage agent). The orchestrator is only
    ever entered post-stage, from the HITL gate — never from here.
    """
    stage = state.get("current_stage", "idle")
    if stage in STAGES or stage in DEBATE_STAGES:
        return "dispatch"
    return "general"


def route_general(state: AgentState) -> str:
    """After the general agent: trigger the pipeline or finish."""
    messages = state.get("messages") or []
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = msg.content if isinstance(msg.content, str) else ""
            if isinstance(msg.content, list):
                text = "".join(
                    b["text"] for b in msg.content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            parsed = parse_agent_text(text)
            stage = extract_stage_directive(parsed)
            if stage and stage in STAGES:
                return "start_pipeline"
            return "end"
    return "end"


def start_pipeline_node(state: AgentState) -> dict:
    """Transition general → pipeline: capture problem statement + first stage."""
    messages = state.get("messages") or []
    result = {"current_stage": "preprocessing", "stage_history": ["preprocessing"]}

    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = msg.content if isinstance(msg.content, str) else ""
            if isinstance(msg.content, list):
                text = "".join(
                    b["text"] for b in msg.content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            parsed = parse_agent_text(text)

            # Logical state is returned in `result` (committed to the checkpointer)
            # and projected onto the ChatSession once, at end of turn, by
            # driver._sync_session_from_state. Nodes must NOT write it onto the
            # session directly — a mid-turn write diverges from the checkpointer
            # if the turn is cancelled or replayed.
            problem_stmt = extract_problem_statement(parsed)
            if problem_stmt:
                result["problem_statement"] = problem_stmt

            analysis_type = extract_analysis_type(parsed)
            if analysis_type:
                result["analysis_type"] = analysis_type

            stage = extract_stage_directive(parsed)
            if stage and stage in STAGES:
                result["current_stage"] = stage
                result["stage_history"] = [stage]
            break

    _emit({"kind": "stage_update", "stage": result["current_stage"], "progress": 0.0})
    return result


async def _evaluation_decision(state: AgentState, session) -> dict:
    """The one genuine judgment call: after evaluation, finish or revisit?

    Returns {"action": "complete"|"revisit", "target_stage": str, "reason": str}.
    Bounded by MAX_EVAL_ATTEMPTS and defaults to 'complete' on any failure, so
    the pipeline always terminates.
    """
    stage_history = state.get("stage_history") or []
    if stage_history.count("evaluation") >= MAX_EVAL_ATTEMPTS:
        logger.info("Evaluation revisit budget exhausted — completing.")
        return {"action": "complete", "target_stage": "", "reason": "Revisit budget exhausted."}

    from agent.prompts.orchestrator import EVAL_DECISION_PROMPT
    from agent.schemas_llm import EvaluationDecision

    sys_content = EVAL_DECISION_PROMPT
    problem_stmt = state.get("problem_statement")
    if problem_stmt:
        sys_content += f"\n\n## Problem Statement\n{sanitize_problem_statement(problem_stmt)}"
    ctx = build_execution_context(state, session)
    if ctx:
        sys_content += f"\n\n## Execution State\n{ctx}"

    recent = _sanitize_messages((state.get("messages") or [])[-8:])
    messages = [SystemMessage(content=sys_content)] + recent + [HumanMessage(content=(
        "Evaluation is complete. Decide: finish now, or revisit 'feature_engineering' or "
        "'modeling' to improve the model? Prefer finishing unless the metrics are clearly weak."
    ))]

    try:
        result = await _get_llm().with_structured_output(EvaluationDecision).ainvoke(messages)
        data = result.model_dump() if hasattr(result, "model_dump") else dict(result)
        action = str(data.get("action", "complete")).lower().strip()
        target = str(data.get("target_stage", "")).lower().strip()
        reason = str(data.get("reason", "")).strip()
        if action == "revisit" and target in _REVISIT_STAGES:
            return {"action": "revisit", "target_stage": target, "reason": reason}
        return {"action": "complete", "target_stage": "", "reason": reason}
    except Exception as e:
        logger.warning("Evaluation decision failed, completing: %s", e)
        return {"action": "complete", "target_stage": "", "reason": ""}


async def orchestrator_node(state: AgentState):
    """Post-stage router — entered only after a stage completes (from the gate).

    The forward path is DETERMINISTIC (STAGES order via get_next_stage); no LLM
    is consulted to advance. The LLM is used at exactly one point: after
    evaluation, to decide finish-vs-revisit (`_evaluation_decision`). Marks the
    just-finished stage complete in checkpointed logical state and returns
    Command(goto=dispatch|END, update=...).
    """
    session_id = state.get("session_id", "")
    current = state.get("current_stage", "idle")
    session = get_session(session_id)

    # Safety: never re-enter a completed pipeline.
    if (session and session.current_stage == "complete") or current == "complete":
        return Command(goto=END, update={"current_stage": "complete"})

    logical = display_stage(current)  # debate/modeling_* → "modeling"
    stage_history = state.get("stage_history") or []

    # Mark the just-finished stage complete (+ summary) in checkpointed state.
    completed = list(state.get("completed_stages") or [])
    summaries_update: dict = {}
    if logical in STAGES:
        if logical not in completed:
            completed.append(logical)
        summaries_update[logical] = _build_stage_summary(state.get("messages") or [], logical)

    # ── Decide the next stage ──
    reason = ""
    if logical == "evaluation":
        decision = await _evaluation_decision(state, session)
        if decision["action"] == "revisit":
            new_stage = decision["target_stage"]
            reason = decision["reason"]
        else:
            new_stage = "complete"
    elif logical in STAGES:
        new_stage = get_next_stage(logical)  # deterministic forward step
    else:
        new_stage = "preprocessing"  # defensive: unknown/idle

    # ── Completion ──
    if new_stage == "complete":
        return Command(goto=END, update={
            "current_stage": "complete",
            "stage_history": stage_history,
            "completed_stages": completed,
            "stage_summaries": summaries_update,
        })

    # ── Route to the next (or revisited) stage ──
    update: dict = {
        "current_stage": new_stage,
        "stage_history": list(stage_history) + ([new_stage] if new_stage in STAGES else []),
        "completed_stages": completed,
        "stage_summaries": summaries_update,
    }

    # Backward navigation: uncomplete rewound stages + tell the target agent why.
    if new_stage in STAGES and logical in STAGES and STAGES.index(new_stage) < STAGES.index(logical):
        rewound = STAGES[STAGES.index(new_stage):]
        update["completed_stages"] = [s for s in completed if s not in rewound]
        logger.info("Backward navigation: %s → %s (revisit; uncompleted %s)", logical, new_stage, rewound)
        note = f"[PIPELINE REVISIT — {new_stage}] Evaluation warrants another pass. {reason}".strip()
        update["messages"] = [HumanMessage(content=note)]
        _emit({"kind": "text",
               "content": f"🔁 Revisiting **{new_stage}** to improve results.",
               "stage": new_stage})

    if new_stage in STAGES:
        _emit({"kind": "stage_update", "stage": new_stage,
               "progress": STAGES.index(new_stage) / len(STAGES)})
        update_session_stage(session_id, new_stage)

    return Command(goto="dispatch", update=update)


def dispatch_node(state: AgentState) -> dict:
    """Pass-through node; records where this stage's messages begin so the
    honesty guardrail can tell whether the stage actually ran any code."""
    return {"stage_entry_len": len(state.get("messages") or [])}


def dispatch_router(state: AgentState) -> str:
    """Guard + route: hard-stop → 'halt', else the stage's agent node."""
    stage = state.get("current_stage", "preprocessing")
    consecutive, summaries, kernel_restarts = _count_consecutive_errors(state.get("messages") or [])

    if (any("KERNEL_FATAL" in s for s in summaries)
            or kernel_restarts >= KERNEL_RESTART_THRESHOLD
            or consecutive >= ERROR_ESCALATION_THRESHOLD):
        return "halt"

    if stage == "modeling":
        return "modeling_a"  # start the debate chain
    if stage in STAGES:
        return stage
    return "halt"


def halt_node(state: AgentState) -> dict:
    """Emit a graceful stop message when a hard-stop condition is detected."""
    stage = state.get("current_stage", "")
    consecutive, summaries, kernel_restarts = _count_consecutive_errors(state.get("messages") or [])

    # Honesty guardrail exhausted: a stage kept producing no runnable code. This
    # is distinct from code errors (consecutive == 0 — nothing actually ran).
    if consecutive == 0 and state.get("hungry_verdict") == "NOOP_HALT":
        disp = display_stage(stage)
        text = (
            f"<thinking>The {disp} stage repeatedly produced no executed code, so no real "
            f"work was done. Not claiming completion.</thinking>\n"
            f"I couldn't complete **{disp}** — across {MAX_STAGE_RETRIES + 1} attempts the model "
            f"returned no runnable code, so nothing was actually computed. I won't pretend the "
            f"stage succeeded. This is usually a local-model reliability issue — please try again, "
            f"or switch to a more reliable model in Settings."
        )
        return {"messages": [AIMessage(content=text)], "current_stage": stage}

    if any("KERNEL_FATAL" in s for s in summaries):
        text = (
            "<thinking>The code execution engine has crashed fatally and cannot be "
            "recovered by retrying.</thinking>\n"
            "The code execution engine has encountered a fatal error and cannot continue. "
            "Please start a new session."
        )
    elif kernel_restarts >= KERNEL_RESTART_THRESHOLD:
        text = (
            f"<thinking>The kernel has restarted {kernel_restarts} times consecutively. "
            "This indicates a system-level issue, not a code problem.</thinking>\n"
            f"The code execution engine is unstable and has restarted {kernel_restarts} times. "
            "Let me reassess the approach and try simpler operations."
        )
    else:
        text = (
            f"<thinking>I have encountered {consecutive} consecutive errors and cannot "
            f"proceed with the current approach. Recent errors: "
            f"{'; '.join(summaries[-3:])}</thinking>\n"
            "I'm unable to complete this step due to repeated errors. Let me reassess the approach."
        )
    return {"messages": [AIMessage(content=text)], "current_stage": stage}


def _stage_produced_no_code(stage_msgs: list) -> bool:
    """True if the stage ran NO real code — i.e. every execute_code attempt was
    an empty-code call ("No Python code received") or there were none at all.

    A stage whose code ran but errored is NOT a no-op (that's handled by the
    error-escalation path); this targets the model silently doing nothing.
    """
    for m in stage_msgs:
        if isinstance(m, ToolMessage):
            content = m.content if isinstance(m.content, str) else str(m.content)
            if "No Python code received" not in content:
                return False  # a real execution attempt happened
    return True


def _extract_latest_findings(messages: list) -> str:
    """Return the most recent <stage_findings> emitted within the current
    stage's message span (stops at the orchestrator's routing message or a
    user turn — the stage boundary)."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = msg.content if isinstance(msg.content, str) else ""
            if isinstance(msg.content, list):
                text = "".join(
                    b["text"] for b in msg.content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            findings = extract_stage_findings(parse_agent_text(text))
            if findings:
                return findings
            if "<stage>" in text:
                return ""  # hit the orchestrator's routing message — stage boundary
        elif isinstance(msg, HumanMessage):
            return ""
    return ""


def _handle_noop_stage(current_stage: str, stage_key: str, raw_messages: list,
                       findings_update: dict) -> dict:
    """A stage ran no real code. Retry it (bounded) with an honest nudge, or
    signal an honest halt if the retry budget is spent — never claim it worked.
    """
    retries = sum(
        1 for m in raw_messages
        if isinstance(m, (AIMessage, HumanMessage))
        and isinstance(m.content, str)
        and f"[STAGE RETRY — {stage_key}]" in m.content
    )
    if retries < MAX_STAGE_RETRIES and _HUNGRY_REDO_NODE.get(current_stage):
        note = (
            f"[STAGE RETRY — {stage_key}] The previous attempt produced NO executed code and no "
            f"results. You MUST call the execute_code tool with real Python in the `code` argument "
            f"to actually perform the {stage_key} work. Do not describe results you have not computed."
        )
        _emit({"kind": "text",
               "content": f"⚠️ {stage_key} produced no executed code — retrying.",
               "stage": stage_key})
        redo_stage = "modeling" if current_stage in ("modeling", "debate") else current_stage
        return {"messages": [HumanMessage(content=note)], "hungry_verdict": "NOOP_REDO",
                "current_stage": redo_stage, **findings_update}
    # Budget spent — halt honestly (halt_node emits the user-facing message).
    return {"hungry_verdict": "NOOP_HALT", **findings_update}


async def hungry_review_node(state: AgentState) -> dict:
    """Capture the stage's findings into checkpointed state, enforce the honesty
    guardrail (a stage that ran no code must not claim success), and — for
    reviewed stages — run the Hungry Agent, sending the stage back for one round
    of rework on an INTERVENE verdict.

    Findings capture runs for EVERY stage (this node sits on every stage's
    outbound edge), which is why logical findings live here rather than in the
    streaming driver. The verdict is written to `hungry_verdict`;
    `hungry_router` reads it. Interventions per logical stage are capped at
    MAX_HUNGRY_INTERVENTIONS to prevent a hungry_review ⇄ stage loop; on cap or
    any failure we fail open (PROCEED).
    """
    current_stage = state.get("current_stage", "")
    raw_messages = state.get("messages") or []
    session = get_session(state.get("session_id", ""))

    # Capture this stage's structured findings into checkpointed state. The
    # merge reducer keys them by logical stage; carried on every return below.
    stage_key = display_stage(current_stage)
    latest_findings = _extract_latest_findings(raw_messages)
    findings_update = {"stage_findings": {stage_key: latest_findings}} if latest_findings else {}

    # ── Honesty guardrail: did this stage actually run any code? ──
    entry = state.get("stage_entry_len", 0)
    if _stage_produced_no_code(raw_messages[entry:]):
        return _handle_noop_stage(current_stage, stage_key, raw_messages, findings_update)

    if current_stage not in HUNGRY_REVIEW_STAGES:
        return {"hungry_verdict": "PROCEED", **findings_update}

    # All findings for cross-referencing = prior (state) + this stage's fresh capture.
    all_findings = dict(state.get("stage_findings") or {})
    if latest_findings:
        all_findings[stage_key] = latest_findings

    exec_context = build_execution_context(state, session)
    evidence = _extract_stage_evidence(raw_messages, current_stage, exec_context)

    if all_findings:
        evidence += "\n\n## All Stage Findings (Cross-Reference These)\n"
        for stage, findings in all_findings.items():
            evidence += f"\n### {stage.upper()}\n{findings}\n"
        evidence += (
            "\nUSE THESE to catch missed opportunities. For example:\n"
            "- If EDA found `recommended_interactions` but Feature Engineering didn't create them → INTERVENE\n"
            "- If EDA found `features_to_drop` but they're still in the model → INTERVENE\n"
            "- If Modeling's `improvement_over_baseline` is tiny → INTERVENE\n"
        )

    sys_content = HUNGRY_AGENT_PROMPT
    problem_stmt = state.get("problem_statement")
    if problem_stmt:
        sys_content += f"\n\n## Problem Statement\n{sanitize_problem_statement(problem_stmt)}"
    sys_content += f"\n\n{evidence}"

    recent = _sanitize_messages(raw_messages[-6:] if len(raw_messages) > 6 else raw_messages)
    review_messages = [SystemMessage(content=sys_content)] + recent

    try:
        response = await ainvoke_with_retry(_get_llm(), review_messages)
        review_text = response.content if isinstance(response.content, str) else ""
        if isinstance(response.content, list):
            review_text = "".join(
                b["text"] for b in response.content
                if isinstance(b, dict) and b.get("type") == "text"
            )
        # Reasoning models (e.g. gpt-oss) sometimes leave `content` empty and put
        # everything in the reasoning channel — fall back so the verdict isn't lost.
        if not review_text.strip():
            review_text = (response.additional_kwargs or {}).get("reasoning_content", "") or ""
    except Exception as e:
        logger.warning("Hungry agent review failed, skipping: %s", e)
        return {"hungry_verdict": "PROCEED", **findings_update}

    parsed = extract_hungry_verdict(review_text)
    verdict = (parsed.get("verdict") or "PROCEED").upper()
    review_body = (parsed.get("review") or review_text).strip()
    if not review_body:
        review_body = "Rework required." if verdict == "INTERVENE" else "No issues flagged — work is acceptable."

    # Surface the supervisor to the user on EVERY reviewed stage (not only on
    # INTERVENE), so it's visibly involved. Rendered as a decision card.
    _emit({
        "kind": "decision",
        "content": f"{'🔴' if verdict == 'INTERVENE' else '🟢'} **Hungry Agent — {stage_key}: {verdict}**\n\n{review_body}",
        "importance": "high" if verdict == "INTERVENE" else "normal",
        "stage": stage_key,
    })

    # Bound the redo loop: count prior interventions already injected for this
    # logical stage in the message history.
    intervention_tag = f"[HUNGRY INTERVENTION — {stage_key}]"
    already = sum(
        1 for m in raw_messages
        if isinstance(m, (AIMessage, HumanMessage))
        and isinstance(m.content, str)
        and intervention_tag in m.content
    )

    if verdict == "INTERVENE" and _HUNGRY_REDO_NODE.get(current_stage) and already < MAX_HUNGRY_INTERVENTIONS:
        note = (
            f"{intervention_tag} The accuracy reviewer rejected this stage and is "
            f"sending it back for rework. Address every point below before continuing:\n"
            f"{review_body}"
        )
        _emit({"kind": "text",
               "content": f"🔴 Quality gate: the Hungry Agent is sending **{stage_key}** back for rework.",
               "stage": stage_key})
        redo_stage = "modeling" if current_stage in ("modeling", "debate") else current_stage
        return {
            "messages": [HumanMessage(content=note)],
            "hungry_verdict": "INTERVENE",
            "current_stage": redo_stage,
            **findings_update,
        }

    # PROCEED (or cap reached): keep the review in history as internal context.
    tagged = f"[HUNGRY AGENT REVIEW — {current_stage}]\n{review_text}"
    return {"messages": [AIMessage(content=tagged)], "hungry_verdict": "PROCEED", **findings_update}


def hungry_router(state: AgentState) -> str:
    """Route after the Hungry review / honesty guardrail.

    NOOP_HALT → halt honestly; INTERVENE or NOOP_REDO → redo the stage; else the
    HITL gate.
    """
    verdict = state.get("hungry_verdict")
    if verdict == "NOOP_HALT":
        return "halt"
    if verdict in ("INTERVENE", "NOOP_REDO"):
        target = _HUNGRY_REDO_NODE.get(state.get("current_stage", ""))
        if target:
            return target
    return "stage_gate"


def gate_router(state: AgentState) -> str:
    """After the HITL gate: advance via the orchestrator on approve; on
    modify/reject re-dispatch the current stage so the user's steer is applied."""
    if state.get("gate_action") in ("modify", "reject"):
        return "dispatch"
    return "orchestrator"


# ─────────────────────── Debate node ───────────────────────

async def debate_node(state: AgentState) -> dict:
    """Multi-round debate between Agent A and Agent B, then a judge verdict.

    Kept as one async node rather than a fan-out subgraph on purpose: the two
    modelers and every code step share ONE Jupyter kernel per session, so kernel
    work must be serialized — parallelism would race on kernel globals. The
    argument rounds are a conversation and are inherently sequential too. Every
    blocking `run_code` call is offloaded with `asyncio.to_thread` so the debate
    never stalls other sessions' event-loop work. Any failure returns a graceful
    summary (a partial debate is useless).
    """
    session_id = state.get("session_id", "")
    try:
        return await _debate_inner(state, session_id)
    except Exception as e:
        logger.exception("Debate node failed")
        msg = (
            "The model debate encountered an error and could not complete. "
            f"Error: {str(e)[:200]}. The models trained earlier are still available. "
            "Moving to evaluation with the best available model."
        )
        _emit({"kind": "text", "content": msg, "stage": "debate"})
        return {"messages": [AIMessage(content=msg)], "current_stage": "debate"}


def _parse_model_count(text: str) -> int | None:
    """Pull the MODEL_COUNT sentinel out of the preflight output."""
    for line in text.splitlines():
        if line.startswith("MODEL_COUNT:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                return None
    return None


async def _judge_verdict(llm, system: str, transcript: str) -> dict:
    """Decide the debate winner as structured data (no regex over generated code).

    Primary path uses `with_structured_output`; on any provider that can't honor
    it (e.g. a flaky local model), fall back to a plain-text call with a simple
    heuristic so the debate always resolves.
    """
    from agent.schemas_llm import DebateVerdict

    messages = [
        SystemMessage(content=system),
        HumanMessage(content=(
            f"Here is the full debate:\n\n{transcript}\n\n"
            "Declare the winner based on the test-set metrics and the arguments made."
        )),
    ]

    try:
        result = await llm.with_structured_output(DebateVerdict).ainvoke(messages)
        data = result.model_dump() if hasattr(result, "model_dump") else dict(result)
        if data.get("winner_team") and data.get("model_name"):
            return {
                "winner_team": str(data["winner_team"]),
                "model_name": str(data["model_name"]),
                "reasoning": (str(data.get("reasoning") or "").strip()
                              or "The judge selected the strongest model."),
            }
    except Exception as e:
        logger.warning("Structured judge verdict failed, falling back to text: %s", e)

    resp = await ainvoke_with_retry(llm, messages)
    text = resp.content if isinstance(resp.content, str) else ""
    if isinstance(resp.content, list):
        text = "".join(b["text"] for b in resp.content
                       if isinstance(b, dict) and b.get("type") == "text")
    low = text.lower()
    team = "B" if (("team b" in low or "agent b" in low)
                   and any(k in low for k in ("win", "winner", "pick"))) else "A"
    return {
        "winner_team": team,
        "model_name": "",
        "reasoning": text.strip()[:1000] or "The judge selected the strongest model.",
    }


async def _debate_inner(state: AgentState, session_id: str) -> dict:
    from agent.prompts.debate import DEBATE_A_SYSTEM, DEBATE_B_SYSTEM, JUDGE_SYSTEM
    from agent.debate import EVAL_CODE_TEMPLATE, VIZ_CODE_TEMPLATE, DEBATE_READINESS_CHECK

    llm = _get_llm()

    # ── Preflight: debate is meaningful only with trained models + a test set. ──
    ready_out, _ = await asyncio.to_thread(run_code, session_id, DEBATE_READINESS_CHECK)
    if "DEBATE_READY" not in ready_out:
        msg = (
            "Skipping the model debate — the kernel has no trained models with a held-out "
            "test set (expected a `models` dict plus `X_test`/`y_test`). Moving on to evaluation."
        )
        _emit({"kind": "text", "content": msg, "stage": "debate"})
        return {"messages": [AIMessage(content=msg)], "current_stage": "debate"}
    n_models = _parse_model_count(ready_out)

    # ── Step 1: evaluate all models on the test set ──
    eval_output, eval_rich = await asyncio.to_thread(run_code, session_id, EVAL_CODE_TEMPLATE)
    _emit({"kind": "code", "code": EVAL_CODE_TEMPLATE.strip(), "result": eval_rich,
           "description": "Evaluating all models on test set", "stage": "debate"})

    # ── Step 2: scoreboard visualization ──
    _, viz_rich = await asyncio.to_thread(run_code, session_id, VIZ_CODE_TEMPLATE)
    _emit({"kind": "code", "code": VIZ_CODE_TEMPLATE.strip(), "result": viz_rich,
           "description": "Creating debate scoreboard visualization", "stage": "debate"})

    scoreboard_context = f"\n\n## Test Set Results\n{eval_output}\n"
    transcript = []

    # ── Round 1: Agent A opens ──
    a1 = await ainvoke_with_retry(llm, [
        SystemMessage(content=DEBATE_A_SYSTEM + scoreboard_context),
        HumanMessage(content=(
            "The scoreboard is in front of you. Present your BEST model, state its key "
            "metrics, and challenge Agent B — why should we pick a tree-based model over "
            "their linear approach?"
        )),
    ])
    a1_text = a1.content if isinstance(a1.content, str) else str(a1.content)
    transcript.append(f"**Agent A:** {a1_text}")
    _emit({"kind": "debate_turn", "agent": "a", "content": a1_text, "round": 1,
           "round_title": "Agent A Opens", "stage": "debate"})

    # ── Round 2: Agent B responds ──
    b2 = await ainvoke_with_retry(llm, [
        SystemMessage(content=DEBATE_B_SYSTEM + scoreboard_context),
        HumanMessage(content=(
            f"Agent A just said:\n\n{a1_text}\n\nDefend your best model. Counter their "
            "argument. Where does YOUR model win — interpretability? Speed? Generalization? "
            "Hit them with specific numbers."
        )),
    ])
    b2_text = b2.content if isinstance(b2.content, str) else str(b2.content)
    transcript.append(f"**Agent B:** {b2_text}")
    _emit({"kind": "debate_turn", "agent": "b", "content": b2_text, "round": 2,
           "round_title": "Agent B Responds", "stage": "debate"})

    # ── Round 3: Agent A final ──
    a3 = await ainvoke_with_retry(llm, [
        SystemMessage(content=DEBATE_A_SYSTEM + scoreboard_context),
        HumanMessage(content=(
            f"The debate so far:\n\nYou said: {a1_text}\n\nAgent B responded: {b2_text}\n\n"
            "This is your FINAL response. Either concede that Agent B has a point and agree "
            "on the best model, OR make your strongest final case. Be honest — if their model "
            "is genuinely close or better on key metrics, say so."
        )),
    ])
    a3_text = a3.content if isinstance(a3.content, str) else str(a3.content)
    transcript.append(f"**Agent A (final):** {a3_text}")
    _emit({"kind": "debate_turn", "agent": "a", "content": a3_text, "round": 3,
           "round_title": "Agent A's Final Word", "stage": "debate"})

    # ── Step 4: structured judge verdict ──
    full_transcript = "\n\n".join(transcript)
    verdict = await _judge_verdict(llm, JUDGE_SYSTEM + scoreboard_context, full_transcript)
    team_letter = "B" if verdict["winner_team"].strip().upper().startswith("B") else "A"
    winner_name = "b" if team_letter == "B" else "a"
    winner_team = f"Agent {team_letter}"
    model_name = verdict["model_name"]
    reasoning = verdict["reasoning"]

    # ── Step 5: deterministically store the winner in the kernel ──
    # No reliance on LLM-written code; if the named model isn't a real key we
    # fall back to the top scorer on the scoreboard.
    store_code = (
        "# === DEBATE: Store Winner ===\n"
        f"debate_winner = {{'model_name': {model_name!r}, 'team': {team_letter!r}, "
        f"'reasoning': {reasoning!r}}}\n"
        f"if {model_name!r} in models:\n"
        f"    best_model_name = {model_name!r}\n"
        "else:\n"
        "    _k = 'f1' if debate_is_classification else 'r2'\n"
        "    best_model_name = max(debate_scoreboard, key=lambda m: debate_scoreboard[m].get(_k, 0)\n"
        "                          if isinstance(debate_scoreboard[m].get(_k), (int, float)) else 0)\n"
        "best_model = models[best_model_name]\n"
        "print('Debate winner stored:', best_model_name, '(Team', debate_winner['team'] + ')')\n"
    )
    _, store_rich = await asyncio.to_thread(run_code, session_id, store_code)
    _emit({"kind": "code", "code": store_code, "result": store_rich,
           "description": "Storing debate winner", "stage": "debate"})

    _emit({"kind": "debate_turn", "agent": "judge", "content": reasoning,
           "round": 0, "round_title": "The Judge's Verdict", "stage": "debate"})
    _emit({"kind": "debate_verdict", "winner": winner_name, "winner_team": winner_team,
           "model_name": model_name, "reasoning": reasoning, "stage": "debate"})

    # Emit a findings block so hungry_review captures debate findings into state.
    findings_lines = [f"debate_winner: {model_name or 'top-scoring model'} (Team {team_letter})"]
    if n_models:
        findings_lines.append(f"total_models_compared: {n_models}")
    findings_lines.append(f"reasoning: {reasoning}")
    findings_block = "<stage_findings>\n" + "\n".join(findings_lines) + "\n</stage_findings>"

    debate_summary = (
        f"## 🥊 Multi-Model Debate\n\n{full_transcript}\n\n"
        f"## ⚖️ Judge's Verdict\n{reasoning}\n\n{findings_block}"
    )
    return {"messages": [AIMessage(content=debate_summary)], "current_stage": "debate"}


# ─────────────────────── Graph construction ───────────────────────

def build_builder() -> StateGraph:
    """Assemble the graph topology (compiled later with a checkpointer)."""
    builder = StateGraph(AgentState)

    # Agents
    builder.add_node("general", make_stage_agent("general"))
    builder.add_node("start_pipeline", start_pipeline_node)
    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("dispatch", dispatch_node)
    builder.add_node("halt", halt_node)
    builder.add_node("hungry_review", hungry_review_node)
    builder.add_node("stage_gate", stage_gate_node)

    for stage_name in NONMODELING_STAGES:
        builder.add_node(stage_name, make_stage_agent(stage_name))

    # Modeling debate chain: modeling_a → modeling_b → debate
    builder.add_node("modeling_a", make_stage_agent("modeling_a"))
    builder.add_node("modeling_b", make_stage_agent("modeling_b"))
    builder.add_node("debate", debate_node)

    # Entry: general chat, or resume an active pipeline by re-dispatching.
    builder.add_conditional_edges(START, entry_router,
                                  {"general": "general", "dispatch": "dispatch"})

    # General → pipeline trigger / end
    builder.add_conditional_edges("general", route_general,
                                  {"start_pipeline": "start_pipeline", "end": END})
    # First stage is dispatched deterministically — no LLM routing to start.
    builder.add_edge("start_pipeline", "dispatch")

    # orchestrator returns Command(goto=...) → "dispatch" or END (no static edges)

    # Dispatch guard → stage agents / halt
    dispatch_targets = {s: s for s in NONMODELING_STAGES}
    dispatch_targets["modeling_a"] = "modeling_a"
    dispatch_targets["halt"] = "halt"
    builder.add_conditional_edges("dispatch", dispatch_router, dispatch_targets)

    # Stage agents → hungry review
    for stage_name in NONMODELING_STAGES:
        builder.add_edge(stage_name, "hungry_review")

    # Debate chain
    builder.add_edge("modeling_a", "modeling_b")
    builder.add_edge("modeling_b", "debate")
    builder.add_edge("debate", "hungry_review")

    # Terminal / loop-back. On an INTERVENE verdict hungry_review routes back to
    # the stage for rework; otherwise it flows through the optional HITL gate to
    # the orchestrator.
    builder.add_edge("halt", END)
    builder.add_conditional_edges("hungry_review", hungry_router, {
        "preprocessing": "preprocessing",
        "eda": "eda",
        "feature_engineering": "feature_engineering",
        "evaluation": "evaluation",
        "modeling_a": "modeling_a",
        "stage_gate": "stage_gate",
        "halt": "halt",
    })
    # HITL gate: approve → orchestrator (advance); modify/reject → re-dispatch.
    builder.add_conditional_edges("stage_gate", gate_router, {
        "orchestrator": "orchestrator",
        "dispatch": "dispatch",
    })

    return builder


# ─────────────────────── Compiled graph lifecycle ───────────────────────

_compiled_graph = None
_checkpointer = None
_checkpointer_conn = None


async def compile_graph():
    """Create the AsyncSqliteSaver checkpointer and compile the graph once."""
    global _compiled_graph, _checkpointer, _checkpointer_conn
    if _compiled_graph is not None:
        return _compiled_graph

    import os
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "agentml_graph.db")
    _checkpointer_conn = await aiosqlite.connect(db_path)
    _checkpointer = AsyncSqliteSaver(_checkpointer_conn)
    await _checkpointer.setup()

    _compiled_graph = build_builder().compile(checkpointer=_checkpointer)
    logger.info("LangGraph pipeline compiled with SQLite checkpointer at %s", db_path)
    return _compiled_graph


def get_graph():
    """Return the app-wide compiled graph (raises if startup didn't compile)."""
    if _compiled_graph is None:
        raise RuntimeError("Graph not compiled — call compile_graph() during startup")
    return _compiled_graph


async def delete_thread(session_id: str):
    """Best-effort deletion of a session's checkpointed thread state."""
    if _checkpointer is None:
        return
    try:
        await _checkpointer.adelete_thread(session_id)
    except Exception as e:
        logger.warning("Failed to delete checkpoint thread %s: %s", session_id, e)


async def shutdown_checkpointer():
    """Close the checkpointer connection on server shutdown."""
    global _checkpointer_conn
    if _checkpointer_conn is not None:
        try:
            await _checkpointer_conn.close()
        except Exception:
            pass
        _checkpointer_conn = None
