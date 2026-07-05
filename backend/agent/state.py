"""LangGraph agent state — the dict passed through every graph node.

Every node receives the current state, returns a partial state dict, and
LangGraph merges the partial back in. The `messages` field uses the special
`add_messages` reducer so returning `{"messages": [new_msg]}` appends rather
than replaces.

State lifecycle:
- Owned by the LangGraph checkpointer (thread_id == session_id); persists
  across turns without being rebuilt from the session.
- Each turn, `driver.run_agent_streaming` injects only the new HumanMessage
  plus volatile session fields (dataset_info, current_stage, ...).
- `driver._sync_session_from_state` mirrors the final stage/problem back onto
  the in-memory `ChatSession` after the graph run.
"""

from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langgraph.managed import RemainingSteps


def _merge_str_dict(left: dict | None, right: dict | None) -> dict:
    """Reducer for per-stage maps: shallow-merge updates, right wins.

    Lets a node return only the key it changed (e.g. `{"eda": "..."}`) and have
    it merged into the accumulated dict rather than replacing the whole map.
    """
    return {**(left or {}), **(right or {})}


class AgentState(TypedDict):
    """State carried through the LangGraph agent graph."""

    # Full conversation history (LangChain BaseMessage objects).
    # Owned by the LangGraph checkpointer (thread_id = session_id); the
    # `add_messages` reducer appends rather than replaces, so each turn only
    # sends the new HumanMessage.
    messages: Annotated[list, add_messages]

    # Session metadata
    session_id: str

    # Dataset summary injected after CSV upload
    dataset_info: str

    # Current pipeline stage: idle | preprocessing | eda | feature_engineering | modeling | evaluation | complete
    current_stage: str

    # Problem formulation: target variable, task type, metric (set before pipeline starts)
    problem_statement: str

    # History of stage visits for backward navigation tracking
    stage_history: list

    # Analysis type: descriptive | diagnostic | predictive | prescriptive
    analysis_type: str

    # Latest Hungry Agent verdict for the just-reviewed stage: "PROCEED" |
    # "INTERVENE". Written by hungry_review_node, read by hungry_router to
    # decide whether to send the stage back for rework. Transient (overwritten
    # every review), so its checkpointed value between turns is not meaningful.
    hungry_verdict: str

    # ── Logical pipeline memory (checkpointer-owned) ──────────────────
    # Moved off the in-memory ExecutionLedger so it is checkpointed, rolls back
    # with backward navigation, and survives crashes. The *live-kernel variable
    # mirror* (ledger.artifacts) stays on the session because it tracks a live
    # external resource, not logical state.

    # Pipeline stages marked complete. Replace-on-write: the orchestrator
    # returns the full recomputed list (append on forward, prune on backward).
    completed_stages: list

    # Per-stage one-line execution summaries (stage → summary). Merge reducer.
    stage_summaries: Annotated[dict, _merge_str_dict]

    # Per-stage structured findings (stage → findings text) that downstream
    # agents build on. Captured in hungry_review_node. Merge reducer.
    stage_findings: Annotated[dict, _merge_str_dict]

    # Latest HITL gate outcome: "approve" | "modify" | "reject". Written by
    # stage_gate_node, read by gate_router to decide whether the orchestrator
    # advances (approve) or the current stage is re-dispatched (modify/reject).
    gate_action: str

    # Length of `messages` when the current stage was dispatched. Lets the
    # honesty guardrail count only THIS stage's executions (messages[entry:])
    # to detect a stage that completed without running any real code.
    stage_entry_len: int

    # Step budget managed by `create_react_agent` (prevents runaway tool loops).
    # Auto-injected by LangGraph; never set this manually in graph input.
    remaining_steps: RemainingSteps
