"""Human-in-the-Loop gates — pause the pipeline for user approval.

Idiomatic LangGraph HITL: a graph node calls `interrupt(payload)`, which
suspends the graph and persists its state via the checkpointer. The driver
(`agent/driver.py`) detects the pending interrupt, emits an `hitl_request`
over the WebSocket, blocks on `wait_for_hitl`, and resumes the graph with
`Command(resume=<response>)`. On resume the node re-executes and `interrupt()`
returns the response dict instead of pausing.

The gate node lives on the `hungry_review → orchestrator` edge and fires when
the just-completed stage has a defined gate below. It has no LLM call, so the
resume re-run is cheap. A "modify"/"reject" response is injected as a
HumanMessage so the orchestrator and the next stage agent adapt.

Set `settings.hitl_enabled = False` (or env AGENTML_HITL=0) to disable all
gates — the pipeline then runs autonomously as before.
"""

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from agent.common import display_stage
from config import settings

# Per-stage gates: keyed on the *completed* stage name.
HITL_GATES = {
    "preprocessing": {
        "question": "Data has been cleaned and prepared. Ready to explore the data with EDA?",
        "options": [
            {"value": "approve", "label": "Proceed with EDA"},
            {"value": "modify", "label": "Adjust the preprocessing approach"},
            {"value": "reject", "label": "Redo preprocessing differently"},
        ],
    },
    "eda": {
        "question": "EDA is complete. Would you like to proceed with feature engineering?",
        "options": [
            {"value": "approve", "label": "Proceed with feature engineering"},
            {"value": "modify", "label": "I have additional EDA requests"},
            {"value": "reject", "label": "Let me review the findings first"},
        ],
    },
    "feature_engineering": {
        "question": "Features are engineered and data is split. Ready to train models?",
        "options": [
            {"value": "approve", "label": "Start model training"},
            {"value": "modify", "label": "Adjust features before training"},
            {"value": "reject", "label": "Try different feature engineering"},
        ],
    },
    "modeling": {
        "question": "Models are trained and debated. Proceed to detailed evaluation?",
        "options": [
            {"value": "approve", "label": "Evaluate and compare models"},
            {"value": "modify", "label": "Train additional models first"},
            {"value": "reject", "label": "Try different algorithms"},
        ],
    },
}


def hitl_enabled() -> bool:
    """Whether per-stage HITL gates are active (default: off)."""
    return bool(getattr(settings, "hitl_enabled", False))


def stage_gate_node(state):
    """Graph node: pause for approval after a gated stage completes.

    Writes `gate_action` (approve|modify|reject) which `gate_router` reads to
    either advance (orchestrator) or re-dispatch the current stage. On
    "modify"/"reject" it also injects a HumanMessage carrying the user's
    instruction so the re-dispatched stage agent adapts. No gate / HITL disabled
    is treated as "approve".
    """
    if not hitl_enabled():
        return {"gate_action": "approve"}

    # Normalize debate/modeling_* → "modeling" so the modeling gate fires: after
    # the debate chain, current_stage is "debate", which has no gate of its own.
    stage = display_stage(state.get("current_stage", ""))
    gate = HITL_GATES.get(stage)
    if not gate:
        return {"gate_action": "approve"}

    # Pause here — the driver surfaces this payload as an hitl_request and
    # resumes with Command(resume=<response dict>).
    response = interrupt({
        "question": gate["question"],
        "options": gate["options"],
        "context": f"Stage completed: {stage}",
        "stage": stage,
    })

    if not isinstance(response, dict):
        return {"gate_action": "approve"}

    action = response.get("action", "approve")
    if action == "approve":
        return {"gate_action": "approve"}

    # Surface the user's steer to the agents as a user turn. Also normalize
    # current_stage to the logical stage so the re-dispatch routes correctly —
    # e.g. modeling redo runs from modeling_a rather than halting on "debate".
    text = response.get("text", "").strip()
    if action == "modify":
        note = f"[User feedback on {stage}] Please adjust: {text or 'revise this stage before continuing.'}"
    else:  # reject
        note = f"[User feedback on {stage}] Redo this stage differently: {text or 'the current approach is not acceptable.'}"
    return {"gate_action": action, "current_stage": stage, "messages": [HumanMessage(content=note)]}
