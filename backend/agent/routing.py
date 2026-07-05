"""Deterministic pipeline stage sequence.

The forward pipeline order (preprocessing → eda → feature_engineering →
modeling → evaluation) is DETERMINISTIC — no LLM is consulted to advance
through it. The one genuine LLM decision point (finish vs. revisit after
evaluation) lives in `pipeline._evaluation_decision`, using the
`EVAL_DECISION_PROMPT` text (`prompts/orchestrator.py`) and the
`EvaluationDecision` schema (`schemas_llm.py`).

Used by: agent/pipeline.py, agent/common.py, api/routes/ws.py
"""

# Forward pipeline order — preprocessing FIRST, then EDA on clean data.
STAGES = ["preprocessing", "eda", "feature_engineering", "modeling", "evaluation"]


def get_next_stage(current_stage: str) -> str:
    """Next stage in the deterministic forward path ('complete' after the last)."""
    if current_stage not in STAGES:
        return "preprocessing"
    idx = STAGES.index(current_stage)
    return STAGES[idx + 1] if idx + 1 < len(STAGES) else "complete"
