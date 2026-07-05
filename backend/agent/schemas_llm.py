"""Structured-output schemas for LLM decision points.

These Pydantic models are handed to ``llm.with_structured_output(...)`` so the
model returns validated JSON instead of free text. Kept separate from the
prompt text (which lives in `agent/prompts/`) so text and logic don't mix.

Used by: agent/pipeline.py (_evaluation_decision, _judge_verdict)
"""

from pydantic import BaseModel, Field


class EvaluationDecision(BaseModel):
    """Structured end-of-run decision — pairs with `EVAL_DECISION_PROMPT`."""

    action: str = Field(description="'complete' to finish, or 'revisit' to improve the model")
    target_stage: str = Field(
        default="",
        description="If revisiting, which stage: 'feature_engineering' or 'modeling'",
    )
    reason: str = Field(
        default="",
        description="One sentence citing the specific metric that drives the decision",
    )


class DebateVerdict(BaseModel):
    """Structured judge verdict — pairs with `JUDGE_SYSTEM`."""

    winner_team: str = Field(description="Winning team: 'A' or 'B'")
    model_name: str = Field(description="Exact winning model name as shown on the scoreboard")
    reasoning: str = Field(description="3-4 sentence dramatic explanation of why this model won")
