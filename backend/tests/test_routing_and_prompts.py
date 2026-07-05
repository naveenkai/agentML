"""Tests for deterministic stage routing and the lazy prompt registry."""

import pytest

from agent.routing import STAGES, get_next_stage
from agent import prompts


def test_forward_order_terminates():
    # Walking the forward path from the first stage must reach 'complete'.
    stage = STAGES[0]
    seen = [stage]
    for _ in range(len(STAGES) + 2):
        stage = get_next_stage(stage)
        if stage == "complete":
            break
        seen.append(stage)
    assert stage == "complete"
    assert seen == STAGES  # visited each stage exactly once, in order


def test_unknown_stage_restarts_at_preprocessing():
    assert get_next_stage("bogus") == "preprocessing"


def test_last_stage_completes():
    assert get_next_stage(STAGES[-1]) == "complete"


def test_registry_resolves_every_stage():
    for stage in prompts.available_stages():
        text = prompts.get_prompt(stage)
        assert isinstance(text, str) and len(text) > 100


def test_modeling_specialists_are_distinct():
    assert prompts.get_prompt("modeling_a") != prompts.get_prompt("modeling_b")


def test_unknown_prompt_raises():
    with pytest.raises(KeyError):
        prompts.get_prompt("does_not_exist")


def test_shared_fragments_available():
    assert len(prompts.BASE_INSTRUCTIONS) > 100
    assert len(prompts.get_general_prompt()) > 100
