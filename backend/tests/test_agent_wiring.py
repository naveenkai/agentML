"""Regression tests for agent wiring.

Pins the fix where `_dynamic_model` returned an UNBOUND model: LangGraph's
create_react_agent does not bind tools for a dynamic (callable) model, so
OpenAI/Anthropic never received the `tools` request param and couldn't call
`execute_code` (they'd narrate "I'll run the code" and stop). The model must be
returned with TOOLS bound.
"""

import agent.pipeline as pipeline
from agent.driver import _looks_like_unrun_code


def test_looks_like_unrun_code_detects_code_block():
    # A model that wrote code as text instead of executing it.
    assert _looks_like_unrun_code(
        "Sure:\n```python\nimport pandas as pd\nprint(students.head())\n```\n"
    )
    # No language hint, but clearly runnable analysis code.
    assert _looks_like_unrun_code(
        "```\nmeans = students.groupby('passed')['sleep_hours'].mean()\nprint(means)\n```"
    )
    # The real qwen2.5-coder failure: it emits the tool CALL as a ```json block.
    assert _looks_like_unrun_code(
        'Sure:\n```json\n{\n  "name": "execute_code",\n'
        '  "arguments": {"code": "print(students.describe())"}\n}\n```'
    )


def test_looks_like_unrun_code_ignores_prose_and_inline():
    assert not _looks_like_unrun_code("The mean is 5.2 and the max is 9.")
    assert not _looks_like_unrun_code("Use the `mean()` method on the column.")  # inline
    assert not _looks_like_unrun_code("")
    # Fenced block that isn't code (a list) — must not trigger.
    assert not _looks_like_unrun_code("Steps:\n```\n- first thing\n- second thing\n```")


def test_dynamic_model_binds_tools(monkeypatch):
    """_dynamic_model must call .bind_tools(TOOLS) on the resolved model."""

    class _StubModel:
        def bind_tools(self, tools):
            return ("BOUND", tools)

    monkeypatch.setattr(pipeline, "_get_llm", lambda: _StubModel())

    result = pipeline._dynamic_model({})
    assert isinstance(result, tuple) and result[0] == "BOUND", (
        "dynamic model must be returned with tools bound"
    )
    assert result[1] == pipeline.TOOLS
    assert len(pipeline.TOOLS) >= 1
