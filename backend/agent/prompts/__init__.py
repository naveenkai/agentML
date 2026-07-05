"""Agent system prompts, organized by stage and imported on demand.

Prompt TEXT lives in the per-stage modules in this package (one module per
stage). Logic that used to sit next to the text lives outside this package:
stage routing in `agent/routing.py`, structured-output schemas in
`agent/schemas_llm.py`, and the debate kernel-code assets in `agent/debate.py`.

Fetch a stage's system prompt with `get_prompt(stage)` — the owning module is
imported lazily on first use and cached, so nothing is loaded until it's
actually needed. Shared fragments (`BASE_INSTRUCTIONS`, `QUIRKY_PERSONA`) and
the general-agent accessor are re-exported here for convenience.
"""

import importlib
from functools import lru_cache

# Stage name -> (module within this package, attribute name).
_STAGE_PROMPTS = {
    "general": ("general", "GENERAL_PROMPT"),
    "preprocessing": ("preprocessing", "PREPROCESSING_PROMPT"),
    "eda": ("eda", "EDA_PROMPT"),
    "feature_engineering": ("feature", "FEATURE_ENGINEERING_PROMPT"),
    "modeling_a": ("modeling", "MODELING_A_PROMPT"),
    "modeling_b": ("modeling", "MODELING_B_PROMPT"),
    "evaluation": ("evaluation", "EVALUATION_PROMPT"),
}


@lru_cache(maxsize=None)
def get_prompt(stage: str) -> str:
    """Return the system prompt for a stage, importing its module lazily."""
    try:
        module_name, attr = _STAGE_PROMPTS[stage]
    except KeyError:
        raise KeyError(
            f"No prompt registered for stage '{stage}'. "
            f"Known stages: {', '.join(sorted(_STAGE_PROMPTS))}"
        ) from None
    module = importlib.import_module(f"{__name__}.{module_name}")
    return getattr(module, attr)


def available_stages() -> list[str]:
    """Stage names that have a registered prompt."""
    return list(_STAGE_PROMPTS)


def get_general_prompt(mode: str = "chat") -> str:
    """Return the general-agent prompt (mode kept for backward compatibility)."""
    return get_prompt("general")


def __getattr__(name: str):
    """Lazily expose shared fragments (BASE_INSTRUCTIONS, QUIRKY_PERSONA).

    Keeps `from agent.prompts import BASE_INSTRUCTIONS` working without eagerly
    importing base.py at package import time.
    """
    if name in ("BASE_INSTRUCTIONS", "QUIRKY_PERSONA"):
        return getattr(importlib.import_module(f"{__name__}.base"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
