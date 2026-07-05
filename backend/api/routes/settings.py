"""Settings endpoints — read/write the global Settings singleton.

    GET  /api/settings   — current provider, model, persona, key presence
    POST /api/settings   — update keys/model/persona/Ollama URL and save

POST is forgiving: empty `*_api_key` fields are ignored (so the UI
doesn't blank out a stored key by sending an empty form). A specific
`model` ID takes priority over `llm_provider` and dispatches to the
right provider's model field via `_resolve_model`.
"""

from fastapi import APIRouter

from api.schemas import SettingsRequest
from config import settings

router = APIRouter()

# Map model IDs to their provider
_ANTHROPIC_MODELS = {
    "claude-sonnet-4-5-20250514", "claude-opus-4-20250514",
    "claude-sonnet-4-20250514",
}
_OPENAI_MODELS = {
    "gpt-4o", "gpt-4o-mini", "o3-mini",
}


def _resolve_model(model_id: str):
    """Determine provider and update settings for a given model ID."""
    if model_id in _ANTHROPIC_MODELS:
        settings.llm_provider = "anthropic"
        settings.anthropic_model = model_id
    elif model_id in _OPENAI_MODELS:
        settings.llm_provider = "openai"
        settings.openai_model = model_id
    else:
        # Assume Ollama for anything else
        settings.llm_provider = "ollama"
        settings.ollama_model = model_id


def _get_current_model() -> str:
    """Return the currently active model ID."""
    if settings.llm_provider == "anthropic":
        return settings.anthropic_model
    elif settings.llm_provider == "openai":
        return settings.openai_model
    elif settings.llm_provider == "ollama":
        return settings.ollama_model
    return settings.anthropic_model


@router.post("/settings")
async def update_settings(req: SettingsRequest):
    # If a specific model was selected (from the model selector dropdown)
    if req.model:
        _resolve_model(req.model)
    elif req.llm_provider:
        settings.llm_provider = req.llm_provider

    # Per-provider API keys — only update if non-empty (don't blank out keys)
    if req.anthropic_api_key:
        settings.anthropic_api_key = req.anthropic_api_key
    if req.openai_api_key:
        settings.openai_api_key = req.openai_api_key

    # autonomy_mode removed — unified smart mode
    settings.persona = req.persona
    settings.ollama_base_url = req.ollama_base_url
    if req.ollama_model and req.ollama_model != "qwen3:8b":
        settings.ollama_model = req.ollama_model
    settings.save()

    return {
        "status": "ok",
        "provider": settings.llm_provider,
        "model": _get_current_model(),
        "persona": settings.persona,
    }


@router.get("/settings")
async def get_settings():
    return {
        "llm_provider": settings.llm_provider,
        "model": _get_current_model(),
        # autonomy_mode removed
        "has_anthropic_key": bool(settings.anthropic_api_key),
        "has_openai_key": bool(settings.openai_api_key),
        "persona": settings.persona,
        "ollama_model": settings.ollama_model,
        "ollama_base_url": settings.ollama_base_url,
    }
