"""Model discovery endpoint — feeds the model selector dropdown.

    GET /api/models/available

Returns:
    {
      "cloud":           [hardcoded list of Claude/GPT/o3 models],
      "ollama":          [dynamically discovered local Ollama models],
      "ollama_available": bool (true if /api/tags responded),
      "current":         {provider, model},
      "has_anthropic_key": bool (also checks the key format),
      "has_openai_key":    bool,
    }

The Ollama hostname is validated for http/https scheme before fetching
(SSRF defense — a misconfigured base URL could otherwise have us hit
internal services).

API keys are checked for plausible format prefixes (sk-ant-, sk-, AIza)
so a key pasted into the wrong field doesn't unlock the wrong provider.
"""

import json
import logging
import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from config import settings
from api.schemas import validate_ollama_url, PullModelRequest

router = APIRouter()
logger = logging.getLogger(__name__)

# Hardcoded cloud model catalog
CLOUD_MODELS = [
    {"id": "claude-sonnet-4-5-20250514", "name": "Claude Sonnet 4.5", "provider": "anthropic"},
    {"id": "claude-opus-4-20250514", "name": "Claude Opus 4", "provider": "anthropic"},
    {"id": "gpt-4o", "name": "GPT-4o", "provider": "openai"},
    {"id": "gpt-4o-mini", "name": "GPT-4o Mini", "provider": "openai"},
    {"id": "o3-mini", "name": "o3-mini", "provider": "openai"},
]

# Ollama model families that support tool calling
_TOOL_CAPABLE_FAMILIES = [
    "qwen", "llama3", "mistral", "command-r", "firefunction",
    "granite", "nemotron", "hermes", "nous-hermes",
]

# Curated, vetted models we recommend when a user has no usable local model.
# This doubles as an ALLOWLIST for the /models/pull endpoint: we only ever pull
# a name from this list, so a user (or a bad request) can't trigger a download
# of an arbitrary, huge, or typo'd image from their Ollama.
RECOMMENDED_MODELS = [
    {"id": "llama3.2", "name": "Llama 3.2", "size": "≈2 GB",
     "note": "Fast & light with reliable tool-calling — best starting point."},
    {"id": "qwen2.5:7b", "name": "Qwen 2.5 (7B)", "size": "≈4.7 GB",
     "note": "Stronger reasoning; good tool support."},
    {"id": "gpt-oss:20b", "name": "GPT-OSS (20B)", "size": "≈13 GB",
     "note": "Most capable local option — needs more RAM and is slower."},
]
_RECOMMENDED_IDS = {m["id"] for m in RECOMMENDED_MODELS}


def _is_tool_capable(model_name: str) -> bool:
    """Check if an Ollama model supports tool calling based on its family."""
    name_lower = model_name.lower()
    return any(family in name_lower for family in _TOOL_CAPABLE_FAMILIES)


def _format_size(size_bytes: int) -> str:
    """Format byte size to human readable."""
    if size_bytes >= 1e9:
        return f"{size_bytes / 1e9:.1f} GB"
    elif size_bytes >= 1e6:
        return f"{size_bytes / 1e6:.0f} MB"
    return f"{size_bytes} B"


def _get_current_model() -> dict:
    """Return current provider + model."""
    if settings.llm_provider == "anthropic":
        model = settings.anthropic_model
    elif settings.llm_provider == "openai":
        model = settings.openai_model
    elif settings.llm_provider == "ollama":
        model = settings.ollama_model
    else:
        model = settings.anthropic_model
    return {"provider": settings.llm_provider, "model": model}


@router.get("/models/available")
async def get_available_models():
    """Return all available models: cloud (hardcoded) + Ollama (dynamic, filtered)."""
    ollama_models = []
    ollama_available = False

    # Try to fetch Ollama models. Run the URL through the SAME SSRF guard the
    # /settings validator uses (scheme + private/link-local/metadata block) so
    # this fetch path can't be pointed at internal services.
    try:
        base_url = validate_ollama_url(settings.ollama_base_url).rstrip("/")
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{base_url}/api/tags")
            if resp.status_code == 200:
                data = resp.json()
                ollama_available = True
                for model in data.get("models", []):
                    name = model.get("name", "")
                    size = model.get("size", 0)
                    ollama_models.append({
                        "id": name,
                        "name": name,
                        "size": _format_size(size) if size else "",
                        "provider": "ollama",
                    })
    except Exception as e:
        logger.debug("Could not fetch Ollama models: %s", e)

    # Validate key format — a misplaced key shouldn't count
    anthropic_key = settings.anthropic_api_key or ""
    openai_key = settings.openai_api_key or ""

    has_anthropic = bool(anthropic_key) and anthropic_key.startswith("sk-ant-")
    has_openai = bool(openai_key) and openai_key.startswith("sk-") and not openai_key.startswith("sk-ant-")

    # Guide onboarding: the user is "stuck" if they have no cloud key AND no
    # tool-capable local model. The frontend uses this to show recommendations
    # (and the one-click pull) instead of an empty, non-working selector.
    tool_capable = [m for m in ollama_models if _is_tool_capable(m["id"])]
    needs_model = not has_anthropic and not has_openai and not tool_capable

    return {
        "cloud": CLOUD_MODELS,
        "ollama": ollama_models,
        "ollama_available": ollama_available,
        "current": _get_current_model(),
        "has_anthropic_key": has_anthropic,
        "has_openai_key": has_openai,
        "recommended": RECOMMENDED_MODELS,
        "needs_model": needs_model,
    }


@router.post("/models/pull")
async def pull_model(req: PullModelRequest):
    """Pull a recommended Ollama model, streaming NDJSON progress.

    Safety guarantees:
    - Only names in RECOMMENDED_MODELS may be pulled (allowlist) — no arbitrary,
      huge, or typo'd images, and no command injection into the model name.
    - The pull targets the SSRF-validated Ollama URL (localhost by default).
    - It is user-initiated (one click) — never an automatic background download.
    On success the pulled model is selected as the active provider/model.
    """
    if req.name not in _RECOMMENDED_IDS:
        raise HTTPException(status_code=400, detail="Only recommended models can be pulled.")
    try:
        base_url = validate_ollama_url(settings.ollama_base_url).rstrip("/")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    async def stream():
        succeeded = False
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST", f"{base_url}/api/pull",
                    json={"name": req.name, "stream": True},
                ) as resp:
                    if resp.status_code != 200:
                        yield json.dumps({"status": "error",
                                          "error": f"Ollama returned {resp.status_code}"}) + "\n"
                        return
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        yield line + "\n"
                        try:
                            if json.loads(line).get("status") == "success":
                                succeeded = True
                        except Exception:
                            pass
        except httpx.HTTPError as e:
            yield json.dumps({"status": "error",
                              "error": f"Could not reach Ollama: {e}"}) + "\n"
            return
        if succeeded:
            # Make the freshly pulled model the active one so it just works.
            settings.llm_provider = "ollama"
            settings.ollama_model = req.name
            settings.save()

    return StreamingResponse(stream(), media_type="application/x-ndjson")
