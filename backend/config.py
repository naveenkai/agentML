"""Application settings — LLM provider, API keys, persona, Ollama config.

A single module-level `settings` instance is created at import time. Anywhere
in the backend that needs configuration does:

    from config import settings
    settings.llm_provider     # current provider
    settings.get_api_key()    # for the current provider
    settings.validate_provider_key()  # pre-flight before LLM calls

Persistence:
- Loaded from `.agentml_settings.json` next to this file
- Environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
  `AGENTML_LLM_PROVIDER`, `AGENTML_OLLAMA_*`) take priority over file values
- `settings.save()` writes back to the JSON file
"""

import json
import logging
import os
from pydantic import BaseModel
from typing import Optional

logger = logging.getLogger(__name__)

# SECURITY: this file stores provider API keys in PLAINTEXT (it's gitignored).
# Anything running as your user can read it. Prefer supplying keys via env vars,
# and treat a machine running AgentML as holding those keys in the clear. See the
# README "Security" section.
SETTINGS_FILE = os.path.join(os.path.dirname(__file__), ".agentml_settings.json")


class Settings(BaseModel):
    llm_provider: Optional[str] = "ollama"  # "openai", "anthropic", or "ollama"
    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    # autonomy_mode removed — unified smart mode
    openai_model: str = "gpt-4o"
    anthropic_model: str = "claude-sonnet-4-5-20250514"
    ollama_model: str = "qwen3:8b"
    ollama_base_url: str = "http://localhost:11434"
    persona: str = "normal"  # "normal" or "quirky"
    hitl_enabled: bool = False  # per-stage human-in-the-loop approval gates

    def save(self):
        """Persist settings to disk."""
        try:
            data = {
                "llm_provider": self.llm_provider,
                "anthropic_api_key": self.anthropic_api_key,
                "openai_api_key": self.openai_api_key,
                # autonomy_mode removed
                "openai_model": self.openai_model,
                "anthropic_model": self.anthropic_model,
                "ollama_model": self.ollama_model,
                "ollama_base_url": self.ollama_base_url,
                "persona": self.persona,
                "hitl_enabled": self.hitl_enabled,
            }
            with open(SETTINGS_FILE, "w") as f:
                json.dump(data, f, indent=2)
            logger.info("Settings saved to %s", SETTINGS_FILE)
        except Exception as e:
            logger.warning("Failed to save settings: %s", e)

    def get_api_key(self, provider: str = None) -> Optional[str]:
        """Get the API key for the given (or current) provider."""
        p = provider or self.llm_provider
        if p == "anthropic":
            return self.anthropic_api_key
        elif p == "openai":
            return self.openai_api_key
        return None

    def validate_provider_key(self) -> Optional[str]:
        """Pre-flight check: returns an error message if the current provider
        has no API key set, or None if everything looks good.
        Ollama doesn't require a key."""
        if self.llm_provider == "ollama":
            return None
        key = self.get_api_key()
        if not key:
            return (
                f"No API key configured for provider '{self.llm_provider}'. "
                f"Please set it in Settings before running the agent."
            )
        return None


def _load_settings() -> Settings:
    """Load settings from disk, with environment variable overrides."""
    s = Settings()

    # Load from file
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r") as f:
                data = json.load(f)
            s.llm_provider = data.get("llm_provider", s.llm_provider)
            # Per-provider API keys
            s.anthropic_api_key = data.get("anthropic_api_key", s.anthropic_api_key)
            s.openai_api_key = data.get("openai_api_key", s.openai_api_key)
            # Migrate legacy single api_key → anthropic (one-time)
            if not s.anthropic_api_key and data.get("api_key"):
                s.anthropic_api_key = data["api_key"]
            # autonomy_mode no longer loaded (unified mode)
            s.openai_model = data.get("openai_model", s.openai_model)
            s.anthropic_model = data.get("anthropic_model", s.anthropic_model)
            s.ollama_model = data.get("ollama_model", s.ollama_model)
            s.ollama_base_url = data.get("ollama_base_url", s.ollama_base_url)
            s.persona = data.get("persona", s.persona)
            s.hitl_enabled = data.get("hitl_enabled", s.hitl_enabled)
            logger.info("Settings loaded from %s", SETTINGS_FILE)
        except Exception as e:
            logger.warning("Failed to load settings file: %s", e)

    # Environment variable overrides (take priority)
    env_anthropic_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("AGENTML_API_KEY")
    if env_anthropic_key:
        s.anthropic_api_key = env_anthropic_key

    env_openai_key = os.environ.get("OPENAI_API_KEY")
    if env_openai_key:
        s.openai_api_key = env_openai_key

    env_provider = os.environ.get("AGENTML_LLM_PROVIDER")
    if env_provider:
        s.llm_provider = env_provider

    env_ollama_model = os.environ.get("AGENTML_OLLAMA_MODEL")
    if env_ollama_model:
        s.ollama_model = env_ollama_model

    env_ollama_url = os.environ.get("AGENTML_OLLAMA_BASE_URL")
    if env_ollama_url:
        s.ollama_base_url = env_ollama_url

    env_hitl = os.environ.get("AGENTML_HITL")
    if env_hitl is not None:
        s.hitl_enabled = env_hitl.lower() in ("1", "true", "yes", "on")

    # Run the final Ollama URL (from file OR env, neither of which passes through
    # the /settings pydantic validator) through the same SSRF guard, so an unsafe
    # value here can't reach internal services. Fall back to the default rather
    # than crashing at startup.
    try:
        from api.schemas import validate_ollama_url
        s.ollama_base_url = validate_ollama_url(s.ollama_base_url)
    except ValueError as e:
        logger.warning("Ignoring unsafe Ollama URL (%s); using default localhost.", e)
        s.ollama_base_url = "http://localhost:11434"
    except Exception:
        pass

    return s


# Global mutable settings instance (loaded from disk + env vars)
settings = _load_settings()
