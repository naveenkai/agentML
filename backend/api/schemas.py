"""Pydantic request/response models for the HTTP API.

Schemas are organized by endpoint:
    /upload                → UploadResponse
    /upload-multiple       → MultiUploadResponse (containing FileInfo)
    /settings              → SettingsRequest
    /sessions/{id} (PATCH) → RenameRequest
    /chat                  → ChatRequest, ChatResponse

Plus two shared validators:
    validate_session_id    — UUID v4 format check
    validate_ollama_url    — http/https scheme + hostname (SSRF defense)

Length caps on user-controlled fields (e.g. `message: max_length=50000`)
provide a first line of defense; per-field sanitizers in
`guardrails/prompt_sanitizer.py` apply additional protections.
"""

import ipaddress
import re
import socket
from urllib.parse import urlparse
from pydantic import BaseModel, Field, field_validator

# UUID v4 pattern for session IDs
SESSION_ID_PATTERN = re.compile(r"^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$")

# Ollama normally runs on the same machine, so loopback is explicitly allowed.
# Everything else that resolves into a private/link-local/reserved range is
# rejected to blunt SSRF (e.g. cloud metadata at 169.254.169.254, RFC1918
# internal services). Set AGENTML_ALLOW_PRIVATE_OLLAMA=1 to opt out when
# pointing at a trusted Ollama host on your LAN.
import os as _os
_ALLOW_PRIVATE_OLLAMA = _os.environ.get("AGENTML_ALLOW_PRIVATE_OLLAMA", "").lower() in ("1", "true", "yes", "on")


def _is_blocked_ollama_host(hostname: str) -> bool:
    """Return True if the hostname resolves to a non-loopback private/reserved IP."""
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        # Unresolvable — let the later HTTP call fail rather than guess.
        return False
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr.split("%")[0])  # strip IPv6 zone id
        except ValueError:
            continue
        if ip.is_loopback:
            continue  # localhost is the expected Ollama location
        if (ip.is_private or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            return True
    return False


def validate_session_id(session_id: str) -> str:
    """Validate that a session ID is a proper UUID v4."""
    if not SESSION_ID_PATTERN.match(session_id):
        raise ValueError("Invalid session ID format")
    return session_id


def validate_ollama_url(url: str) -> str:
    """Validate that an Ollama URL uses http/https and is not a dangerous scheme."""
    if not url:
        return "http://localhost:11434"
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Ollama URL must use http or https scheme")
    if not parsed.hostname:
        raise ValueError("Ollama URL must include a hostname")
    if not _ALLOW_PRIVATE_OLLAMA and _is_blocked_ollama_host(parsed.hostname):
        raise ValueError(
            "Ollama URL resolves to a private or reserved network address. "
            "Only localhost is allowed by default; set AGENTML_ALLOW_PRIVATE_OLLAMA=1 "
            "to point at a trusted host on your network."
        )
    return url


class UploadResponse(BaseModel):
    session_id: str
    file_name: str
    var_name: str = "df"
    shape: list[int]
    columns: list[dict]
    preview: list[dict]
    dataset_info: str = ""


class FileInfo(BaseModel):
    file_name: str
    var_name: str
    shape: list[int]
    columns: list[dict]


class MultiUploadResponse(BaseModel):
    session_id: str
    files: list[FileInfo]
    dataset_info: str = ""


class SettingsRequest(BaseModel):
    llm_provider: str = ""  # "openai", "anthropic", or "ollama"
    anthropic_api_key: str = Field(default="", max_length=256)
    openai_api_key: str = Field(default="", max_length=256)
    # autonomy_mode removed — unified smart mode
    persona: str = "normal"  # "normal" or "quirky"
    ollama_model: str = "qwen3:8b"
    ollama_base_url: str = "http://localhost:11434"
    model: str = ""  # specific model id (e.g. "gpt-4o", "claude-sonnet-4-5-20250514", "qwen3:8b")

    @field_validator("ollama_base_url")
    @classmethod
    def check_ollama_url(cls, v):
        return validate_ollama_url(v)


class RenameRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)


class PullModelRequest(BaseModel):
    """Request to pull an Ollama model. The route further restricts `name` to a
    curated allowlist, so this cap is just a first bound."""
    name: str = Field(..., min_length=1, max_length=100)


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(..., max_length=50000)

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, v):
        return validate_session_id(v)


class ChatResponse(BaseModel):
    session_id: str
    parts: list[dict]
