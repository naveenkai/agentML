"""LLM invocation helpers — retry with exponential backoff.

Distinguishes transient errors (rate limits, 5xx, timeouts) from permanent
ones (401, 403, 400, auth failures). Transient errors retry with backoff;
permanent ones re-raise immediately so the caller can surface a clean
error message to the user without paying for retries.

The async variant uses `astream()` rather than `ainvoke()` so that
LangGraph's `astream_events(version="v2")` produces `on_chat_model_stream`
events — which is what gives the UI live token-by-token streaming. If a
provider doesn't yield chunks, it falls back to `ainvoke`.

Used throughout agent/pipeline.py and agent/driver.py for every LLM call.
"""

import asyncio
import logging

logger = logging.getLogger(__name__)

# Errors that should be retried (transient)
_RETRYABLE_STRINGS = [
    "rate limit",
    "rate_limit",
    "429",
    "timeout",
    "timed out",
    "connection",
    "server error",
    "500",
    "502",
    "503",
    "504",
    "overloaded",
    "capacity",
]

# Errors that should NOT be retried (permanent)
_PERMANENT_STRINGS = [
    "401",
    "403",
    "authentication",
    "invalid api key",
    "invalid_api_key",
    "permission",
    "bad request",
    "400",
    "invalid",
]


def _is_retryable(error: Exception) -> bool:
    """Check if an error is transient and should be retried."""
    error_str = str(error).lower()
    # Check for permanent errors first
    for s in _PERMANENT_STRINGS:
        if s in error_str:
            return False
    # Check for known retryable patterns
    for s in _RETRYABLE_STRINGS:
        if s in error_str:
            return True
    # Default: don't retry unknown errors
    return False


async def ainvoke_with_retry(llm, messages, max_retries: int = 3, base_delay: float = 2.0):
    """Async streaming invoke with retry. Streams tokens through callbacks
    (so ``astream_events`` emits ``on_chat_model_stream`` for the UI) and
    returns the accumulated final message.

    Works for cloud and local providers — both LangChain Anthropic/OpenAI and
    langchain_ollama support ``astream`` with tool-call chunks. Falls back to
    ``ainvoke`` if no chunks are produced.
    """
    for attempt in range(max_retries + 1):
        try:
            final = None
            async for chunk in llm.astream(messages):
                final = chunk if final is None else final + chunk
            if final is None:
                final = await llm.ainvoke(messages)
            return final
        except Exception as e:
            if attempt == max_retries or not _is_retryable(e):
                raise
            delay = base_delay * (2 ** attempt)
            logger.warning(
                "LLM API error (attempt %d/%d), retrying in %.1fs: %s",
                attempt + 1, max_retries, delay, e,
            )
            await asyncio.sleep(delay)
