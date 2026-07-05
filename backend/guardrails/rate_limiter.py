"""Rate limiting — HTTP middleware + WebSocket helper.

Two classes:

  RateLimiterMiddleware  — wraps the FastAPI app. 30 req/min per
                            session_id (extracted from path/query) or
                            per client IP if no session. Skips health
                            checks, static assets, and WS upgrades
                            (BaseHTTPMiddleware breaks WS otherwise).

  WSMessageRateLimiter   — instantiated per-connection inside
                            api/routes/ws.py to limit user-initiated
                            messages on the open socket (20 msg / 60s).

Both use a simple sliding window counter. The HTTP middleware also
runs periodic cleanup (every 5 min, or forced when tracked keys exceed
MAX_TRACKED_KEYS) to bound memory.
"""

import time
import logging
from collections import defaultdict
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)

DEFAULT_RATE_LIMIT = 30
DEFAULT_WINDOW_SECONDS = 60
MAX_TRACKED_KEYS = 10000  # Prevent unbounded memory growth


class RateLimiterMiddleware(BaseHTTPMiddleware):

    def __init__(self, app, rate_limit: int = DEFAULT_RATE_LIMIT,
                 window: int = DEFAULT_WINDOW_SECONDS):
        super().__init__(app)
        self.rate_limit = rate_limit
        self.window = window
        self._requests: dict[str, list[float]] = defaultdict(list)
        self._last_cleanup = time.time()

    def _get_key(self, request: Request) -> str:
        """Extract rate limit key — session_id from path, or client IP."""
        path = request.url.path
        if "/ws/" in path:
            parts = path.split("/ws/")
            if len(parts) > 1 and parts[1]:
                return f"session:{parts[1].split('/')[0]}"

        session_id = request.query_params.get("session_id")
        if session_id:
            return f"session:{session_id}"

        client = request.client
        ip = client.host if client else "unknown"
        return f"ip:{ip}"

    def _cleanup(self, force: bool = False):
        """Remove expired entries. Runs every 5 minutes or when forced."""
        now = time.time()
        if not force and now - self._last_cleanup < 300:
            return
        cutoff = now - self.window
        expired_keys = []
        for key, timestamps in self._requests.items():
            self._requests[key] = [t for t in timestamps if t > cutoff]
            if not self._requests[key]:
                expired_keys.append(key)
        for key in expired_keys:
            del self._requests[key]
        self._last_cleanup = now

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        # Skip health check, static assets, frontend routes, and WebSocket upgrades
        # (BaseHTTPMiddleware breaks WebSocket connections if we don't skip them)
        if path in ("/api/health", "/", "/favicon.ico", "/manifest.json", "/robots.txt"):
            return await call_next(request)
        if path.startswith("/static") or not path.startswith(("/api/", "/ws/")):
            return await call_next(request)
        if path.startswith("/ws/") or request.headers.get("upgrade", "").lower() == "websocket":
            return await call_next(request)

        key = self._get_key(request)
        now = time.time()
        cutoff = now - self.window

        timestamps = self._requests[key]
        timestamps[:] = [t for t in timestamps if t > cutoff]

        if len(timestamps) >= self.rate_limit:
            logger.warning("Rate limit exceeded for %s (%d requests in %ds)",
                           key, len(timestamps), self.window)
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many requests. Please slow down."},
            )

        timestamps.append(now)

        # Bounded memory: force cleanup if too many keys tracked
        if len(self._requests) > MAX_TRACKED_KEYS:
            self._cleanup(force=True)
        else:
            self._cleanup()

        return await call_next(request)


# ── WebSocket message rate limiting (used inside ws.py) ──────────

class WSMessageRateLimiter:
    """Per-session rate limiter for WebSocket messages."""

    def __init__(self, max_messages: int = 20, window: int = 60):
        self.max_messages = max_messages
        self.window = window
        self._timestamps: list[float] = []

    def is_allowed(self) -> bool:
        """Return True if the message is within rate limits."""
        now = time.time()
        cutoff = now - self.window
        self._timestamps = [t for t in self._timestamps if t > cutoff]
        if len(self._timestamps) >= self.max_messages:
            return False
        self._timestamps.append(now)
        return True
