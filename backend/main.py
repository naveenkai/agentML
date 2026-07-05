"""FastAPI application entry point.

Sets up logging, the request middleware stack (CORS + rate limiting), and
mounts all HTTP routers plus the WebSocket route. This is the API server for
the web app; the React frontend is served separately by the CRA dev server
(`npm start`) and talks to this backend over HTTP + WebSocket.

The lifespan hook initializes the SQLite schema, compiles the LangGraph
pipeline, and starts a periodic session-cleanup task that purges idle
sessions every minute.

Run with:
    python -m uvicorn main:app --reload --port 8002
"""

# ── stdlib ─────────────────────────────────────────────────────────
import asyncio
import logging
import multiprocessing
import os
from contextlib import asynccontextmanager

# Configure logging to show INFO and above from all loggers
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s:%(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(os.path.dirname(__file__), "debug.log"), mode="a"),
    ],
)

# Required on Windows for subprocess-isolated kernel executor.
# Must be called before any multiprocessing usage.
if os.name == "nt":
    multiprocessing.set_start_method("spawn", force=True)

# ── FastAPI ────────────────────────────────────────────────────────
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# ── Internal: HTTP/WS routes, database, session manager, guardrails ─
from api.routes import upload, chat, settings, sessions, ws, models
from db.database import init_db
from utils.session_manager import cleanup_idle_sessions, shutdown_all_sessions
from guardrails.rate_limiter import RateLimiterMiddleware

logger = logging.getLogger(__name__)


def _session_ttl_days() -> int:
    """Days of inactivity after which a session's DB rows are purged.

    Configured via AGENTML_SESSION_TTL_DAYS (default 30; 0 disables expiry).
    """
    try:
        return int(os.environ.get("AGENTML_SESSION_TTL_DAYS", "30"))
    except ValueError:
        return 30


async def _periodic_cleanup():
    """Background task: free idle in-memory sessions every 60s, and purge
    long-dead session rows from SQLite roughly hourly."""
    from db.database import expire_old_sessions
    ticks = 0
    while True:
        await asyncio.sleep(60)
        ticks += 1
        try:
            cleanup_idle_sessions()
        except Exception as e:
            logger.warning("Session cleanup error: %s", e)
        # DB row expiry is cheap but doesn't need to run every minute.
        if ticks % 60 == 0:
            try:
                n = expire_old_sessions(_session_ttl_days())
                if n:
                    logger.info("Expired %d session(s) older than %d days", n, _session_ttl_days())
            except Exception as e:
                logger.warning("Session expiry error: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    # Startup
    init_db()
    # Compile the LangGraph pipeline once, with its SQLite checkpointer.
    from agent.pipeline import compile_graph, shutdown_checkpointer
    await compile_graph()
    cleanup_task = asyncio.create_task(_periodic_cleanup())
    logger.info("AgentML backend started")
    yield
    # Shutdown
    cleanup_task.cancel()
    shutdown_all_sessions()
    await shutdown_checkpointer()
    logger.info("AgentML backend shut down")


app = FastAPI(title="AgentML", version="0.4.0", lifespan=lifespan)

# CORS — the React dev server (localhost:3000) calls this API from the browser.
#
# The backend has no authentication and can execute code / read local files on
# behalf of the caller, so the allow-list must NOT default to "*": a wildcard
# would let any website you visit drive your local server from the browser.
# The default is the local dev origin; override with AGENTML_CORS_ORIGINS
# (comma-separated) only for origins you trust. Use "*" explicitly at your own
# risk.
_DEFAULT_CORS_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]
cors_origins = os.environ.get("AGENTML_CORS_ORIGINS", "").strip()
if cors_origins:
    allow_origins = [o.strip() for o in cors_origins.split(",") if o.strip()]
else:
    allow_origins = _DEFAULT_CORS_ORIGINS

# allow_credentials + "*" is invalid per the CORS spec (browsers reject it), so
# only enable credentials when the origin list is explicit.
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials="*" not in allow_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate limiting — 30 requests per minute per session/IP
app.add_middleware(RateLimiterMiddleware, rate_limit=30, window=60)

# HTTP routes
app.include_router(upload.router, prefix="/api")
app.include_router(chat.router, prefix="/api")
app.include_router(settings.router, prefix="/api")
app.include_router(sessions.router, prefix="/api")
app.include_router(models.router, prefix="/api")

# WebSocket route (no /api prefix — connects at /ws/{session_id})
app.include_router(ws.router)


@app.get("/api/health")
def health():
    return {"status": "ok"}
