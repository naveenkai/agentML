"""Per-session state container + lifecycle management.

A `ChatSession` bundles everything one user's conversation needs:
  - the Jupyter kernel executor (subprocess-isolated)
  - the compiled LangGraph instance
  - the ExecutionLedger (tracks kernel variables)
  - in-memory message history
  - dataset info, file paths, current pipeline stage
  - per-session concurrency lock (so two requests can't run the agent
    on the same session at the same time)

Lifecycle:
    create_session(id)        → fresh session + new kernel + DB row
    get_session(id)           → memory hit, or restore from SQLite
    persist_session(session)  → write current state to SQLite
    destroy_session(id)       → shut kernel, delete CSVs, drop lock
    cleanup_idle_sessions()   → periodic cleanup (called from main.py
                                every 60s; destroys sessions idle > 1h)
    shutdown_all_sessions()   → called on FastAPI shutdown

Read-only sessions:
    If a session is restored from SQLite but its CSV file is missing,
    `read_only=True` and the agent switches to a discussion-only mode
    (see graph.run_readonly_agent).
"""

# ── stdlib ─────────────────────────────────────────────────────────
import asyncio
import glob
import json
import logging
import os
import tempfile
import time
from typing import Optional
from dataclasses import dataclass, field

# ── Internal: DB persistence + ledger for crash recovery ───────────
from db.database import save_session as db_save_session, get_session_row
from agent.ledger import ExecutionLedger

logger = logging.getLogger(__name__)

# Session idle timeout: 1 hour
SESSION_TTL = 3600


@dataclass
class ChatSession:
    session_id: str
    executor: Optional[object] = None      # NotebookExecutor instance
    dataset_info: str = ""                 # Summary of loaded dataset
    file_names: list = field(default_factory=list)   # Original uploaded file names
    file_paths: list = field(default_factory=list)   # Paths to saved CSVs on disk
    var_names: list = field(default_factory=list)    # Kernel var name per file (aligned with file_paths)
    current_stage: str = "idle"            # Pipeline stage
    last_activity: float = field(default_factory=time.time)
    ledger: Optional[object] = None            # ExecutionLedger instance
    problem_statement: str = ""                          # Problem formulation (target, task, metric)
    stage_history: list = field(default_factory=list)    # Stage visit history for backward navigation
    agent_mode: str = "chat"                             # Deprecated — unified smart mode, kept for compat
    read_only: bool = False                              # True when session expired (no kernel/CSV)
    analysis_type: str = ""                              # descriptive | diagnostic | predictive | prescriptive

    # Backward-compatible properties for single-file access
    @property
    def file_name(self) -> str:
        return self.file_names[0] if self.file_names else ""

    @file_name.setter
    def file_name(self, value: str):
        if self.file_names:
            self.file_names[0] = value
        else:
            self.file_names.append(value)

    @property
    def file_path(self) -> str:
        return self.file_paths[0] if self.file_paths else ""

    @file_path.setter
    def file_path(self, value: str):
        if self.file_paths:
            self.file_paths[0] = value
        else:
            self.file_paths.append(value)


# In-memory session store (runtime state — kernels can't be serialized)
_sessions: dict[str, ChatSession] = {}

# Per-session concurrency locks
_locks: dict[str, asyncio.Lock] = {}

# Temp directory for uploaded files
UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "agentml_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def get_session(session_id: str) -> Optional[ChatSession]:
    session = _sessions.get(session_id)
    if session:
        session.last_activity = time.time()
        return session

    # Try to restore from SQLite (happens after backend restart)
    row = get_session_row(session_id)
    if row:
        return _restore_session(session_id, row)
    return None


def get_session_lock(session_id: str) -> asyncio.Lock:
    """Get or create a per-session asyncio lock for concurrency control."""
    if session_id not in _locks:
        _locks[session_id] = asyncio.Lock()
    return _locks[session_id]


def _restore_session(session_id: str, row: dict) -> ChatSession:
    """Restore a session from SQLite.

    The kernel is NOT started here — NotebookExecutor uses lazy init,
    so the kernel only starts on first execute_cell() or load_dataset().
    We just store the dataset path; it will be loaded when needed.
    """
    from executor.notebook import NotebookExecutor

    session = ChatSession(session_id=session_id)
    session.dataset_info = row.get("dataset_info", "")
    session.current_stage = row.get("stage", "idle")
    session.ledger = ExecutionLedger.from_json(row.get("ledger_json", "{}"))

    # Preferred: the persisted (path, var_name, file_name) mapping — restores
    # every file under its original var name.
    datasets = []
    try:
        datasets = [
            d for d in json.loads(row.get("datasets_json") or "[]")
            if d.get("filepath") and os.path.exists(d["filepath"])
        ]
    except (ValueError, TypeError):
        datasets = []

    if datasets:
        session.file_paths = [d["filepath"] for d in datasets]
        session.var_names = [d["var_name"] for d in datasets]
        session.file_names = [d.get("file_name") or os.path.basename(d["filepath"]) for d in datasets]
        session.executor = NotebookExecutor()  # Instant — no kernel started
        session.executor.set_datasets(datasets)  # all files reload lazily under var names
        _sessions[session_id] = session
        return session

    # Fallback (legacy sessions with no mapping): reconstruct from files on disk.
    matches = sorted(glob.glob(os.path.join(UPLOAD_DIR, f"{session_id}_*")))
    if not matches:
        # Fallback: legacy {session_id}.csv pattern
        csv_path = os.path.join(UPLOAD_DIR, f"{session_id}.csv")
        if os.path.exists(csv_path):
            matches = [csv_path]

    if matches:
        session.file_paths = matches
        # Reconstruct file_names from paths (strip "{session_id}_" prefix)
        stored_name = row.get("file_name", "")
        if stored_name:
            session.file_names = [stored_name]
            # Add additional file names from remaining paths
            for p in matches[1:]:
                basename = os.path.basename(p)
                # Strip "{session_id}_" prefix
                prefix = f"{session_id}_"
                name = basename[len(prefix):] if basename.startswith(prefix) else basename
                session.file_names.append(name)
        else:
            for p in matches:
                basename = os.path.basename(p)
                prefix = f"{session_id}_"
                name = basename[len(prefix):] if basename.startswith(prefix) else basename
                session.file_names.append(name)

        session.executor = NotebookExecutor()  # Instant — no kernel started
        session.executor._dataset_path = session.file_paths[0]  # Primary file for lazy reload
    else:
        # CSV is gone (session expired/cleaned up) — read-only mode
        session.read_only = True
        session.executor = None
        logger.info("Session %s restored in read-only mode (CSV not found)", session_id)

    _sessions[session_id] = session
    return session


def create_session(session_id: str) -> ChatSession:
    from executor.notebook import NotebookExecutor
    session = ChatSession(session_id=session_id)
    session.executor = NotebookExecutor()
    session.ledger = ExecutionLedger()
    _sessions[session_id] = session
    # Persist to SQLite
    db_save_session(session_id)
    return session


def persist_session(session: ChatSession):
    """Save current session metadata to SQLite."""
    ledger_json = session.ledger.to_json() if session.ledger else "{}"
    # Persist the (file_path, var_name, file_name) mapping so every uploaded
    # file can be reloaded under its var name after restart/restore.
    datasets = [
        {"filepath": p, "var_name": v, "file_name": n}
        for p, v, n in zip(session.file_paths, session.var_names, session.file_names)
    ]
    db_save_session(
        session.session_id,
        name=session.file_name,
        file_name=session.file_name,
        dataset_info=session.dataset_info,
        stage=session.current_stage,
        ledger_json=ledger_json,
        datasets_json=json.dumps(datasets),
    )


def destroy_session(session_id: str):
    """Destroy a session: shutdown kernel, delete uploaded file, clean up locks."""
    session = _sessions.pop(session_id, None)
    if session:
        # Shutdown kernel
        if session.executor:
            try:
                session.executor.shutdown()
            except Exception as e:
                logger.warning("Error shutting down executor for %s: %s", session_id, e)
        # Delete all uploaded CSV files
        for fpath in session.file_paths:
            if fpath and os.path.exists(fpath):
                try:
                    os.remove(fpath)
                    logger.info("Removed upload file: %s", fpath)
                except OSError as e:
                    logger.warning("Failed to remove upload %s: %s", fpath, e)

    # Clean up lock
    _locks.pop(session_id, None)

    # Best-effort: delete the LangGraph checkpointer thread for this session.
    # Scheduled on the running loop since destroy_session is sync.
    try:
        from agent.pipeline import delete_thread
        loop = asyncio.get_running_loop()
        loop.create_task(delete_thread(session_id))
    except RuntimeError:
        pass  # No running loop (e.g. sync shutdown path) — thread persists harmlessly
    except Exception as e:
        logger.debug("Checkpoint thread cleanup skipped for %s: %s", session_id, e)


def cleanup_idle_sessions():
    """Destroy sessions that have been idle longer than SESSION_TTL."""
    now = time.time()
    idle_ids = [
        sid for sid, session in _sessions.items()
        if now - session.last_activity > SESSION_TTL
    ]
    for sid in idle_ids:
        logger.info("Cleaning up idle session: %s (idle %.0fs)", sid,
                     now - _sessions[sid].last_activity)
        destroy_session(sid)
    if idle_ids:
        logger.info("Cleaned up %d idle session(s)", len(idle_ids))


def shutdown_all_sessions():
    """Shutdown all sessions — called on server shutdown."""
    session_ids = list(_sessions.keys())
    for sid in session_ids:
        logger.info("Shutting down session on server exit: %s", sid)
        destroy_session(sid)
    logger.info("All %d session(s) shut down", len(session_ids))
