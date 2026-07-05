"""Subprocess-isolated Jupyter kernel — crash-safe code execution.

Why the extra subprocess layer?
  libzmq has a known C-level crash (`fq.cpp:56 "Bad address"`). When it
  triggers, it brings down the entire process. We don't want that to be
  the FastAPI server.

Architecture:
    FastAPI server  ←— mp.Queue (pipe) —→  _kernel_worker (child process)
                                                 ↕ ZMQ
                                             IPython kernel (grandchild)

The child owns the ZMQ socket. If it dies, the server stays alive and
spawns a new worker. After `MAX_CONSECUTIVE_RESTARTS` failures, we
escalate to `KERNEL_FATAL` so the agent stops retrying.

Public API (called by agent/tools.py):
    NotebookExecutor.execute_cell(code, timeout)  → result dict
    NotebookExecutor.introspect_variables()       → {name: {type, shape}}
    NotebookExecutor.verify_variable(name)        → bool
    NotebookExecutor.load_dataset(filepath)       → loads as `df`
    NotebookExecutor.load_dataset_as(filepath, var_name)
    NotebookExecutor.shutdown()
"""

# ── stdlib — multiprocessing, queueing, parsing ────────────────────
import json
import logging
import multiprocessing as mp
import queue
import re
import threading
import time

logger = logging.getLogger(__name__)

MAX_CONSECUTIVE_RESTARTS = 3
WORKER_TIMEOUT = 180  # Max seconds to wait for a response from the worker


def _strip_plt_close(code: str) -> str:
    """Remove plt.close() so plots are captured before close."""
    lines = code.split("\n")
    out = []
    for line in lines:
        stripped = line.strip()
        if re.match(r"^plt\.close\s*\([^)]*\)\s*(#.*)?$", stripped):
            continue
        out.append(line)
    return "\n".join(out)


SETUP_CODE = """
import pandas as pd
import numpy as np
# Use the inline backend so plt.show() emits display_data with image/png
# (Agg backend renders to buffer but does NOT emit display messages)
%matplotlib inline
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
# Silence framework churn noise, but let actionable warnings through — e.g.
# sklearn ConvergenceWarning and pandas SettingWithCopyWarning are exactly the
# signals a user analyzing results would want to see.
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 100
sns.set_theme(style='whitegrid')
"""

INTROSPECTION_CODE = """
import json as _json_introspect
_baseline = {'pd','np','plt','sns','matplotlib','seaborn','warnings',
             'In','Out','get_ipython','exit','quit','open',
             'copyright','credits','license','display',
             '_json_introspect','_baseline','_vars_introspect','_n','_obj','_info'}
_vars_introspect = {}
for _n in dir():
    if _n.startswith('_') or _n in _baseline:
        continue
    try:
        _obj = eval(_n)
        _info = {'type': type(_obj).__name__}
        if hasattr(_obj, 'shape'):
            _info['shape'] = str(_obj.shape)
        _vars_introspect[_n] = _info
    except Exception:
        pass
print(_json_introspect.dumps(_vars_introspect))
del _json_introspect, _baseline, _vars_introspect
try:
    del _n, _obj, _info
except NameError:
    pass
"""


# ═══════════════════════════════════════════════════════════════════════
# Dataset reload helpers (used by the worker on kernel (re)start)
# ═══════════════════════════════════════════════════════════════════════

def _build_reload_code(datasets: list) -> str:
    """Python that reloads each dataset under its variable name.

    `datasets` is a list of {"filepath", "var_name"}. Var names originate from
    the upload's identifier sanitizer, but we re-check `.isidentifier()` before
    interpolating so a restored/persisted value can never inject code.
    """
    blocks = []
    for d in datasets or []:
        var = (d.get("var_name") or "").strip()
        path = (d.get("filepath") or "").replace("\\", "\\\\")
        if not var.isidentifier() or not path:
            continue
        blocks.append(
            f"try:\n"
            f"    {var} = pd.read_csv(r'{path}')\n"
            f"except Exception:\n"
            f"    {var} = pd.read_csv(r'{path}', encoding='latin-1', on_bad_lines='skip')"
        )
    return "\n".join(blocks)


def _reload_after_restart(kc, cmd, drain):
    """Reload every registered dataset into a freshly (re)started kernel.

    Prefers the full `datasets` list (multi-file); falls back to the legacy
    single `dataset_path` loaded as `df`.
    """
    code = _build_reload_code(cmd.get("datasets"))
    if not code and cmd.get("dataset_path"):
        esc = cmd["dataset_path"].replace("\\", "\\\\")
        code = (f"try:\n    df = pd.read_csv(r'{esc}')\n"
                f"except Exception:\n    df = pd.read_csv(r'{esc}', encoding='latin-1', on_bad_lines='skip')")
    if code:
        try:
            mid = kc.execute(code)
            drain(mid, timeout=60)
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════
# Worker process — runs in a child process, owns the ZMQ connection
# ═══════════════════════════════════════════════════════════════════════

def _kernel_worker(cmd_queue: mp.Queue, result_queue: mp.Queue):
    """Child process that owns the Jupyter kernel and ZMQ sockets.

    Reads commands from cmd_queue, executes them, puts results on result_queue.
    If ZMQ crashes this process, the parent (server) stays alive.
    """
    import queue as stdlib_queue
    from jupyter_client import KernelManager as KM

    km = None
    kc = None

    def _start():
        nonlocal km, kc
        _cleanup()
        km = KM(kernel_name="python3")
        km.start_kernel()
        kc = km.client()
        kc.start_channels()
        kc.wait_for_ready(timeout=60)
        # Flush stale messages
        deadline = time.time() + 1.0
        while time.time() < deadline:
            try:
                kc.get_iopub_msg(timeout=0.1)
            except stdlib_queue.Empty:
                break
            except Exception:
                continue
        # Setup imports
        msg_id = kc.execute(SETUP_CODE)
        _drain(msg_id, timeout=30)

    def _cleanup():
        nonlocal km, kc
        if kc:
            try:
                kc.stop_channels()
            except Exception:
                pass
            kc = None
        if km:
            try:
                if km.is_alive():
                    km.shutdown_kernel(now=True)
            except Exception:
                pass
            km = None

    def _drain(msg_id, timeout=120):
        """Drain IOPub messages for msg_id, return result dict."""
        stdout_parts = []
        stderr_parts = []
        plots = []
        tables = []
        error = None
        success = True
        deadline = time.time() + timeout

        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                return {
                    "success": False, "stdout": "".join(stdout_parts),
                    "stderr": "".join(stderr_parts), "error": "Execution timed out",
                    "plots": plots, "tables": tables,
                }
            try:
                msg = kc.get_iopub_msg(timeout=min(remaining, 5))
            except stdlib_queue.Empty:
                continue
            except (ValueError, KeyError):
                continue  # Stale message — skip
            except Exception:
                raise

            msg_type = msg["msg_type"]
            parent_id = msg["parent_header"].get("msg_id", "")
            if parent_id != msg_id:
                continue

            content = msg["content"]

            if msg_type == "stream":
                if content["name"] == "stdout":
                    stdout_parts.append(content["text"])
                elif content["name"] == "stderr":
                    stderr_parts.append(content["text"])
            elif msg_type in ("display_data", "execute_result"):
                data = content.get("data", {})
                if "image/png" in data:
                    plots.append(data["image/png"])
                if "text/html" in data:
                    html = data["text/html"]
                    if "<table" in html.lower():
                        tables.append(html)
                    else:
                        stdout_parts.append(html)
                elif "text/plain" in data and "image/png" not in data:
                    stdout_parts.append(data["text/plain"])
            elif msg_type == "error":
                success = False
                tb = "\n".join(content.get("traceback", []))
                tb = re.sub(r"\x1b\[[0-9;]*m", "", tb)
                error = tb
            elif msg_type == "status" and content.get("execution_state") == "idle":
                break

        return {
            "success": success,
            "stdout": "".join(stdout_parts).strip(),
            "stderr": "".join(stderr_parts).strip(),
            "error": error, "plots": plots, "tables": tables,
        }

    # ── Main loop ────────────────────────────────────────────────────
    try:
        _start()
        result_queue.put({"type": "ready"})
    except Exception as e:
        result_queue.put({"type": "error", "error": f"Kernel start failed: {e}"})
        return

    while True:
        try:
            cmd = cmd_queue.get(timeout=300)  # 5 min idle timeout
        except stdlib_queue.Empty:
            # Idle too long — shut down
            _cleanup()
            return

        action = cmd.get("action")

        if action == "shutdown":
            _cleanup()
            result_queue.put({"type": "shutdown_ok"})
            return

        elif action == "execute":
            code = cmd["code"]
            timeout = cmd.get("timeout", 120)
            try:
                if km is None or not km.is_alive():
                    _start()
                    _reload_after_restart(kc, cmd, _drain)
                    result_queue.put({
                        "type": "result",
                        "result": {
                            "success": False, "stdout": "", "stderr": "",
                            "error": "KERNEL_RESTART: Engine restarted. Variables may be lost.",
                            "plots": [], "tables": [], "kernel_restarted": True,
                        },
                    })
                    continue

                msg_id = kc.execute(code)
                result = _drain(msg_id, timeout=timeout)
                result["kernel_restarted"] = False
                result_queue.put({"type": "result", "result": result})
            except Exception as e:
                # ZMQ error — restart kernel
                try:
                    _start()
                    _reload_after_restart(kc, cmd, _drain)
                    result_queue.put({
                        "type": "result",
                        "result": {
                            "success": False, "stdout": "", "stderr": "",
                            "error": f"KERNEL_RESTART: Engine crashed and restarted. Original error: {e}",
                            "plots": [], "tables": [], "kernel_restarted": True,
                        },
                    })
                except Exception as e2:
                    result_queue.put({
                        "type": "result",
                        "result": {
                            "success": False, "stdout": "", "stderr": "",
                            "error": f"Kernel restart failed: {e2}",
                            "plots": [], "tables": [], "kernel_restarted": True,
                        },
                    })

        elif action == "introspect":
            try:
                msg_id = kc.execute(INTROSPECTION_CODE)
                result = _drain(msg_id, timeout=15)
                if result["success"] and result["stdout"]:
                    result_queue.put({"type": "introspect", "vars": json.loads(result["stdout"])})
                else:
                    result_queue.put({"type": "introspect", "vars": {}})
            except Exception:
                result_queue.put({"type": "introspect", "vars": {}})

        elif action == "verify":
            name = cmd["name"]
            try:
                msg_id = kc.execute(f"print(type({name}).__name__)")
                result = _drain(msg_id, timeout=10)
                exists = result["success"] and bool(result["stdout"].strip())
                result_queue.put({"type": "verify", "exists": exists})
            except Exception:
                result_queue.put({"type": "verify", "exists": False})

        elif action == "load_dataset":
            filepath = cmd["filepath"]
            var_name = cmd.get("var_name", "df")
            try:
                if km is None or not km.is_alive():
                    _start()
                escaped = filepath.replace("\\", "\\\\")
                code = f"""
_path = r'{escaped}'
{var_name} = None
for _enc in ['utf-8', 'latin-1', 'cp1252']:
    try:
        {var_name} = pd.read_csv(_path, encoding=_enc)
        break
    except UnicodeDecodeError:
        continue
    except Exception:
        try:
            {var_name} = pd.read_csv(_path, encoding=_enc, on_bad_lines='skip')
            print(f"⚠️ Some malformed rows were skipped ({{_enc}} encoding).")
            break
        except Exception:
            continue
if {var_name} is None:
    {var_name} = pd.read_csv(_path, encoding='latin-1', on_bad_lines='skip')
    print("⚠️ Loaded with latin-1 fallback; some rows may have been skipped.")
print(f"Dataset loaded as `{var_name}`: {{{var_name}.shape[0]}} rows, {{{var_name}.shape[1]}} columns")
print(f"Columns: {{', '.join({var_name}.columns.tolist())}}")
"""
                msg_id = kc.execute(code)
                result = _drain(msg_id, timeout=60)
                result["kernel_restarted"] = False
                result_queue.put({"type": "result", "result": result})
            except Exception as e:
                result_queue.put({
                    "type": "result",
                    "result": {
                        "success": False, "stdout": "", "stderr": "",
                        "error": f"Dataset load failed: {e}",
                        "plots": [], "tables": [], "kernel_restarted": False,
                    },
                })

        elif action == "load_dataset_as":
            # Same as load_dataset but with custom variable name
            filepath = cmd["filepath"]
            var_name = cmd.get("var_name", "df2")
            try:
                if km is None or not km.is_alive():
                    _start()
                escaped = filepath.replace("\\", "\\\\")
                code = f"""
_path = r'{escaped}'
{var_name} = None
for _enc in ['utf-8', 'latin-1', 'cp1252']:
    try:
        {var_name} = pd.read_csv(_path, encoding=_enc)
        break
    except UnicodeDecodeError:
        continue
    except Exception:
        try:
            {var_name} = pd.read_csv(_path, encoding=_enc, on_bad_lines='skip')
            print(f"⚠️ Some malformed rows were skipped ({{_enc}} encoding).")
            break
        except Exception:
            continue
if {var_name} is None:
    {var_name} = pd.read_csv(_path, encoding='latin-1', on_bad_lines='skip')
    print("⚠️ Loaded with latin-1 fallback; some rows may have been skipped.")
print(f"Dataset loaded as `{var_name}`: {{{var_name}.shape[0]}} rows, {{{var_name}.shape[1]}} columns")
print(f"Columns: {{', '.join({var_name}.columns.tolist())}}")
"""
                msg_id = kc.execute(code)
                result = _drain(msg_id, timeout=60)
                result["kernel_restarted"] = False
                result_queue.put({"type": "result", "result": result})
            except Exception as e:
                result_queue.put({
                    "type": "result",
                    "result": {
                        "success": False, "stdout": "", "stderr": "",
                        "error": f"Dataset load failed: {e}",
                        "plots": [], "tables": [], "kernel_restarted": False,
                    },
                })

        elif action == "reload_datasets":
            # Reload ALL registered datasets under their variable names (used on
            # kernel (re)start and session restore — multi-file safe).
            try:
                if km is None or not km.is_alive():
                    _start()
                code = _build_reload_code(cmd.get("datasets"))
                if code:
                    msg_id = kc.execute(code)
                    _drain(msg_id, timeout=90)
                result_queue.put({"type": "result", "result": {
                    "success": True, "stdout": "", "stderr": "", "error": None,
                    "plots": [], "tables": [], "kernel_restarted": False,
                }})
            except Exception as e:
                result_queue.put({"type": "result", "result": {
                    "success": False, "stdout": "", "stderr": "",
                    "error": f"Dataset reload failed: {e}",
                    "plots": [], "tables": [], "kernel_restarted": False,
                }})


# ═══════════════════════════════════════════════════════════════════════
# NotebookExecutor — runs in the server process, talks to worker via pipes
# ═══════════════════════════════════════════════════════════════════════

class NotebookExecutor:
    """Subprocess-isolated Jupyter kernel executor.

    The ZMQ connection lives in a child process. If libzmq crashes (fq.cpp),
    only the child dies — the FastAPI server stays alive and spawns a new worker.

    Construction is lazy — the worker subprocess starts on first use.
    """

    def __init__(self):
        self._worker: mp.Process | None = None
        self._cmd_q: mp.Queue | None = None
        self._result_q: mp.Queue | None = None
        self._dataset_path: str | None = None       # primary file (first) — legacy/df anchor
        self._datasets: list = []                    # all files: [{"filepath","var_name"}, ...]
        self._kernel_restarted: bool = False
        self._consecutive_crashes: int = 0
        self._crash_lock = threading.Lock()
        # Serializes the command round-trip on the shared cmd/result queue pair.
        # Callers are already serialized by a per-session asyncio lock, but that
        # invariant is external; this makes the executor safe on its own so two
        # concurrent commands can never read each other's result off the queue.
        self._io_lock = threading.Lock()

    def _register_dataset(self, filepath: str, var_name: str):
        """Track a (filepath, var_name) so it's reloaded on kernel (re)start."""
        if not self._dataset_path:
            self._dataset_path = filepath
        self._datasets = [d for d in self._datasets if d.get("var_name") != var_name]
        self._datasets.append({"filepath": filepath, "var_name": var_name})

    def set_datasets(self, datasets: list):
        """Register datasets for lazy reload (session restore) without loading now."""
        self._datasets = [
            {"filepath": d["filepath"], "var_name": d["var_name"]}
            for d in (datasets or [])
            if d.get("filepath") and d.get("var_name")
        ]
        if self._datasets and not self._dataset_path:
            self._dataset_path = self._datasets[0]["filepath"]

    def reload_all_datasets(self) -> dict:
        """Force-reload every registered dataset under its variable name."""
        datasets = self._datasets or (
            [{"filepath": self._dataset_path, "var_name": "df"}] if self._dataset_path else []
        )
        if not datasets:
            return {"success": False, "error": "no datasets registered"}
        resp = self._send_cmd({"action": "reload_datasets", "datasets": datasets}, timeout=120)
        return (resp or {}).get("result", {"success": False, "error": "reload failed"})

    def _ensure_worker(self):
        """Start the worker subprocess if not already running."""
        if self._worker is not None and self._worker.is_alive():
            return

        # Worker died or never started — spawn a new one
        if self._worker is not None:
            logger.warning("Worker process died (exit code %s), respawning...", self._worker.exitcode)
            with self._crash_lock:
                self._consecutive_crashes += 1
                if self._consecutive_crashes > MAX_CONSECUTIVE_RESTARTS:
                    raise RuntimeError(
                        f"Kernel has crashed {self._consecutive_crashes} times. "
                        "Please start a new session."
                    )

        self._cmd_q = mp.Queue()
        self._result_q = mp.Queue()
        self._worker = mp.Process(
            target=_kernel_worker,
            args=(self._cmd_q, self._result_q),
            daemon=True,
        )
        self._worker.start()

        # Wait for "ready" signal
        try:
            msg = self._result_q.get(timeout=90)
            if msg.get("type") == "ready":
                logger.info("Kernel worker started (PID %d)", self._worker.pid)
                # Reload ALL datasets under their var names (multi-file safe).
                if self._datasets or self._dataset_path:
                    datasets = self._datasets or [
                        {"filepath": self._dataset_path, "var_name": "df"}
                    ]
                    self._cmd_q.put({"action": "reload_datasets", "datasets": datasets})
                    self._result_q.get(timeout=90)  # consume the reload result
            else:
                logger.error("Kernel worker failed to start: %s", msg)
        except queue.Empty:
            logger.error("Kernel worker startup timed out")

    def _send_cmd(self, cmd: dict, timeout: int = WORKER_TIMEOUT) -> dict | None:
        """Send a command to the worker and wait for the response.

        Serialized via `_io_lock` so concurrent callers can't interleave their
        puts/gets on the shared queue pair and receive each other's results.
        """
        with self._io_lock:
            return self._send_cmd_locked(cmd, timeout)

    def _send_cmd_locked(self, cmd: dict, timeout: int = WORKER_TIMEOUT) -> dict | None:
        """Command round-trip. Must be called with `_io_lock` held.

        If the worker has crashed, respawn it and return a KERNEL_RESTART result.
        """
        self._ensure_worker()

        with self._crash_lock:
            crashes = self._consecutive_crashes
        if crashes > MAX_CONSECUTIVE_RESTARTS:
            return {
                "type": "result",
                "result": {
                    "success": False, "stdout": "", "stderr": "",
                    "error": (
                        f"KERNEL_FATAL: The execution engine has crashed "
                        f"{self._consecutive_crashes} times. "
                        "Please start a new session."
                    ),
                    "plots": [], "tables": [], "kernel_restarted": True,
                },
            }

        # Attach datasets so the worker can reload ALL files after an internal
        # restart (falls back to the single primary path for legacy state).
        if self._datasets:
            cmd["datasets"] = self._datasets
        elif self._dataset_path:
            cmd["dataset_path"] = self._dataset_path

        try:
            self._cmd_q.put(cmd)
            response = self._result_q.get(timeout=timeout)
            # Successful round-trip — reset crash counter
            with self._crash_lock:
                self._consecutive_crashes = 0
            return response
        except queue.Empty:
            # Worker might have crashed during execution
            if self._worker and not self._worker.is_alive():
                logger.error("Worker crashed during execution (exit code %s)", self._worker.exitcode)
                self._worker = None
                with self._crash_lock:
                    self._consecutive_crashes += 1
                return {
                    "type": "result",
                    "result": {
                        "success": False, "stdout": "", "stderr": "",
                        "error": "KERNEL_RESTART: Execution engine crashed. Variables may be lost.",
                        "plots": [], "tables": [], "kernel_restarted": True,
                    },
                }
            # Worker alive but timed out
            return {
                "type": "result",
                "result": {
                    "success": False, "stdout": "", "stderr": "",
                    "error": "Execution timed out",
                    "plots": [], "tables": [], "kernel_restarted": False,
                },
            }

    # ── Public API (same interface as before) ────────────────────────

    def execute_cell(self, code: str, timeout: int = 120) -> dict:
        """Execute code in the kernel. Returns structured result dict."""
        # ── Defense-in-depth: validate code even if tools.py didn't ──
        from guardrails.code_validator import validate_code
        validation = validate_code(code)
        if not validation.allowed:
            return {
                "success": False, "stdout": "", "stderr": "",
                "error": f"CODE BLOCKED: {validation.blocked_reason}",
                "plots": [], "tables": [], "kernel_restarted": False,
            }

        self._kernel_restarted = False
        code = _strip_plt_close(code)
        resp = self._send_cmd({"action": "execute", "code": code, "timeout": timeout}, timeout=timeout + 30)
        if resp and resp.get("type") == "result":
            result = resp["result"]
            self._kernel_restarted = result.get("kernel_restarted", False)
            return result
        return {
            "success": False, "stdout": "", "stderr": "",
            "error": "Worker communication failed",
            "plots": [], "tables": [], "kernel_restarted": True,
        }

    def introspect_variables(self) -> dict:
        """Run introspection and return {name: {type, shape}}."""
        resp = self._send_cmd({"action": "introspect"}, timeout=20)
        if resp and resp.get("type") == "introspect":
            return resp.get("vars", {})
        return {}

    def verify_variable(self, name: str) -> bool:
        """Check if a variable exists in the kernel."""
        resp = self._send_cmd({"action": "verify", "name": name}, timeout=15)
        if resp and resp.get("type") == "verify":
            return resp.get("exists", False)
        return False

    def load_dataset(self, filepath: str):
        """Load a CSV into the kernel as `df`."""
        self._register_dataset(filepath, "df")
        resp = self._send_cmd({"action": "load_dataset", "filepath": filepath}, timeout=90)
        if resp and resp.get("type") == "result":
            return resp["result"]
        return {
            "success": False, "stdout": "", "stderr": "",
            "error": "Failed to load dataset",
            "plots": [], "tables": [], "kernel_restarted": False,
        }

    def load_dataset_as(self, filepath: str, var_name: str):
        """Load a CSV into the kernel with a custom variable name."""
        # Track every file so all reload under their var names on restart.
        self._register_dataset(filepath, var_name)
        resp = self._send_cmd({
            "action": "load_dataset_as",
            "filepath": filepath,
            "var_name": var_name,
        }, timeout=90)
        if resp and resp.get("type") == "result":
            return resp["result"]
        return {
            "success": False, "stdout": "", "stderr": "",
            "error": f"Failed to load dataset as {var_name}",
            "plots": [], "tables": [], "kernel_restarted": False,
        }

    def shutdown(self):
        """Shut down the worker subprocess and kernel."""
        if self._worker and self._worker.is_alive():
            try:
                self._cmd_q.put({"action": "shutdown"})
                self._worker.join(timeout=10)
            except Exception:
                pass
            if self._worker.is_alive():
                self._worker.terminate()
        self._worker = None

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass
