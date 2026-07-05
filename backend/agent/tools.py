"""The only tool any agent can call: `execute_code`.

`execute_code` is a module-level LangChain tool (one instance shared by every
session and by the single app-wide compiled graph). It resolves which session
to run against from the injected `RunnableConfig`
(`config["configurable"]["session_id"]`), so no per-session closure is needed.

It uses the `content_and_artifact` response format:

  - the *content* (a truncated text summary, bounded by MAX_LLM_OUTPUT_CHARS)
    is what the LLM sees, so it never burns tokens on huge tables;
  - the *artifact* (the full structured result: plots, tables, stdout, error)
    rides along on the resulting `ToolMessage.artifact` so the streaming layer
    can emit rich events to the frontend — no `session._last_tool_results`
    side-channel required.

The steps are:

  1. Validate the proposed code against `guardrails.code_validator`
     (blocks os/sys/eval/etc — see code_validator.py for the full list)
  2. Dispatch to the session's `NotebookExecutor` (a subprocess-isolated
     Jupyter kernel — see executor/notebook.py)
  3. Handle fatal kernel errors and kernel-restart recovery
  4. Update the session's ExecutionLedger via kernel introspection

`run_code(session_id, code)` exposes the same machinery to the debate node,
which runs fixed code templates outside the react loop.

This file does NOT contain the kernel — that lives in executor/notebook.py.
"""

# ── stdlib ─────────────────────────────────────────────────────────
import logging
import re

# ── LangChain tool decorator + config injection ────────────────────
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field, model_validator

# ── Internal: session state + code validation ──────────────────────
from utils.session_manager import get_session
from guardrails.code_validator import validate_code

logger = logging.getLogger(__name__)

# Matches a shell heredoc body, e.g.  python - << 'PY' \n <code> \n PY
_HEREDOC_RE = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?\s*\n(.*?)\n\s*\1\b", re.DOTALL)


def _extract_python_source(val) -> str:
    """Best-effort recovery of raw Python from a mis-shaped tool argument.

    Weaker LLMs sometimes call `execute_code` as if it were a shell tool —
    passing an argv list like ``['bash', '-lc', "python - << 'PY' ... PY"]``
    or a command string instead of plain Python. We unwrap those so the
    kernel still receives runnable Python.
    """
    if isinstance(val, (list, tuple)):
        # argv form — the actual script is usually the longest string element.
        strs = [str(x) for x in val if isinstance(x, str)]
        text = max(strs, key=len) if strs else " ".join(str(x) for x in val)
    else:
        text = str(val)

    # If wrapped in a heredoc (python - << 'PY' ... PY), pull out the body.
    m = _HEREDOC_RE.search(text)
    if m:
        return m.group(2).strip("\n")
    return text


class ExecuteCodeInput(BaseModel):
    """Argument schema for `execute_code`.

    The public field is a single `code` string. A pre-validator tolerates
    common mistakes (alternate key names, argv lists, heredoc wrappers) and
    normalizes them to `code`, so a mis-shaped tool call doesn't hard-fail
    with a "field required" error and loop.
    """

    code: str = Field(
        default="",
        description=(
            "Raw Python source to execute in the persistent Jupyter kernel. "
            "Plain Python ONLY — do not wrap it in bash/shell, a command "
            "array, or a heredoc."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_code(cls, data):
        if not isinstance(data, dict):
            return data
        code = data.get("code")
        if isinstance(code, str) and code.strip():
            if "<<" in code and "python" in code.lower():
                data["code"] = _extract_python_source(code)
            return data
        if isinstance(code, (list, tuple)):
            data["code"] = _extract_python_source(code)
            return data
        # `code` missing/empty — recover from common alternate keys.
        for key in ("script", "python", "source", "command", "cmd", "shell", "bash"):
            if data.get(key):
                data["code"] = _extract_python_source(data[key])
                break
        return data

# Maximum characters in the text returned to the LLM.
# The full (untruncated) result rides along as the ToolMessage artifact.
MAX_LLM_OUTPUT_CHARS = 3000

# Neutral "rich result" shape the frontend understands.
def _empty_result(success: bool, stdout: str = "", stderr: str = "", error=None) -> dict:
    return {
        "success": success,
        "stdout": stdout,
        "stderr": stderr,
        "error": error,
        "plots": [],
        "tables": [],
    }


def _truncate_for_llm(text: str) -> str:
    """Truncate long tool output so the LLM doesn't burn tokens on huge tables."""
    if len(text) <= MAX_LLM_OUTPUT_CHARS:
        return text
    half = MAX_LLM_OUTPUT_CHARS // 2
    return (
        text[:half]
        + f"\n\n... [{len(text) - MAX_LLM_OUTPUT_CHARS} characters truncated] ...\n\n"
        + text[-half:]
    )


def _run_code_impl(session_id: str, code: str) -> tuple[str, dict]:
    """Core execution path shared by the tool and the debate node.

    Returns ``(llm_text, rich_result)`` where ``llm_text`` is the truncated
    text for the model and ``rich_result`` is the full structured result for
    the frontend (also used as the tool artifact).
    """
    # ── Guardrail: validate code before execution ──
    validation = validate_code(code)
    if not validation.allowed:
        blocked_msg = (
            f"CODE BLOCKED: {validation.blocked_reason}\n"
            f"Blocked pattern: {validation.blocked_pattern}\n\n"
            f"Please rewrite your code using only data analysis libraries "
            f"(pandas, numpy, sklearn, matplotlib, seaborn, scipy)."
        )
        return blocked_msg, _empty_result(False, error=blocked_msg)

    session = get_session(session_id)
    if not session or not session.executor:
        msg = "Error: No active session or kernel found."
        return msg, _empty_result(False, error=msg)

    result = session.executor.execute_cell(code)

    # ── Handle fatal kernel failure (stop retrying) ───────
    if result.get("error") and "KERNEL_FATAL" in result.get("error", ""):
        return result["error"], result

    # ── Handle kernel restart ──────────────────────────────
    if result.get("kernel_restarted") and result.get("error") and "KERNEL_RESTART" in result["error"]:
        return _handle_kernel_restart(session, code, result), result

    # ── Build text response for the LLM ───────────────────
    parts = []
    if result["stdout"]:
        parts.append(result["stdout"])
    if result["tables"]:
        parts.append(f"[{len(result['tables'])} table(s) rendered]")
    if result["plots"]:
        parts.append(f"[{len(result['plots'])} plot(s) rendered]")
    if result["error"]:
        parts.append(f"ERROR:\n{result['error']}")
    if not parts:
        parts.append(
            "Code executed successfully (no output)."
            if result["success"] else
            "Code execution failed with no output."
        )

    # ── Post-execution introspection ──────────────────────
    if result["success"] and session.ledger:
        _update_ledger(session, code)

    return _truncate_for_llm("\n".join(parts)), result


def run_code(session_id: str, code: str) -> tuple[str, dict]:
    """Execute code for a session and return ``(llm_text, rich_result)``.

    Public helper for callers outside the react loop (e.g. the debate node).
    """
    try:
        text, artifact = _run_code_impl(session_id, code)
    except Exception as e:
        logger.exception("run_code failed")
        msg = f"ERROR: Tool execution failed: {e}"
        text, artifact = msg, _empty_result(False, error=msg)
    # Carry the executed source ON the result artifact so the streaming layer can
    # always show the code, without relying on tool_call_id matching across two
    # separate stream events (which is flaky with some model providers).
    if isinstance(artifact, dict):
        artifact["code"] = code
    return text, artifact


@tool("execute_code", args_schema=ExecuteCodeInput, response_format="content_and_artifact")
def execute_code(code: str, config: RunnableConfig) -> tuple[str, dict]:
    """Execute Python code in the Jupyter kernel.

    The kernel has pandas, numpy, sklearn, matplotlib, seaborn pre-imported.
    The user's dataset is loaded as `df`.

    Use print() to display text output.
    Use plt.show() to render matplotlib/seaborn plots.

    IMPORTANT: pass ONLY raw Python source as the `code` argument. This is NOT
    a shell — do not use bash/shell commands, a command array, `python - << EOF`
    heredocs, or `!`/`%` magics. Just write the Python you want to run, e.g.
    code="import pandas as pd; print(df.head())".

    Args:
        code: Raw Python source to execute.

    Returns:
        Execution output including stdout, errors, and signals for captured plots/tables.
    """
    session_id = (config or {}).get("configurable", {}).get("session_id", "")
    if not session_id:
        msg = "Error: No session bound to this execution."
        return msg, _empty_result(False, error=msg)
    if not code or not code.strip():
        msg = (
            "No Python code received. Call execute_code with a single argument "
            "`code` containing raw Python source — for example: "
            'code="print(df.shape)". Do not pass bash/shell commands or a command array.'
        )
        return msg, _empty_result(False, error=msg)
    return run_code(session_id, code)


def _update_ledger(session, code: str):
    """Run kernel introspection and update the session's ExecutionLedger."""
    try:
        var_info = session.executor.introspect_variables()
        if var_info:
            stage = session.current_stage or "unknown"
            session.ledger.update_from_introspection(var_info, code, stage)
    except Exception as e:
        logger.warning("Ledger introspection failed: %s", e)


def _handle_kernel_restart(session, code: str, result: dict) -> str:
    """Handle a kernel restart: replay artifacts from ledger, report status."""
    # Validate the uploaded datasets reloaded under their var names (multi-file).
    var_names = list(session.var_names) if getattr(session, "var_names", None) else ["df"]
    data_label = ", ".join(var_names)

    def _all_loaded() -> bool:
        try:
            return all(session.executor.verify_variable(v) for v in var_names)
        except Exception:
            return False

    data_ok = _all_loaded()
    if not data_ok:
        # Datasets failed to reload — force a reload of every file, then re-check.
        try:
            session.executor.reload_all_datasets()
            data_ok = _all_loaded()
        except Exception as e:
            logger.warning("Failed to re-reload datasets: %s", e)

    if not session.ledger or not session.ledger.artifacts:
        data_status = (f"The dataset(s) ({data_label}) have been reloaded." if data_ok
                       else f"WARNING: Dataset(s) ({data_label}) failed to reload.")
        return (
            f"KERNEL RESTART: The code execution engine crashed and was restarted. "
            f"{data_status} No other variables were tracked. "
            f"Please re-execute any code needed to recreate your variables."
        )

    # Attempt to replay tracked artifacts
    recovered, lost = session.ledger.replay_artifacts(session.executor)

    parts = ["KERNEL RESTART: The code execution engine crashed and was restarted."]
    if data_ok:
        parts.append(f"The dataset(s) ({data_label}) have been automatically reloaded.")
    else:
        parts.append(f"WARNING: Dataset(s) ({data_label}) failed to reload — you may need to re-upload.")

    if recovered:
        parts.append(f"Recovered variables: {', '.join(recovered)}")
    if lost:
        parts.append(f"LOST variables (need re-creation): {', '.join(lost)}")

    parts.append("Your original code was NOT re-executed. Please retry it now.")

    # Re-run introspection to update ledger after recovery
    _update_ledger(session, "# kernel restart recovery")

    return "\n".join(parts)
