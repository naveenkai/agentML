"""Code allow/block list — runs against every LLM-generated cell.

This is the first line of defense before the Jupyter kernel sees any
code. Called from `agent/tools.py` (primary) and again inside the
executor's `execute_cell` (defense in depth in case a future code path
forgets the upstream check).

Three layers of inspection:

  1. Regex — catches things that wouldn't parse as Python at the AST
     level (`!ls`, `%pip`, `%%bash`, `open(..., "w")` strings)

  2. AST walk — for every node, check:
       _check_imports     blocks `import os`, `from subprocess import …`
       _check_calls       blocks `eval()`, `exec()`, `__import__()`,
                          `getattr/setattr/delattr` (indirect access)
       _check_attributes  blocks `os.system`, `subprocess.run`, etc.

  3. AST deep scan (`_check_evasion`) — blocks introspection escapes:
       `obj.__class__`, `obj.__subclasses__`, `__builtins__`

Returns `ValidationResult(allowed, blocked_reason, blocked_pattern)`.
"""

import ast
import re
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of code validation."""
    allowed: bool
    blocked_reason: str = ""
    blocked_pattern: str = ""


# ── Blocked imports (top-level module names) ────────────────
BLOCKED_MODULES = frozenset({
    # System access
    "os", "sys", "subprocess", "shutil", "pathlib",
    "signal", "ctypes", "multiprocessing", "threading",
    # Network access
    "requests", "urllib", "httpx", "http", "socket",
    "aiohttp", "websockets", "ftplib", "smtplib",
    "xmlrpc", "paramiko",
    # Code execution / introspection
    "importlib", "runpy", "code", "codeop", "compileall",
    "py_compile",
    # File / IO beyond data analysis
    "tempfile", "glob", "fnmatch", "zipfile", "tarfile",
    "gzip", "bz2", "lzma",
    # Package management
    "pip", "setuptools", "distutils", "ensurepip",
    # Dangerous stdlib
    "pickle", "shelve", "marshal",
    "webbrowser",
})

# ── Blocked built-in function names ─────────────────────────
BLOCKED_BUILTINS = frozenset({
    "eval", "exec", "compile",
    "__import__",
    "breakpoint",
    "exit", "quit",
})

# ── Functions that enable indirect access (evasion vectors) ──
BLOCKED_INDIRECT_CALLS = frozenset({
    "getattr", "setattr", "delattr",
})

# ── Blocked attribute chains (object, attr) ─────────────────
BLOCKED_ATTR_CHAINS = [
    ("os", "system"), ("os", "popen"), ("os", "execl"),
    ("os", "execle"), ("os", "execlp"), ("os", "execlpe"),
    ("os", "execv"), ("os", "execvp"), ("os", "execvpe"),
    ("os", "spawnl"), ("os", "spawnle"), ("os", "spawnlp"),
    ("os", "fork"), ("os", "kill"), ("os", "killpg"),
    ("os", "remove"), ("os", "unlink"), ("os", "rmdir"),
    ("os", "rename"), ("os", "makedirs"), ("os", "mkdir"),
    ("os", "environ"),
    ("shutil", "rmtree"), ("shutil", "move"), ("shutil", "copy"),
    ("shutil", "copy2"), ("shutil", "copytree"),
    ("subprocess", "run"), ("subprocess", "call"),
    ("subprocess", "Popen"), ("subprocess", "check_output"),
    ("subprocess", "check_call"), ("subprocess", "getoutput"),
    ("sys", "exit"), ("sys", "path"),
]

# ── Regex patterns for non-AST-parseable threats ────────────
REGEX_BLOCKS = [
    (r"^\s*!", "Shell escape commands (!) are not allowed"),
    (r"^\s*%pip\b", "%pip magic is not allowed"),
    (r"^\s*%conda\b", "%conda magic is not allowed"),
    (r"^\s*%%bash\b", "%%bash magic is not allowed"),
    (r"^\s*%%sh\b", "%%sh magic is not allowed"),
    (r"^\s*%%script\b", "%%script magic is not allowed"),
    (r"^\s*%%system\b", "%%system magic is not allowed"),
    (r"__import__\s*\(", "__import__() is not allowed"),
    (r"""open\s*\([^)]*['\"][waxWAX][+btBT]*['\"]""",
     "Writing files via open() is not allowed. Use pandas for data output."),
]


def validate_code(code: str) -> ValidationResult:
    """Validate Python code against the block-list.

    Returns ValidationResult with allowed=True if safe, or allowed=False
    with a reason and the blocked pattern.
    """
    if not code or not code.strip():
        return ValidationResult(allowed=True)

    # ── Layer 1: Regex checks (magics, shell escapes) ──
    for line in code.split("\n"):
        for pattern, reason in REGEX_BLOCKS:
            if re.search(pattern, line):
                logger.warning("Code blocked by regex: %s | line: %s",
                               reason, line.strip()[:100])
                return ValidationResult(
                    allowed=False,
                    blocked_reason=reason,
                    blocked_pattern=line.strip()[:200],
                )

    # ── Layer 2: AST-based checks ──
    try:
        tree = ast.parse(code)
    except SyntaxError:
        # Let the kernel handle SyntaxErrors — not a security issue
        return ValidationResult(allowed=True)

    for node in ast.walk(tree):
        result = _check_imports(node)
        if result:
            return result

        result = _check_calls(node)
        if result:
            return result

        result = _check_attributes(node)
        if result:
            return result

        result = _check_evasion(node)
        if result:
            return result

    return ValidationResult(allowed=True)


def _check_imports(node: ast.AST) -> ValidationResult | None:
    """Check import statements against the block-list."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            top_module = alias.name.split(".")[0]
            if top_module in BLOCKED_MODULES:
                return ValidationResult(
                    allowed=False,
                    blocked_reason=(
                        f"Importing '{alias.name}' is not allowed. "
                        f"For data analysis, use pandas, numpy, sklearn, "
                        f"matplotlib, seaborn, or scipy."
                    ),
                    blocked_pattern=f"import {alias.name}",
                )
    elif isinstance(node, ast.ImportFrom):
        if node.module:
            top_module = node.module.split(".")[0]
            if top_module in BLOCKED_MODULES:
                return ValidationResult(
                    allowed=False,
                    blocked_reason=(
                        f"Importing from '{node.module}' is not allowed. "
                        f"For data analysis, use pandas, numpy, sklearn, "
                        f"matplotlib, seaborn, or scipy."
                    ),
                    blocked_pattern=f"from {node.module} import ...",
                )
    return None


def _check_calls(node: ast.AST) -> ValidationResult | None:
    """Check function calls for blocked built-ins and indirect access functions."""
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            if node.func.id in BLOCKED_BUILTINS:
                return ValidationResult(
                    allowed=False,
                    blocked_reason=(
                        f"Calling '{node.func.id}()' is not allowed. "
                        f"This function can execute arbitrary code."
                    ),
                    blocked_pattern=f"{node.func.id}()",
                )
            if node.func.id in BLOCKED_INDIRECT_CALLS:
                return ValidationResult(
                    allowed=False,
                    blocked_reason=(
                        f"Calling '{node.func.id}()' is not allowed. "
                        f"It can bypass security checks via indirect attribute access."
                    ),
                    blocked_pattern=f"{node.func.id}()",
                )
    return None


def _check_attributes(node: ast.AST) -> ValidationResult | None:
    """Check attribute access chains (e.g., os.system, subprocess.run)."""
    if isinstance(node, ast.Attribute):
        chain = _get_attr_chain(node)
        if len(chain) >= 2:
            for blocked_obj, blocked_attr in BLOCKED_ATTR_CHAINS:
                if chain[0] == blocked_obj and chain[1] == blocked_attr:
                    full = ".".join(chain[:2])
                    return ValidationResult(
                        allowed=False,
                        blocked_reason=(
                            f"Accessing '{full}' is not allowed. "
                            f"This operation could access the filesystem or system."
                        ),
                        blocked_pattern=full,
                    )
    return None


def _get_attr_chain(node: ast.Attribute) -> list[str]:
    """Recursively extract the attribute chain from an AST node."""
    chain = [node.attr]
    current = node.value
    while isinstance(current, ast.Attribute):
        chain.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        chain.append(current.id)
    chain.reverse()
    return chain


def _check_evasion(node: ast.AST) -> ValidationResult | None:
    """Detect introspection/escape-hatch access in the AST.

    Catches:
    - Dunder attribute access: obj.__class__, obj.__subclasses__, etc.
      (with a small allow-list for benign dunders like __len__/__str__)
    - builtins access by name: __builtins__

    NOTE: this does not attempt to catch value-obfuscation tricks such as
    chr()-concatenation or ''.join(chr(...)) that build a blocked name at
    runtime — the AST can't resolve those statically. This validator is a
    guardrail against careless/obvious escapes, not a sandbox; real isolation
    must come from the OS (container/non-root/no-egress). See the module
    docstring and the project README's Security section.
    """
    # Block access to dunder attributes (introspection/escape hatches)
    if isinstance(node, ast.Attribute):
        if (node.attr.startswith("__") and node.attr.endswith("__")
                and node.attr not in ("__len__", "__str__", "__repr__",
                                       "__name__", "__doc__", "__init__")):
            return ValidationResult(
                allowed=False,
                blocked_reason=(
                    f"Accessing dunder attribute '{node.attr}' is not allowed. "
                    f"This can be used to escape the sandbox."
                ),
                blocked_pattern=f".{node.attr}",
            )

    # Block __builtins__ access by name
    if isinstance(node, ast.Name) and node.id == "__builtins__":
        return ValidationResult(
            allowed=False,
            blocked_reason="Accessing '__builtins__' is not allowed.",
            blocked_pattern="__builtins__",
        )

    return None
