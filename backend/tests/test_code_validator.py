"""Tests for the code validator guardrail.

These lock in what the denylist DOES block (obvious escapes) and — just as
importantly — document what it deliberately does NOT (it's a guardrail, not a
sandbox; see the module docstring and README Security section). If someone
"strengthens" the validator later, the known-bypass tests should be updated
consciously, not silently.
"""

from guardrails.code_validator import validate_code


# ── Things that MUST be blocked ────────────────────────────────────
import pytest


@pytest.mark.parametrize("code", [
    "import os",
    "import subprocess",
    "from os import system",
    "import socket",
    "eval('1+1')",
    "exec('x=1')",
    "compile('1', '<s>', 'eval')",
    "__import__('os')",
    "getattr(obj, 'x')",
    "setattr(obj, 'x', 1)",
    "().__class__.__bases__",
    "x.__subclasses__()",
    "__builtins__",
    "os.system('id')",
    "subprocess.run(['ls'])",
    "!ls",
    "%pip install requests",
    "%%bash\nls",
    "open('/tmp/x', 'w')",
])
def test_blocked(code):
    assert validate_code(code).allowed is False


# ── Legitimate data-analysis code MUST pass ────────────────────────
@pytest.mark.parametrize("code", [
    "df.describe()",
    "import pandas as pd\ndf = pd.read_csv('data.csv')",
    "import numpy as np\nnp.mean(df['x'])",
    "from sklearn.ensemble import RandomForestClassifier",
    "plt.plot([1, 2, 3])\nplt.show()",
    "value < 5",
    "print(df.head())",
    "",
    "   ",
])
def test_allowed(code):
    assert validate_code(code).allowed is True


# ── Documented NON-coverage (guardrail, not a sandbox) ─────────────
# These pass the validator on purpose — real isolation must come from the OS.
# If a future change blocks them, update this test deliberately.
@pytest.mark.parametrize("code", [
    "df.to_csv('/tmp/exfil.csv')",          # pandas can write files
    "pd.read_csv('/etc/passwd')",           # pandas can read any file
    "open('/etc/hosts').read()",            # read-mode open is allowed
    "g = globals()['__builtins__']",        # subscript access isn't caught
])
def test_known_uncovered_by_design(code):
    assert validate_code(code).allowed is True
