"""ExecutionLedger — mirrors live kernel variables outside the kernel.

When the Jupyter kernel restarts (ZMQ errors, crashes), all in-kernel state
is lost.  The ledger maintains a Python-side record of every variable the
agent has created so that:

1. Agent prompts always know what variables exist (no blind NameErrors).
2. After a kernel restart, variables can be replayed from stored code.

The ledger holds ONLY this live-kernel mirror — it tracks a live external
resource (the kernel process) and is persisted per-session in the app DB
(`ledger_json`). Logical pipeline memory (completed stages, summaries, and
findings) lives in the LangGraph checkpointer (see `agent/state.py`) so it
rolls back with backward navigation and survives crashes transactionally.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Baseline names that are always present after SETUP_CODE — never track these.
_BASELINE_NAMES = frozenset({
    "pd", "np", "plt", "sns", "matplotlib", "seaborn", "warnings",
    "In", "Out", "get_ipython", "exit", "quit", "open",
    "copyright", "credits", "license", "display",
})


@dataclass
class ArtifactRecord:
    """One tracked variable in the kernel."""

    name: str
    type_name: str  # e.g. "DataFrame", "ndarray", "StandardScaler"
    stage: str  # pipeline stage that created it
    creation_code: str  # code cell that last assigned this variable
    shape: str = ""  # e.g. "(800, 15)" for arrays/dataframes
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "type_name": self.type_name,
            "stage": self.stage,
            "creation_code": self.creation_code,
            "shape": self.shape,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ArtifactRecord":
        return cls(
            name=d["name"],
            type_name=d.get("type_name", ""),
            stage=d.get("stage", ""),
            creation_code=d.get("creation_code", ""),
            shape=d.get("shape", ""),
            created_at=d.get("created_at", ""),
        )


class ExecutionLedger:
    """Mirrors the live kernel's variables (for prompts + restart recovery)."""

    def __init__(self):
        self.artifacts: dict[str, ArtifactRecord] = {}

    # ── Recording ────────────────────────────────────────────────────

    def update_from_introspection(
        self, var_info: dict[str, dict], code: str, stage: str
    ):
        """Update the ledger after a successful code execution.

        Parameters
        ----------
        var_info : dict
            ``{name: {"type": "DataFrame", "shape": "(800,15)"}, ...}``
            from the kernel introspection snippet.
        code : str
            The code cell that was just executed.
        stage : str
            Current pipeline stage.
        """
        for name, info in var_info.items():
            if name in _BASELINE_NAMES or name.startswith("_"):
                continue
            existing = self.artifacts.get(name)
            new_type = info.get("type", "")
            new_shape = info.get("shape", "")

            if existing is None or existing.type_name != new_type or existing.shape != new_shape:
                # New or changed variable — record the code that created/changed it
                self.artifacts[name] = ArtifactRecord(
                    name=name,
                    type_name=new_type,
                    stage=stage,
                    creation_code=code,
                    shape=new_shape,
                )

        # Remove artifacts that disappeared from the kernel
        kernel_names = set(var_info.keys())
        lost = [n for n in self.artifacts if n not in kernel_names and n not in _BASELINE_NAMES]
        for n in lost:
            del self.artifacts[n]

    # ── Context for Agent Prompts ────────────────────────────────────

    def artifacts_context_str(self) -> str:
        """Text block listing the variables currently live in the kernel.

        Logical pipeline context (completed stages, summaries, findings) is
        assembled separately from checkpointed state — see
        `agent.common.build_execution_context`.
        """
        if not self.artifacts:
            return ""
        lines = ["Available variables in kernel:"]
        for art in self.artifacts.values():
            shape_str = f" {art.shape}" if art.shape else ""
            lines.append(f"  - {art.name}: {art.type_name}{shape_str}")
        return "\n".join(lines)

    # ── Kernel Restart Recovery ──────────────────────────────────────

    def replay_artifacts(self, executor) -> tuple[list[str], list[str]]:
        """Replay creation code after a kernel restart.

        Returns (recovered, lost) — lists of variable names.
        """
        recovered: list[str] = []
        lost: list[str] = []

        # Skip 'df' — the executor already reloads the dataset
        artifacts_to_replay = [
            art for art in self.artifacts.values() if art.name != "df"
        ]

        for art in artifacts_to_replay:
            try:
                result = executor.execute_cell(art.creation_code, timeout=60)
                if result["success"]:
                    recovered.append(art.name)
                else:
                    lost.append(art.name)
                    logger.warning(
                        "Failed to recover artifact %s: %s",
                        art.name,
                        result.get("error", "unknown"),
                    )
            except Exception as e:
                lost.append(art.name)
                logger.warning("Exception recovering artifact %s: %s", art.name, e)

        # Remove lost artifacts from ledger
        for name in lost:
            self.artifacts.pop(name, None)

        if recovered:
            logger.info("Recovered %d artifacts: %s", len(recovered), recovered)
        if lost:
            logger.info("Lost %d artifacts: %s", len(lost), lost)

        return recovered, lost

    # ── Serialization ────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "artifacts": {n: a.to_dict() for n, a in self.artifacts.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExecutionLedger":
        # Ignores any legacy logical keys (stage_summaries/completed_stages/
        # stage_findings) left in older persisted rows — those now live in the
        # checkpointer.
        ledger = cls()
        for name, art_dict in d.get("artifacts", {}).items():
            ledger.artifacts[name] = ArtifactRecord.from_dict(art_dict)
        return ledger

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, s: str) -> "ExecutionLedger":
        if not s:
            return cls()
        try:
            return cls.from_dict(json.loads(s))
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning("Failed to deserialize ledger: %s", e)
            return cls()
