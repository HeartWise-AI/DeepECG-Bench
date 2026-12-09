"""The result type of the agent-facing commands (``doctor``, ``dry-run``, ``card``, ``new-model``, ``skill``).

Each command returns a :class:`Report`: named checks with a status, a few result values and the next commands. It is
printed as text, or as one JSON object with ``--json`` so that a coding agent can act on it. Reports hold aggregates
only (counts, hashes, timings, file names), never rows of the dataset.
"""

from __future__ import annotations

import json
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Status = Literal["pass", "warn", "fail", "info"]

#: Exit code of a command whose report has a failed check.
EXIT_FAILED = 1


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str


@dataclass
class Report:
    command: str
    checks: list[Check] = field(default_factory=list)
    values: dict[str, Any] = field(default_factory=dict)
    next: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(c.status == "fail" for c in self.checks)

    def add(self, name: str, status: Status, detail: str) -> None:
        self.checks.append(Check(name, status, detail))

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "ok": self.ok,
            "checks": [asdict(c) for c in self.checks],
            **self.values,
            "next": self.next,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1, default=str)

    def to_text(self) -> str:
        lines = [f"[{c.status.upper()}] {c.name}: {c.detail}" for c in self.checks]
        lines.append(f"\n{self.command}: {'OK' if self.ok else 'FAILED'}")
        if self.next:
            lines += ["", "Next:", *(f"  {step}" for step in self.next)]
        return "\n".join(lines)


def describe_error(exc: BaseException, frames: int = 3) -> str:
    """The exception and the last frames of its traceback (file:line in function), for a failed check."""
    tb = traceback.extract_tb(exc.__traceback__)[-frames:]
    where = "; ".join(f"{Path(f.filename).name}:{f.lineno} in {f.name}" for f in tb)
    return f"{type(exc).__name__}: {exc}" + (f" (at {where})" if where else "")
