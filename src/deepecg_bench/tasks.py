"""Frozen task definitions (``tasks.yaml``) and their hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

TASKS_FILE = Path(__file__).with_name("tasks.yaml")


def content_hash(tasks: dict[str, Any]) -> str:
    """SHA-256 of the parsed task definitions (canonical JSON), so comments and layout do not change it."""
    canonical = json.dumps(tasks, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_tasks(path: str | Path | None = None) -> dict[str, Any]:
    """The task definitions, with their content hash under the key ``hash``."""
    tasks: dict[str, Any] = yaml.safe_load(Path(TASKS_FILE if path is None else path).read_text())
    tasks["hash"] = content_hash(tasks)
    return tasks
