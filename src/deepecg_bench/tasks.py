"""Frozen task definitions (tasks_v2.yaml for release v2.0.0; tasks_v1.yaml for the v1.0.0 subset)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

TASKS_FILE = Path(__file__).with_name("tasks_v2.yaml")


def load_tasks(path: Path = None) -> dict:
    path = TASKS_FILE if path is None else path
    text = Path(path).read_text()
    tasks = yaml.safe_load(text)
    tasks["hash"] = hashlib.sha256(text.encode()).hexdigest()
    return tasks
