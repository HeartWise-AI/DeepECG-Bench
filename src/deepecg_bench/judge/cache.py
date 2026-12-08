"""The judge cache: findings extracted from texts and readings of answers, keyed by content.

A cache folder holds ``findings.csv.gz`` and ``readers.csv.gz`` (the cache of the published judge results, in the
authors' baseline outputs) and/or the files that ``deepecg-bench judge fill`` writes (``findings.jsonl``,
``readers.jsonl``). Several folders can
be stacked; a later folder wins for the same key. Keys: ``rules.text_key`` and ``rules.reader_key``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class JudgeCache:
    findings: dict[str, list[str]] = field(default_factory=dict)  # text key -> findings (as scored)
    resent: dict[str, list[str]] = field(default_factory=dict)  # text key -> findings of a second call (fallback texts)
    fallback: set[str] = field(default_factory=set)  # text keys whose first reply was not valid JSON
    readings: dict[str, dict[str, Any]] = field(default_factory=dict)  # reader key -> cleaned reading
    invalid: set[str] = field(default_factory=set)  # reader keys whose reply had values outside the allowed ones

    @classmethod
    def load(cls, *folders: str | Path) -> JudgeCache:
        cache = cls()
        for folder in map(Path, folders):
            if not folder.is_dir():
                raise FileNotFoundError(f"judge cache folder {folder} does not exist")
            if (folder / "findings.csv.gz").exists():
                f = pd.read_csv(folder / "findings.csv.gz", dtype=str, keep_default_na=False)
                for k, v, fb, rs in zip(f.text_key, f.findings, f.fallback, f.findings_resent, strict=True):
                    cache.findings[k] = json.loads(v)
                    if fb == "True":
                        cache.fallback.add(k)
                    if rs:
                        cache.resent[k] = json.loads(rs)
            if (folder / "readers.csv.gz").exists():
                r = pd.read_csv(folder / "readers.csv.gz", dtype=str, keep_default_na=False)
                for k, out, bad in zip(r.key, r.output, r.invalid, strict=True):
                    cache.readings[k] = json.loads(out)
                    if bad == "True":
                        cache.invalid.add(k)
            for line in _lines(folder / "findings.jsonl"):
                cache.findings[line["text_key"]] = line["findings"]
                if line.get("error"):
                    cache.fallback.add(line["text_key"])
            for line in _lines(folder / "readers.jsonl"):
                cache.readings[line["key"]] = line["output"]
                if line.get("invalid"):
                    cache.invalid.add(line["key"])
        return cache


def _lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
