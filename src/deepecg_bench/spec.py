"""Label-free description of a benchmark release, used to check submissions without the restricted-access data.

``spec.json`` holds counts, SHA-256 hashes of the identifier sets, the prediction heads and the question types. It holds
no labels and no mapping between questions and ECGs, so it can be public. Build it from a release folder with
:func:`build_spec` (``deepecg-bench spec --release DIR``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .release import load_release
from .tasks import load_tasks

SPEC_FILE = Path(__file__).with_name("spec.json")


def id_set_hash(ids: Iterable[str]) -> str:
    """SHA-256 of the sorted, unique identifiers joined by newlines."""
    return hashlib.sha256("\n".join(sorted(set(map(str, ids)))).encode()).hexdigest()


@dataclass(frozen=True)
class IdSet:
    count: int
    sha256: str


@dataclass(frozen=True)
class BenchmarkSpec:
    gt_hash: str
    tasks_hash: str
    ecgs: IdSet
    questions: IdSet
    question_sets: dict[str, IdSet] = field(default_factory=dict)  # e.g. "generative_1k"
    dx_heads: tuple[str, ...] = ()
    biomarker_heads: tuple[str, ...] = ()
    other_heads: tuple[str, ...] = ()
    head_aliases: dict[str, str] = field(default_factory=dict)
    question_types: tuple[str, ...] = ()

    @property
    def heads(self) -> frozenset[str]:
        return frozenset(self.dx_heads) | frozenset(self.biomarker_heads) | frozenset(self.other_heads)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BenchmarkSpec:
        return cls(
            gt_hash=d["gt_hash"],
            tasks_hash=d["tasks_hash"],
            ecgs=IdSet(**d["ecgs"]),
            questions=IdSet(**d["questions"]),
            question_sets={k: IdSet(**v) for k, v in d.get("question_sets", {}).items()},
            dx_heads=tuple(d.get("dx_heads", ())),
            biomarker_heads=tuple(d.get("biomarker_heads", ())),
            other_heads=tuple(d.get("other_heads", ())),
            head_aliases=dict(d.get("head_aliases", {})),
            question_types=tuple(d.get("question_types", ())),
        )


def load_spec(path: str | Path | None = None) -> BenchmarkSpec:
    """The packaged spec of the published benchmark, or a spec file given by path."""
    return BenchmarkSpec.from_dict(json.loads(Path(SPEC_FILE if path is None else path).read_text()))


def build_spec(
    release_dir: str | Path,
    question_sets: Mapping[str, Iterable[str]] | None = None,
    tasks_path: str | Path | None = None,
) -> BenchmarkSpec:
    """Spec of a release folder. ``question_sets``: named subsets of question ids (for example the generative set)."""
    release, tasks = load_release(release_dir), load_tasks(tasks_path)
    qa_ids = pd.Index(release.qa.index)
    sets = {}
    for name, ids in (question_sets or {}).items():
        ids = list(ids)
        missing = set(ids) - set(qa_ids)
        if missing:
            raise ValueError(f"question set {name!r} has {len(missing)} ids that are not in the release")
        sets[name] = IdSet(len(set(ids)), id_set_hash(ids))
    return BenchmarkSpec(
        gt_hash=release.gt_hash,
        tasks_hash=tasks["hash"],
        ecgs=IdSet(len(release.metadata), id_set_hash(release.metadata.index)),
        questions=IdSet(len(qa_ids), id_set_hash(qa_ids)),
        question_sets=sets,
        dx_heads=tuple(f"dx:{c}" for c in release.classes),
        biomarker_heads=tuple(spec["head"] for spec in tasks["biomarkers"].values()),
        other_heads=(tasks["lvef_regression"]["head"],),
        head_aliases=dict(tasks.get("head_aliases") or {}),
        question_types=tuple(sorted(release.qa.prompt_category.unique())),
    )
