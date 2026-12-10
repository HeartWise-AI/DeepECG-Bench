"""Check a submission before scoring or before sending it to the leaderboard.

Two modes. Without a release (public mode) the checks need only the label-free :class:`~.spec.BenchmarkSpec`: file
format, identifiers, values, and coverage through the hashes of the identifier sets. With a release (release
mode, credentialed access) the checks are exactly what :func:`~.evaluate.evaluate` requires.

Scoring itself is lenient (it keeps the first of duplicate rows and ignores unknown heads); this module makes those
cases visible instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .release import Release
from .spec import BenchmarkSpec, id_set_hash

ECG_ID = re.compile(r"^ECG_\d{6}$")
QA_ID = re.compile(r"^QA_\d{7}$")


@dataclass(frozen=True)
class Problem:
    level: Literal["error", "warning"]
    where: str
    message: str

    def __str__(self) -> str:
        return f"[{self.level}] {self.where}: {self.message}"


def has_errors(problems: list[Problem]) -> bool:
    return any(p.level == "error" for p in problems)


def _columns(df: pd.DataFrame, required: tuple[str, ...], where: str) -> list[Problem]:
    missing = [c for c in required if c not in df.columns]
    extra = [c for c in df.columns if c not in required]
    out = [Problem("error", where, f"missing column(s): {', '.join(missing)}")] if missing else []
    if extra:
        out.append(Problem("warning", where, f"extra column(s) are ignored: {', '.join(map(str, extra))}"))
    return out


def _bad_ids(ids: pd.Series, pattern: re.Pattern[str], where: str) -> list[Problem]:
    bad = int((~ids.astype(str).str.fullmatch(pattern)).sum())
    return [Problem("error", where, f"{bad:,} identifiers do not look like {pattern.pattern}")] if bad else []


def validate_predictions(df: pd.DataFrame, spec: BenchmarkSpec, release: Release | None = None) -> list[Problem]:
    """Problems of a predictions table (columns ``ecg_id, head, value``; one row per ECG and head)."""
    where = "predictions"
    problems = _columns(df, ("ecg_id", "head", "value"), where)
    if has_errors(problems):
        return problems
    problems += _bad_ids(df["ecg_id"], ECG_ID, where)
    values = pd.to_numeric(df["value"], errors="coerce")
    n_bad = int((~np.isfinite(values.to_numpy(dtype=float))).sum())
    if n_bad:
        problems.append(Problem("error", where, f"{n_bad:,} values are missing, not numeric or infinite"))
    heads = df["head"].astype(str)
    both = [a for a, canonical in spec.head_aliases.items() if (heads == a).any() and (heads == canonical).any()]
    for alias in both:
        problems.append(
            Problem("error", where, f"both {alias!r} and its new name {spec.head_aliases[alias]!r} are present")
        )
    canonical_heads = heads.replace(spec.head_aliases)
    for alias in spec.head_aliases:
        if (heads == alias).any() and not both:
            problems.append(Problem("warning", where, f"head {alias!r} is accepted as {spec.head_aliases[alias]!r}"))
    dup = int(pd.DataFrame({"e": df["ecg_id"], "h": canonical_heads}).duplicated().sum())
    if dup:
        problems.append(Problem("error", where, f"{dup:,} duplicate (ecg_id, head) rows; scoring would keep the first"))
    unknown = sorted(set(canonical_heads) - spec.heads)
    if unknown:
        shown = ", ".join(unknown[:5]) + (" ..." if len(unknown) > 5 else "")
        problems.append(Problem("warning", where, f"{len(unknown)} unknown head(s) are ignored: {shown}"))
    lvef = values[canonical_heads == "lvef_pct"]
    if len(lvef) and not lvef.between(0, 100).all():
        problems.append(Problem("warning", where, "lvef_pct values outside 0-100"))
    frame = pd.DataFrame({"ecg_id": df["ecg_id"].astype(str), "head": canonical_heads})
    ids_by_head: dict[str, set[str]] = {str(h): set(g) for h, g in frame.groupby("head")["ecg_id"]}
    for head, ids in ids_by_head.items():
        if head not in spec.heads:
            continue
        here = f"{where}/{head}"
        if release is not None:
            problems += _coverage_with_release(head, ids, release, here)
        elif id_set_hash(ids) != spec.ecgs.sha256:
            if head.startswith("dx:"):
                problems.append(Problem("error", here, f"must cover all {spec.ecgs.count:,} ECGs exactly"))
            else:
                problems.append(
                    Problem("warning", here, "does not cover all ECGs; this is checked only with --release")
                )
    if spec.dx_heads and not any(h in set(canonical_heads) for h in spec.dx_heads) and release is None:
        problems.append(Problem("warning", where, "no diagnostic (dx:) heads: interpretation is not scored"))
    return problems


def _coverage_with_release(head: str, ids: set[str], release: Release, where: str) -> list[Problem]:
    known = set(release.metadata.index)
    out = []
    if ids - known:
        out.append(Problem("error", where, f"{len(ids - known):,} ECG ids are not in the release"))
    if head.startswith("dx:"):
        missing = known - ids
        if missing:
            out.append(Problem("error", where, f"missing for {len(missing):,} ECGs (dx heads must cover every ECG)"))
    return out


def validate_answers(
    df: pd.DataFrame, spec: BenchmarkSpec, release: Release | None = None, question_set: str = "full"
) -> list[Problem]:
    """Problems of an answers table (columns ``qa_id, answer_text``; one row per question)."""
    where = "answers"
    problems = _columns(df, ("qa_id", "answer_text"), where)
    if has_errors(problems):
        return problems
    problems += _bad_ids(df["qa_id"], QA_ID, where)
    dup = int(df["qa_id"].duplicated().sum())
    if dup:
        problems.append(Problem("error", where, f"{dup:,} duplicate qa_id rows; scoring would keep the first"))
    empty = int((df["answer_text"].isna() | (df["answer_text"].astype(str).str.strip() == "")).sum())
    if empty:
        problems.append(Problem("warning", where, f"{empty:,} empty answers (scored as wrong)"))
    ids = set(df["qa_id"].astype(str))
    if release is None:
        target = spec.questions if question_set == "full" else spec.question_sets.get(question_set)
        if target is None:
            problems.append(Problem("error", where, f"unknown question set {question_set!r}"))
        elif id_set_hash(ids) != target.sha256:
            problems.append(
                Problem(
                    "warning",
                    where,
                    f"the answered questions ({len(ids):,}) are not exactly the {question_set!r} set "
                    f"({target.count:,}); unanswered questions in a scored category count as wrong",
                )
            )
    else:
        unknown = ids - set(release.qa.index)
        if unknown:
            problems.append(Problem("error", where, f"{len(unknown):,} qa ids are not in the release"))
    return problems
