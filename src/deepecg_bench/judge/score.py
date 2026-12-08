"""Score answers through the judge, offline from the cache; fill the cache for new answers (online).

Per question: findings route -> ``InterpretationJudge.evaluate`` with its extractions taken from the cache; reader
routes -> the cached reading compared with the truth (``rules``). Aggregation as the judge: one mean per question type,
and an overall mean weighted with the judge's ``CATEGORY_WEIGHTS`` (0.1 for types it does not list); 95% intervals
from the benchmark's patient-level bootstrap (seed and replicates of ``tasks.yaml``).
"""

from __future__ import annotations

import types
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..bootstrap import ClusterBootstrap, interval
from ..tasks import load_tasks
from .cache import JudgeCache, append
from .engine import Provider, judges_module
from .rules import clean, reader_key, route, score_reading, text_key, truth

OVERALL = "OVERALL (judge weights)"


class MissingJudgementsError(Exception):
    def __init__(self, texts: int, readings: int) -> None:
        super().__init__(
            f"the judge cache lacks {texts:,} text extraction(s) and {readings:,} reading(s): "
            "run `deepecg-bench judge fill` (needs FIREWORKS_API_KEY) or add the cache folder that has them"
        )
        self.texts, self.readings = texts, readings


def questions(release: str | Path, ecg_ids: Iterable[str] | None = None) -> pd.DataFrame:
    """The judged questions (all, or those of ``ecg_ids``) with their route."""
    qa = pd.read_parquet(
        Path(release) / "qa_pairs.parquet", columns=["qa_id", "ecg_id", "prompt_category", "prompt", "generated_answer"]
    )
    if ecg_ids is not None:
        qa = qa[qa.ecg_id.isin(set(ecg_ids))].copy()
    qa["route"] = [route(c, g) for c, g in zip(qa.prompt_category, qa.generated_answer, strict=True)]
    result: pd.DataFrame = qa
    return result


def _with_answers(q: pd.DataFrame, answers: pd.Series) -> pd.DataFrame:
    missing = ~q.qa_id.isin(answers.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum()):,} of {len(q):,} questions have no answer")
    out: pd.DataFrame = q.copy()
    out["answer"] = out.qa_id.map(answers).astype(str)
    return out


def _columns(q: pd.DataFrame, *names: str) -> zip[tuple[str, ...]]:
    """Rows of ``q`` as tuples of strings."""
    return zip(*(q[n].astype(str).tolist() for n in names), strict=True)


def todo(q: pd.DataFrame, cache: JudgeCache) -> tuple[dict[str, str], dict[str, tuple[str, str, str]]]:
    """Texts to extract and readings to make that the cache does not have yet."""
    texts: dict[str, str] = {}
    reads: dict[str, tuple[str, str, str]] = {}
    for rt, prompt, answer, reference in _columns(q, "route", "prompt", "answer", "generated_answer"):
        if rt == "findings":
            for t in (answer, reference):
                k = text_key(t)
                if k not in cache.findings:
                    texts.setdefault(k, t)
        else:
            k = reader_key(rt, prompt, answer)
            if k not in cache.readings:
                reads.setdefault(k, (rt, prompt, answer))
    return texts, reads


def _findings_judge(cache: JudgeCache, use_resent: bool) -> Any:
    judges = judges_module()
    judge = judges.registry.get("interpretation_judge")
    table = {**cache.findings, **cache.resent} if use_resent else cache.findings

    def extract(self: Any, text: str, system_prompt: str) -> list[str]:
        return table[text_key(text)]

    judge._extract_findings = types.MethodType(extract, judge)
    return judge


def score_answers(
    answers: pd.Series,
    release: str | Path,
    cache: JudgeCache,
    ecg_ids: Iterable[str] | None = None,
    name: str = "model",
    use_resent: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-question scores, summary) of ``answers`` (qa_id -> text) on the judged questions."""
    release = Path(release)
    q = _with_answers(questions(release, ecg_ids), answers)
    texts, reads = todo(q, cache)
    if texts or reads:
        raise MissingJudgementsError(len(texts), len(reads))
    ecg_type = pd.read_csv(release / "labels.csv", usecols=["ecg_id", "ecg_type"]).set_index("ecg_id").ecg_type
    judge = _findings_judge(cache, use_resent)
    rows: list[dict[str, Any]] = []
    cols = ("qa_id", "ecg_id", "prompt_category", "route", "prompt", "answer", "generated_answer")
    for qa_id, ecg_id, category, rt, prompt, answer, reference in _columns(q, *cols):
        base = {"qa_id": qa_id, "ecg_id": ecg_id, "category": category, "route": rt}
        if rt == "findings":
            v = judge.evaluate(answer, reference)
            rows.append(
                base
                | {"score": float(v.score), "not_stated": np.nan, "abs_error": np.nan}
                | {"fallback": "fallback" in (v.rationale or "")}
            )
            continue
        t = truth(rt, category, reference, ecg_type[ecg_id])
        s, ns, err = score_reading(rt, category, cache.readings[reader_key(rt, prompt, answer)], t)
        rows.append(
            base | {"score": s, "not_stated": ns, "abs_error": np.nan if err is None else err, "fallback": np.nan}
        )
    per = pd.DataFrame(rows)
    return per, summarise(per, release, name)


def summarise(per: pd.DataFrame, release: Path, name: str) -> pd.DataFrame:
    judges = judges_module()
    tasks = load_tasks()
    meta = pd.read_csv(release / "metadata.csv", usecols=["ecg_id", "patient_id"]).set_index("ecg_id").patient_id
    boot = ClusterBootstrap(meta.to_numpy(), tasks["bootstrap"]["replicates"], tasks["seed"])
    out, reps = [], {}
    for c, g in per.groupby("category"):
        w_items = boot.weights(meta.loc[g.ecg_id].to_numpy())
        rp = (w_items @ g.score.to_numpy()) / w_items.sum(1)
        iv = interval(float(g.score.mean()), rp)
        reps[c] = rp
        out.append(
            {
                "model": name,
                "category": c,
                "route": "/".join(sorted(g.route.unique())),
                "n": len(g),
                "weight": judges.CATEGORY_WEIGHTS.get(c, 0.1),
                "mean_score": iv["estimate"],
                "ci_low": iv["ci_low"],
                "ci_high": iv["ci_high"],
                "not_stated_rate": g.not_stated.astype(float).mean(),
                "findings_fallback_rate": g.fallback.astype(float).mean(),
            }
        )
    s = pd.DataFrame(out)
    w = s.weight.to_numpy()
    est = float(s.mean_score.to_numpy() @ w / w.sum())
    iv = interval(est, np.vstack([reps[c] for c in s.category]).T @ w / w.sum())
    overall = {
        "model": name,
        "category": OVERALL,
        "n": len(per),
        "mean_score": est,
        "ci_low": iv["ci_low"],
        "ci_high": iv["ci_high"],
        "not_stated_rate": per.not_stated.astype(float).mean(),
        "findings_fallback_rate": per.fallback.astype(float).mean(),
    }
    result: pd.DataFrame = pd.concat([s, pd.DataFrame([overall])], ignore_index=True)
    return result


def fill(
    answers: pd.Series,
    release: str | Path,
    cache: JudgeCache,
    out: str | Path,
    provider: Provider,
    ecg_ids: Iterable[str] | None = None,
    workers: int = 8,
) -> tuple[int, int, int]:
    """Make the extractions and readings that ``cache`` lacks; append them to ``out``/findings.jsonl and readers.jsonl.

    Returns (texts extracted, readings made, calls with an error). Resumable: run again after an interruption.
    """
    out = Path(out)
    q = _with_answers(questions(release, ecg_ids), answers)
    texts, reads = todo(q, cache)
    errors = 0

    def one_text(item: tuple[str, str]) -> dict[str, Any]:
        findings, err = provider.extract_findings(item[1])
        return {"text_key": item[0], "findings": findings, "error": err, "model": provider.model}

    def one_reading(item: tuple[str, tuple[str, str, str]]) -> dict[str, Any]:
        k, (rt, question, answer) = item
        raw, err = provider.read(rt, question, answer)
        output, bad = clean(rt, raw)
        return {"key": k, "reader": rt, "output": output, "invalid": bad, "error": err, "model": provider.model}

    with ThreadPoolExecutor(workers) as pool:
        for rec in pool.map(one_text, texts.items()):
            append(out / "findings.jsonl", rec)
            cache.findings[rec["text_key"]] = rec["findings"]
            errors += rec["error"] is not None
        for rec in pool.map(one_reading, reads.items()):
            append(out / "readers.jsonl", rec)
            cache.readings[rec["key"]] = rec["output"]
            errors += rec["error"] is not None
    return len(texts), len(reads), errors
