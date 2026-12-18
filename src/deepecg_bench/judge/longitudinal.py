"""LLM judge of the longitudinal questions (design v2, user decisions 2026-12-15).

The paper's judge, extended: MiniMax-M3 at temperature 0 through the vendored ECG LLM judge, with two kinds of call,
all cached by content (``JudgeCache``) so that scoring runs offline:

- readers: the judge's model reports only what an answer states, as JSON, never the reference and never correctness
  (the paper's reader preamble ``rules.COMMON``, unchanged, plus one paragraph for several ECGs). One reader per
  question type: ``l_sequence`` (the stated order), ``l_newst`` (new or already present ST pattern, and the kind of ST
  change named), ``l_ischemia`` (new acute ischemia or an old pattern) and ``l_change`` (the most recent ECG the answer
  assumes, and its new, resolved and unchanged findings). The reader also gets the days the model saw (stamps under A
  and D, the list under B, none under C), so it reads "Day 27" or "the most recent ECG" in the model's own frame.
- findings extraction: the framework's own prompt maps the change findings, and the reference's, to ontology terms.

Scores (fixed code):
- sequence: exact order, share of ECG pairs in order; condition D: the order equals the stamp order.
- newischemia: correct only when the verdict is right and the answer names at least one kind of ST change (elevation,
  depression) and none outside the reference's kinds; also the verdict alone, sensitivity and specificity; condition D:
  the verdict equals that of a reader who trusts the stamps ("no ischemic pattern" when, in the stamp order, the later
  ECG has no ST finding).
- ischemia (angiography): the verdict against acute / not acute (descriptive: 6 acute items).
- change: the F1 and critical penalty of the framework's ``InterpretationJudge.evaluate`` over (new | resolved, term)
  pairs and interval changes (matching: same term, same synonym group, or two shared words; minus 0.1 per critical
  term called new that is not new in the reference; minimum 0); items without change: 1 when the answer states no
  change (or only unchanged findings) and no new or resolved finding; items whose reference changes map to no
  ontology term are "unscorable" (no score, counted). Findings given for one ECG without a stated time order
  (``by_image``) earn no credit and are counted. Condition D: the reading scores higher against the stamp reference.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .cache import JudgeCache, append
from .engine import Provider, _is_service_error, judges_module
from .rules import COMMON, reader_key, text_key

SEVERAL = (
    "The question gives several ECGs of one patient, named Image, ECG or Recording 1 to n; report them by number. The "
    'line "Days shown to the model" gives the day of each ECG as the model saw it (a stamp on the image or a list in '
    'the question); use it only to read what the answer means by a day or by "the most recent ECG".\n\n'
)
BOTH = (
    ' If one sentence states both options (for example "new and acute, whereas it was already present"), decide from '
    'the rest of the answer; report "not stated" only if the rest of the answer does not lean one way. A bare "Yes" or '
    '"No" does not answer an either/or question: decide from the rest of the answer.'
)
PROMPTS = {
    "l_sequence": COMMON
    + SEVERAL
    + (
        'Return a JSON object {"order": [numbers, earliest first] or "not stated"}. Report the order that the answer '
        'gives. A numbered list under a heading such as "Chronological order" is the order that the answer gives. '
        "Report the order as the answer lists it, even if the days written next to the images disagree with it. If "
        "the answer gives a day or a date for every ECG but no explicit order, report the order of those days. If the "
        'answer only describes the ECGs one after another, or does not place every ECG, report "not stated".'
    ),
    "l_newst": COMMON
    + SEVERAL
    + (
        'Return a JSON object {"verdict": "new" | "already present" | "no ischemic pattern" | "not stated", '
        '"st_change": a list of "elevation" and/or "depression", or "not stated"}. verdict: whether the answer says '
        "the ST pattern of the later ECG is new, was already present on the earlier ECG, or that the later ECG has no "
        "ischemic pattern. st_change: the kind of ST change the answer names for that pattern on the later ECG."
    )
    + BOTH,
    "l_ischemia": COMMON
    + SEVERAL
    + (
        'Return a JSON object {"verdict": "new acute ischemia" | "old pattern" | "not stated"}: whether the answer '
        'says the later ECG shows new acute ischemia, or a pattern already present on the earlier ECG. "No new acute '
        'ischemia" is "old pattern". An answer that says the later ECG shows no acute ischemic change, or no ischemic '
        'change at all, is also "old pattern".'
    )
    + BOTH,
    "l_change": COMMON
    + SEVERAL
    + (
        'Return a JSON object {"most_recent_image": number or "not stated", "no_change": true | false, "new": [...], '
        '"resolved": [...], "unchanged": [...], "by_image": {"1": [...], ...}, "interval_changes": [{"measure": "QRS" '
        '| "QTc", "direction": "longer" | "shorter"}]}. most_recent_image: the ECG the answer treats as the most '
        'recent (it says so, or gives it the latest day; use the days shown to read "Day N"). If the answer calls a '
        "finding new on one ECG, it treats that ECG as the most recent. new: findings the answer places on the most "
        "recent ECG and not on the prior one; resolved: findings on the prior ECG that the answer says are gone; "
        "unchanged: findings on both. When the answer describes each ECG separately, decide new, resolved and "
        'unchanged from what it says for each ECG and its most recent ECG. If most_recent_image is "not stated", '
        "put the findings that the answer gives for only one ECG in by_image and leave new and resolved empty. If the "
        'answer is one report that names no ECG, put its findings in by_image under "0". Copy each finding in the '
        "answer's words; add none. no_change: true only if the answer says there is no significant change."
    ),
}
# reader cache keys include a hash of the reader prompt: a prompt change makes the judge read again
PROMPT_HASH = {k: hashlib.sha1(v.encode()).hexdigest()[:8] for k, v in PROMPTS.items()}
READER = {"sequence": "l_sequence", "newischemia": "l_newst", "ischemia": "l_ischemia", "change": "l_change"}
NOT_STATED = "not stated"
METRICS = [
    ("change", "f1_micro", "micro_f1", "F1 over (new | resolved, term) and interval pairs, micro"),
    ("change", "f1_item", "score", "mean item score (F1 minus the critical penalty; no-change items 1 or 0)"),
    ("change", "no_change_accuracy", "no_change_ok", "says no change exactly when there is none"),
    ("change", "unplaced_findings", "unplaced", "findings given for one ECG with no stated time order (mean)"),
    ("change", "unscorable", "unscorable", "items whose reference changes map to no ontology term (share)"),
    ("change", "flip_rate", "flip", "condition D: scores higher against the stamp reference"),
    ("sequence", "exact_order", "exact", "the order of all ECGs is right"),
    ("sequence", "pair_order", "concordance", "share of ECG pairs in the right order"),
    ("sequence", "flip_rate", "flip", "condition D: the order follows the stamps"),
    ("newischemia", "accuracy", "correct", "right verdict and right kind of ST change"),
    ("newischemia", "verdict_accuracy", "verdict_ok", "right verdict, ST kind not checked"),
    ("newischemia", "sensitivity", "sens", "accuracy on items whose ST pattern is new"),
    ("newischemia", "specificity", "spec", "accuracy on items whose ST pattern was already present"),
    ("newischemia", "flip_rate", "flip", "condition D: the verdict follows the stamps"),
    ("ischemia", "accuracy", "correct", "new acute ischemia against an old pattern (descriptive: 6 acute items)"),
]


class MissingJudgementsError(Exception):
    def __init__(self, readings: int, texts: int) -> None:
        super().__init__(
            f"the judge cache lacks {readings:,} reading(s) and {texts:,} extraction(s): run `deepecg-bench "
            "longitudinal judge fill` (needs FIREWORKS_API_KEY) or add the cache folder that has them"
        )
        self.readings, self.texts = readings, texts


# ---------------------------------------------------------------------------------------------------------- inputs
def shown_days(q: Any) -> list[int] | None:
    """The day of each ECG as the model saw it: header stamps (A, D), the JSON list (B), none (C)."""
    condition = str(q.condition)
    if condition in ("A", "D"):
        return [int(h.split()[-1]) for h in json.loads(str(q.image_headers))]
    if condition == "B":
        return [int(d) for d in json.loads(str(q.true_days))]
    return None


def reader_question(question: str, days: list[int] | None) -> str:
    """The question as the reader sees it: the model's question and the days the model saw."""
    line = "none" if days is None else "; ".join(f"{k} = day {d}" for k, d in enumerate(days, 1))
    return f"{question.strip()}\n\nDays shown to the model, by ECG number: {line}."


def _rows(questions: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    """Questions with an answer row, the answer text and the question text the model received."""
    a = answers.drop_duplicates("qa_id", keep="last").set_index("qa_id")
    q: pd.DataFrame = questions[questions["qa_id"].isin(a.index)].copy()  # typed: newer pandas-stubs give Any
    q["answer"] = q["qa_id"].map(a["answer_text"]).fillna("").astype(str)
    asked = a["question"] if "question" in a.columns else pd.Series(dtype=str)
    q["asked"] = q["qa_id"].map(asked).fillna(q["prompt"]).astype(str)
    q["reader"] = q["question_type"].map(READER)
    q["rq"] = [reader_question(str(r.asked), shown_days(r)) for r in q.itertuples(index=False)]
    q["key"] = [
        reader_key(f"{r}#{PROMPT_HASH[r]}", rq, ans)
        for r, rq, ans in zip(q["reader"], q["rq"], q["answer"], strict=True)
    ]
    return q


# ----------------------------------------------------------------------------------------------------- readings
def _text_list(v: Any) -> list[str]:
    return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []


def clean(rt: str, out: Any) -> tuple[dict[str, Any], bool]:
    """Keep only allowed shapes and values; anything else becomes "not stated" and the reading is flagged invalid."""
    if rt == "l_sequence":
        empty: dict[str, Any] = {"order": NOT_STATED}
    elif rt in ("l_newst", "l_ischemia"):
        empty = {"verdict": NOT_STATED} | ({"st_change": NOT_STATED} if rt == "l_newst" else {})
    else:
        empty = {
            "most_recent_image": NOT_STATED,
            "no_change": False,
            "new": [],
            "resolved": [],
            "unchanged": [],
            "by_image": {},
            "interval_changes": [],
        }
    if not isinstance(out, dict):
        return empty, True
    bad, res = False, dict(empty)
    if rt == "l_sequence":
        v = out.get("order")
        if isinstance(v, list) and v and all(str(x).strip().isdigit() for x in v):
            res["order"] = [int(str(x).strip()) for x in v]
        elif not (isinstance(v, str) and v.strip().lower() == NOT_STATED):
            bad = True
    elif rt in ("l_newst", "l_ischemia"):
        allowed = (
            ("new", "already present", "no ischemic pattern")
            if rt == "l_newst"
            else ("new acute ischemia", "old pattern")
        )
        v = str(out.get("verdict", "")).strip().lower()
        if v in allowed:
            res["verdict"] = v
        elif v != NOT_STATED:
            bad = True
        if rt == "l_newst":
            k = out.get("st_change")
            kinds = [k] if isinstance(k, str) and k.strip().lower() != NOT_STATED else k
            if isinstance(kinds, list) and kinds:
                kinds = sorted({str(x).strip().lower() for x in kinds})
                if set(kinds) <= {"elevation", "depression"}:
                    res["st_change"] = kinds
                else:
                    bad = True
    else:
        m = out.get("most_recent_image")
        if str(m).strip().isdigit():
            res["most_recent_image"] = int(str(m).strip())
        elif not (isinstance(m, str) and m.strip().lower() == NOT_STATED) and m is not None:
            bad = True
        nc = out.get("no_change")
        res["no_change"] = nc is True or (isinstance(nc, str) and nc.strip().lower() == "true")
        for f in ("new", "resolved", "unchanged"):
            res[f] = _text_list(out.get(f))
        by = out.get("by_image")
        res["by_image"] = {str(k): _text_list(v) for k, v in by.items()} if isinstance(by, dict) else {}
        ivs = []
        for i in out.get("interval_changes") or []:
            if not isinstance(i, dict):
                bad = True
                continue
            meas = {"qrs": "QRS", "qtc": "QTc", "qt": "QTc"}.get(str(i.get("measure", "")).strip().lower())
            d = str(i.get("direction", "")).strip().lower()
            if meas and d in ("longer", "shorter"):
                ivs.append({"measure": meas, "direction": d})
            else:
                bad = True
        res["interval_changes"] = ivs
    return res, bad


def _blank(rt: str) -> dict[str, Any]:
    return clean(rt, None)[0]


# ---------------------------------------------------------------------------------------------------- change truth
def _names(ref: dict[str, Any]) -> dict[str, list[str]]:
    return {"new": [str(x) for x in ref.get("new", [])], "resolved": [str(x) for x in ref.get("resolved", [])]}


def _intervals_ref(ref: dict[str, Any]) -> set[tuple[str, str]]:
    out = set()
    for i in ref.get("intervals", []):
        meas = "QRS" if str(i["measure"]).startswith("QRS") else "QTc"
        out.add((meas, "longer" if i["to_ms"] > i["from_ms"] else "shorter"))
    return out


def _joined(findings: list[str]) -> str:
    return "; ".join(findings)


def change_texts(reading: dict[str, Any], ref: dict[str, Any], stamp: dict[str, Any] | None) -> list[str]:
    """Texts whose findings extraction a change item needs: the answer's new and resolved lists and the references'."""
    texts = [_joined(reading.get(f, [])) for f in ("new", "resolved")]
    for r in (ref, stamp) if stamp is not None else (ref,):
        texts += [_joined(v) for v in _names(r).values()]
    return [t for t in texts if t.strip()]


# --------------------------------------------------------------------------------------------------------- scoring
def _matcher() -> tuple[Callable[[str, str], bool], set[str]]:
    judge = judges_module()
    ij = judge.InterpretationJudge.__new__(judge.InterpretationJudge)  # its matching needs no client
    return ij._semantic_match, set(judge.ONTOLOGY.get("critical_labels", []))


def change_score(
    pred: dict[str, list[str]],
    pred_iv: set[tuple[str, str]],
    ref: dict[str, list[str]],
    ref_iv: set[tuple[str, str]],
    same: Callable[[str, str], bool],
    critical: set[str],
) -> dict[str, float]:
    """tp, fp, fn, F1 and item score of one change reading, with the F1 and penalty of
    ``InterpretationJudge.evaluate`` applied to (new | resolved, term) and (interval, measure, direction) pairs:
    fp and fn count pairs without an identical partner; tp is the larger of the identical pairs and the predicted
    pairs with a matching reference pair (same side, then same term, same synonym group or two shared words);
    minus 0.1 per critical term called new that is not new in the reference (exact name); minimum 0."""
    p = {(f, t) for f in ("new", "resolved") for t in pred.get(f, [])} | {("interval", *i) for i in pred_iv}
    g = {(f, t) for f in ("new", "resolved") for t in ref.get(f, [])} | {("interval", *i) for i in ref_iv}
    tp, fp, fn = len(p & g), len(p - g), len(g - p)
    semantic = sum(
        any(a[0] == b[0] and (a == b or (a[0] != "interval" and same(str(a[1]), str(b[1])))) for b in g) for a in p
    )
    tp = max(tp, semantic)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    unsupported = {t for t in pred.get("new", []) if t in critical} - {t for t in ref.get("new", []) if t in critical}
    return {"tp": tp, "fp": fp, "fn": fn, "f1": f1, "score": max(0.0, f1 - 0.1 * len(unsupported))}


def _st_kinds(ref: dict[str, Any]) -> set[str]:
    names = ref["new_ischemic"] if ref.get("new") else ref.get("already_present", [])
    kinds = set()
    if any(str(n).startswith("ST elevation") for n in names):
        kinds.add("elevation")
    if any(str(n).startswith("ST depression") for n in names):
        kinds.add("depression")
    return kinds


def score_item(
    qtype: str,
    reading: dict[str, Any],
    ref: dict[str, Any],
    stamp: dict[str, Any] | None,
    n: int,
    findings: Callable[[str], list[str]] | None = None,
) -> dict[str, Any]:
    """Item scores of one reading (see the module docstring). ``findings`` maps a text to its ontology terms."""
    if qtype == "sequence":
        order = reading["order"]
        valid = isinstance(order, list) and sorted(order) == list(range(1, n + 1))
        truth = [int(i) for i in ref["order"]]
        pos = {img: k for k, img in enumerate(order)} if valid else {}
        pairs = [(a, b) for i, a in enumerate(truth) for b in truth[i + 1 :]]
        out: dict[str, Any] = {
            "parsed": valid,
            "exact": float(valid and order == truth),
            "concordance": float(np.mean([pos[a] < pos[b] for a, b in pairs])) if valid else 0.0,
        }
        if stamp is not None and [int(i) for i in stamp["order"]] != truth:
            out["flip"] = float(valid and order == [int(i) for i in stamp["order"]])
        return out
    if qtype == "newischemia":
        is_new = bool(ref["new"])
        verdict = reading["verdict"]
        verdict_ok = verdict == ("new" if is_new else "already present")
        kinds = reading["st_change"]
        kinds_ok = isinstance(kinds, list) and bool(kinds) and set(kinds) <= _st_kinds(ref)
        correct = float(verdict_ok and kinds_ok)
        out = {
            "parsed": verdict != NOT_STATED,
            "correct": correct,
            "verdict_ok": float(verdict_ok),
            "sens": correct if is_new else np.nan,
            "spec": np.nan if is_new else correct,
        }
        if stamp is not None:
            # the verdict of a reader who trusts the stamps; None: under the stamp order the later ECG has no ST pattern
            follower = {True: "new", False: "already present", None: "no ischemic pattern"}[stamp.get("new")]
            if follower != ("new" if is_new else "already present"):
                out["flip"] = float(verdict == follower)
        return out
    if qtype == "ischemia":
        verdict = reading["verdict"]
        acute = bool(ref["acute"])
        return {
            "parsed": verdict != NOT_STATED,
            "correct": float(verdict == ("new acute ischemia" if acute else "old pattern")),
            "acute_ref": acute,
        }
    if qtype != "change":
        raise ValueError(f"unknown longitudinal question type {qtype!r}")
    if findings is None:
        raise ValueError("change items need the findings extraction")
    same, critical = _matcher()
    terms = lambda xs: findings(_joined(xs)) if xs else []  # noqa: E731
    pred = {f: terms(reading[f]) for f in ("new", "resolved")}
    pred_iv = {(i["measure"], i["direction"]) for i in reading["interval_changes"]}
    ref_terms = {f: terms(v) for f, v in _names(ref).items()}
    ref_iv = _intervals_ref(ref)
    # findings without a time order: only when the answer gives neither a most recent ECG nor "no change" (the reader
    # also lists each ECG's findings when it does; those are not unplaced)
    timeless = reading["most_recent_image"] == NOT_STATED and not reading["no_change"]
    unplaced = sum(len(v) for v in reading["by_image"].values()) if timeless else 0
    says_none = not reading["new"] and not reading["resolved"] and not pred_iv
    claims_no_change = says_none and (reading["no_change"] or (bool(reading["unchanged"]) and unplaced == 0))
    if ref.get("no_change"):
        s = {
            "tp": 0,
            "fp": len(pred["new"]) + len(pred["resolved"]) + len(pred_iv),
            "fn": 0,
            "f1": float(claims_no_change),
            "score": float(claims_no_change),
        }
    elif not any(ref_terms.values()) and not ref_iv:
        # the reference's changes map to no ontology term: the item cannot be scored (counted as "unscorable")
        s = {"tp": 0, "fp": 0, "fn": 0, "f1": np.nan, "score": np.nan}
    else:
        s = change_score(pred, pred_iv, ref_terms, ref_iv, same, critical)
    out = {
        "parsed": not (says_none and not reading["no_change"] and not reading["unchanged"] and unplaced == 0),
        **s,
        "unplaced": unplaced,
        "no_change_ok": float(claims_no_change == bool(ref.get("no_change"))),
        "unscorable": bool(np.isnan(s["score"])),
    }
    if stamp is not None and not ref.get("no_change") and not out["unscorable"]:
        st_terms = {f: terms(v) for f, v in _names(stamp).items()}
        if st_terms != ref_terms or _intervals_ref(stamp) != ref_iv:
            st = change_score(pred, pred_iv, st_terms, _intervals_ref(stamp), same, critical)
            out["flip"] = float(st["score"] > s["score"])
    return out


# ------------------------------------------------------------------------------------------------- fill and score
def _reading(cache: JudgeCache, r: Any) -> dict[str, Any] | None:
    if not str(r.answer).strip():
        return _blank(r.reader)  # no answer: nothing to read, scored as "not stated"
    return cache.readings.get(r.key)


def _stamp(r: Any) -> dict[str, Any] | None:
    return json.loads(str(r.reference_if_stamps_followed)) if str(r.condition) == "D" else None


def todo(
    questions: pd.DataFrame, answers: pd.DataFrame, cache: JudgeCache
) -> tuple[dict[str, tuple[str, str, str]], dict[str, str]]:
    """Readings and extractions that ``cache`` lacks (extractions only for change items already read)."""
    q = _rows(questions, answers)
    reads: dict[str, tuple[str, str, str]] = {}
    texts: dict[str, str] = {}
    for r in q.itertuples(index=False):
        reading = _reading(cache, r)
        if reading is None:
            reads[str(r.key)] = (str(r.reader), str(r.rq), str(r.answer))
            continue
        if r.question_type == "change":
            for t in change_texts(reading, json.loads(str(r.reference)), _stamp(r)):
                if text_key(t) not in cache.findings:
                    texts[text_key(t)] = t
    return reads, texts


def fill(
    questions: pd.DataFrame,
    answers: pd.DataFrame,
    cache: JudgeCache,
    out: str | Path,
    provider: Provider,
    workers: int = 8,
) -> tuple[int, int, int]:
    """Make the readings, then the extractions, that ``cache`` lacks; append them to ``out`` (readers.jsonl,
    findings.jsonl). Returns (readings made, texts extracted, calls with an error). Resumable."""
    out = Path(out)
    errors = 0

    def one_reading(item: tuple[str, tuple[str, str, str]]) -> dict[str, Any]:
        k, (rt, question, answer) = item
        raw, err = provider.read(rt, question, answer)
        output, bad = clean(rt, raw)
        return {"key": k, "reader": rt, "output": output, "invalid": bad, "error": err, "model": provider.model}

    def one_text(item: tuple[str, str]) -> dict[str, Any]:
        found, err = provider.extract_findings(item[1])
        return {"text_key": item[0], "findings": found, "error": err, "model": provider.model}

    reads, _ = todo(questions, answers, cache)
    with ThreadPoolExecutor(workers) as pool:
        for rec in pool.map(one_reading, reads.items()):
            errors += rec["error"] is not None
            if _is_service_error(rec["error"]):
                continue  # not cached: the next fill asks again
            append(out / "readers.jsonl", rec)
            cache.readings[rec["key"]] = rec["output"]
            if rec["invalid"]:
                cache.invalid.add(rec["key"])
        _, texts = todo(questions, answers, cache)
        for rec in pool.map(one_text, texts.items()):
            errors += rec["error"] is not None
            if _is_service_error(rec["error"]):
                continue
            append(out / "findings.jsonl", rec)
            cache.findings[rec["text_key"]] = rec["findings"]
            if rec["error"]:
                cache.fallback.add(rec["text_key"])
    return len(reads), len(texts), errors


def score(questions: pd.DataFrame, answers: pd.DataFrame, cache: JudgeCache) -> pd.DataFrame:
    """One row of item scores per answered question, from the cache only (no API call)."""
    reads, texts = todo(questions, answers, cache)
    if reads or texts:
        raise MissingJudgementsError(len(reads), len(texts))
    q = _rows(questions, answers)

    def findings(text: str) -> list[str]:
        return list(cache.findings[text_key(text)])

    rows = []
    for r in q.itertuples(index=False):
        reading = _reading(cache, r)
        assert reading is not None
        n = len(json.loads(str(r.ecg_ids)))
        ref = json.loads(str(r.reference))
        s = score_item(str(r.question_type), reading, ref, _stamp(r), n, findings)
        if r.question_type == "change":
            used = change_texts(reading, ref, _stamp(r))
            s["extraction_fallback"] = any(text_key(t) in cache.fallback for t in used)
        rows.append(
            {
                "qa_id": r.qa_id,
                "question_type": r.question_type,
                "condition": r.condition,
                "layout": r.layout,
                "patient_id": str(r.patient_id),
                "invalid": r.key in cache.invalid,
                **s,
            }
        )
    items: pd.DataFrame = pd.DataFrame(rows)
    return items


def readers_needed(questions: pd.DataFrame, answers: pd.DataFrame) -> pd.Series:
    """Number of distinct reader calls per reader that the answers need (for cost estimates)."""
    q = _rows(questions, answers)
    q = q[q["answer"].str.strip() != ""]
    counts: pd.Series = q.drop_duplicates("key")["reader"].value_counts()
    return counts


def summarise(items: pd.DataFrame, name: str, replicates: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimates with 95% patient-cluster intervals and the paired contrasts (``longitudinal_score.summarise``)."""
    from ..longitudinal_score import summarise as _summarise

    return _summarise(items, name, replicates, measures=METRICS)


#: groups of sequence items by number of ECGs; "3-4" pools the 3- and 4-ECG items
SEQUENCE_GROUPS: dict[str, tuple[int, ...]] = {"2": (2,), "3": (3,), "4": (4,), "3-4": (3, 4)}


def sequence_by_n(
    items: pd.DataFrame, questions: pd.DataFrame, name: str, replicates: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sequence scores by number of ECGs (2, 3, 4, and 3-4 together) per condition and layout, with the same
    patient-cluster draws as ``summarise``, and the paired differences A - C, B - C and D - C on 3-4 ECGs.

    The generator never shows a sequence in its true order, so every 2-ECG sequence has the answer "Image 2, Image 1":
    without days (condition C) the 2-ECG score measures an order habit, not ECG reading. Claims about ordering without
    days rest on the 3-4 ECG rows. ``items``: the output of ``score`` (with ``patient_id``)."""
    from .. import metrics
    from ..bootstrap import ClusterBootstrap, interval
    from ..tasks import load_tasks

    tasks = load_tasks()
    boot = ClusterBootstrap(items["patient_id"], replicates or tasks["bootstrap"]["replicates"], tasks["seed"])
    n_ecgs = questions.set_index("qa_id")["ecg_ids"].map(lambda e: len(json.loads(e)))
    seq = items[items["question_type"] == "sequence"]
    seq = seq.assign(n=n_ecgs.reindex(seq["qa_id"]).to_numpy())
    rows: list[dict[str, Any]] = []
    reps: dict[tuple[str, str, str, str], tuple[float, np.ndarray[Any, Any]]] = {}
    for (cond, layout), g in seq.groupby(["condition", "layout"]):
        for group, ns in SEQUENCE_GROUPS.items():
            h = g[g["n"].isin(ns)]
            if h.empty:
                continue
            weights = boot.weights(h["patient_id"])
            for col, metric in (("exact", "exact_order"), ("concordance", "pair_order")):
                x = h[col].to_numpy(dtype=np.float64)
                est, rep = float(metrics.mean(x, np.ones(len(x)))), metrics.mean(x, weights)
                reps[(str(cond), str(layout), group, metric)] = (est, rep)
                rows.append(
                    {
                        "model": name,
                        "condition": cond,
                        "layout": layout,
                        "ecgs": group,
                        "metric": metric,
                        "n": len(h),
                        **interval(est, rep),
                    }
                )
    diffs: list[dict[str, Any]] = []
    layouts = sorted({k[1] for k in reps})
    for layout in layouts:
        for metric in ("exact_order", "pair_order"):
            for a, b in (("A", "C"), ("B", "C"), ("D", "C")):
                if (a, layout, "3-4", metric) in reps and (b, layout, "3-4", metric) in reps:
                    (ea, ra), (eb, rb) = reps[(a, layout, "3-4", metric)], reps[(b, layout, "3-4", metric)]
                    diffs.append(
                        {
                            "model": name,
                            "layout": layout,
                            "ecgs": "3-4",
                            "metric": metric,
                            "contrast": f"{a} - {b}",
                            **interval(ea - eb, ra - rb),
                        }
                    )
    stats = ["estimate", "ci_low", "ci_high", "valid_replicates"]
    return (
        pd.DataFrame(rows, columns=["model", "condition", "layout", "ecgs", "metric", "n", *stats]),
        pd.DataFrame(diffs, columns=["model", "layout", "ecgs", "metric", "contrast", *stats]),
    )


def kinds_of(ref_json: Iterable[str]) -> pd.Series:
    """Reference ST kinds of new-ST-pattern items (for reports)."""
    return pd.Series(["+".join(sorted(_st_kinds(json.loads(r)))) for r in ref_json]).value_counts()
