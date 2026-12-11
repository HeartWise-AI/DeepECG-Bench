"""Score answers to longitudinal questions (change, ischemia, sequence) per timestamp condition and layout.

Item scores
- change: the answer's (new | resolved, finding) pairs and interval changes against the reference's, set F1 (1.0 when
  both are empty, so "No significant change" scores 1 on an item without change); no-change accuracy. A finding takes
  the polarity of the nearest polarity word ("new", "developed", ... / "resolved", "no longer", ...), and a polarity
  carries over to the following clauses (as in "New: A; B. Resolved: C."); a finding without any polarity counts as
  new. Reference findings that map to no concept of :mod:`.concepts` are left out and counted.
- ischemia: new acute ischemia or an old pattern, against the angiography verdict (``reference["acute"]``).
- sequence: the order of the images in the answer: exact order, and the share of image pairs in the right order.
- flip (condition D only): the answer agrees better with the reference of a reader who follows the (wrong) stamps
  (``reference_if_stamps_followed``) than with the true reference.

Every estimate has a 95% interval from the benchmark's patient-cluster bootstrap (``tasks.yaml`` seed and replicates),
so conditions and layouts are compared paired, on the same draws.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from . import concepts, metrics
from .bootstrap import ClusterBootstrap, interval, paired_difference
from .parsers import normalize, yes_no
from .tasks import load_tasks

#: Display names of the question generator back to the 77-class labels (qagen.longitudinal.DISPLAY, inverted).
LABEL_OF = {"Atrial fibrillation": "Afib", "ST downsloping": "ST downslopping", "ST upsloping": "ST upslopping"}
_LEXICON = [(code, re.compile(pattern)) for code, pattern in concepts.LEXICON if code in concepts.FINDINGS]
_RESOLVED = re.compile(
    r"\b(?:resolved|resolution|resolving|no longer|disappear\w*|gone|normali[sz]\w*|regress\w*|reverted|returned to"
    r"|previously present|was present|has improved|improved)\b"
)
_NEW = re.compile(r"\b(?:new|newly|develop\w*|appear\w*|emerg\w*|onset|now shows|now present|interval development)\b")
_NO_CHANGE = re.compile(
    r"\b(?:no (?:significant |interval |major |relevant |clinically significant )?changes?|unchanged"
    r"|no new findings|essentially the same|no difference)\b"
)
_CLAUSES = re.compile(r"[.;\n]|,(?!\s*\d)")
_NEGATED = re.compile(r"^(?:no|not|without|absence of|negative for|there (?:is|are) no)\b")
_INTERVAL = {
    ("QRS duration", True): re.compile(r"qrs[^.;]*\b(?:widen\w*|wider|increas\w*|prolong\w*|longer|lengthen\w*)"),
    ("QRS duration", False): re.compile(r"qrs[^.;]*\b(?:narrow\w*|decreas\w*|shorter|shorten\w*)"),
    ("QTc", True): re.compile(r"\bqtc?\b[^.;]*\b(?:prolong\w*|increas\w*|longer|lengthen\w*)"),
    ("QTc", False): re.compile(r"\bqtc?\b[^.;]*\b(?:shorten\w*|decreas\w*|shorter)"),
}
_OLD = re.compile(
    r"\b(?:old|pre-?existing|already present|chronic|unchanged|not (?:new|acute)|no (?:new )?acute|no new"
    r"|was present)\b"
)
_ACUTE = re.compile(r"\b(?:acute|new ischemi\w*|new st|stemi|occlusion|evolving)\b")
_IMAGE_LIST = re.compile(r"images?\s*(\d)((?:\s*(?:,|->|→|>|then|and|followed by)\s*(?:image\s*)?\d)+)")
_IMAGE = re.compile(r"image\s*(\d)")


def finding_concepts(name: str) -> set[str]:
    """Finding concepts of a reference finding (display name or 77-class label)."""
    return concepts.label_concepts(LABEL_OF.get(name, name)) & concepts.FINDINGS


def reference_pairs(ref: dict[str, Any]) -> tuple[set[tuple[str, str]], int]:
    """(polarity, concept) pairs of a change reference, and the number of findings left out (no concept)."""
    pairs: set[tuple[str, str]] = set()
    left_out = 0
    for polarity in ("new", "resolved"):
        for name in ref.get(polarity, []):
            codes = finding_concepts(str(name))
            left_out += not codes
            pairs |= {(polarity, c) for c in codes}
    for i in ref.get("intervals", []):
        pairs.add(("interval", f"{i['measure']}|{'up' if i['to_ms'] > i['from_ms'] else 'down'}"))
    return pairs, left_out


def answer_pairs(text: str) -> set[tuple[str, str]]:
    """(polarity, concept) pairs and interval changes stated in a change answer."""
    pairs: set[tuple[str, str]] = set()
    state = "new"
    for clause in _CLAUSES.split(normalize(text)):
        clause = clause.strip(" -:*")
        if not clause:
            continue
        marks = sorted(
            [(m.start(), "resolved") for m in _RESOLVED.finditer(clause)]
            + [(m.start(), "new") for m in _NEW.finditer(clause)]
        )
        if _NEGATED.match(clause) and not any(p == "resolved" for _, p in marks):
            continue
        for code, pattern in _LEXICON:
            for m in pattern.finditer(clause):
                before = [p for pos, p in marks if pos <= m.start()]
                after = [p for pos, p in marks if pos > m.start()]
                pairs.add((before[-1] if before else after[0] if after else state, code))
        if marks:
            state = marks[-1][1]
    text_l = normalize(text)
    for (measure, up), pattern in _INTERVAL.items():
        if pattern.search(text_l):
            pairs.add(("interval", f"{measure}|{'up' if up else 'down'}"))
    return pairs


def says_no_change(text: str) -> bool:
    return bool(_NO_CHANGE.search(normalize(text))) and not answer_pairs(text)


def acute_answer(text: str) -> bool | None:
    """True: new acute ischemia; False: an old pattern or no new acute ischemia; None: not stated.

    A leading Yes/No decides; otherwise the first sentence that states either decides (an answer can name old findings
    after its verdict, as the reference answers do)."""
    head = yes_no(text)
    if head is not None:
        return head
    for sentence in re.split(r"[.\n]", normalize(text)):
        if _OLD.search(sentence):
            return False
        if _ACUTE.search(sentence):
            return True
    return None


def order_answer(text: str, n: int) -> list[int] | None:
    """The order of images 1..n given in the answer, or None when it does not name each image once."""
    t = normalize(text)
    sentence = next((s for s in re.split(r"[.\n]", t) if re.search(r"order|chronolog|earliest|first", s)), t)
    m = _IMAGE_LIST.search(sentence)
    digits = (
        [int(m.group(1)), *map(int, re.findall(r"\d", m.group(2)))] if m else [int(d) for d in _IMAGE.findall(sentence)]
    )
    seen: list[int] = []
    for d in digits:
        if d not in seen:
            seen.append(d)
    return seen if sorted(seen) == list(range(1, n + 1)) else None


def concordance(pred: list[int], ref: list[int]) -> float:
    """Share of image pairs whose relative order in ``pred`` is that of ``ref``."""
    pos = {img: k for k, img in enumerate(pred)}
    pairs = [(a, b) for i, a in enumerate(ref) for b in ref[i + 1 :]]
    return float(np.mean([pos[a] < pos[b] for a, b in pairs])) if pairs else 1.0


def _f1(pred: set[Any], ref: set[Any]) -> tuple[int, int, int, float]:
    tp, fp, fn = len(pred & ref), len(pred - ref), len(ref - pred)
    return tp, fp, fn, 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def score_item(
    question_type: str, value: object, reference: dict[str, Any], stamp_reference: dict[str, Any] | None, n_images: int
) -> dict[str, Any]:
    """Item scores of one answer (see the module docstring); a missing answer scores as an empty one."""
    answer = "" if value is None or (isinstance(value, float) and value != value) else str(value)
    out: dict[str, Any] = {"parsed": bool(normalize(answer))}
    if question_type == "change":
        ref, left_out = reference_pairs(reference)
        pred = answer_pairs(answer)
        tp, fp, fn, f1 = _f1(pred, ref)
        out.update(
            tp=tp,
            fp=fp,
            fn=fn,
            f1=f1,
            left_out=left_out,
            no_change_ok=float(says_no_change(answer) == bool(reference.get("no_change"))),
        )
        if stamp_reference is not None:
            stamp, _ = reference_pairs(stamp_reference)
            out["flip"] = None if stamp == ref else float(_f1(pred, stamp)[3] > f1)
    elif question_type == "ischemia":
        acute = acute_answer(answer)
        out.update(parsed=acute is not None, score=float(acute is not None and acute == bool(reference["acute"])))
    elif question_type == "sequence":
        order = order_answer(answer, n_images)
        ref_order = [int(i) for i in reference["order"]]
        out.update(
            parsed=order is not None,
            exact=float(order == ref_order),
            concordance=0.0 if order is None else concordance(order, ref_order),
            names_change=float(bool(finding_concepts(str(reference["irreversible"])) & concepts.concepts(answer))),
        )
        if stamp_reference is not None:
            stamp_order = [int(i) for i in stamp_reference["order"]]
            out["flip"] = None if stamp_order == ref_order else float(order == stamp_order)
    else:
        raise ValueError(f"unknown longitudinal question type {question_type!r}")
    return out


def score_items(questions: pd.DataFrame, answers: pd.Series) -> pd.DataFrame:
    """One row of item scores per question that has an answer row (a missing answer scores as an empty answer)."""
    rows = []
    for q in questions.itertuples(index=False):
        ref = json.loads(str(q.reference))
        stamp = json.loads(str(q.reference_if_stamps_followed)) if str(q.condition) == "D" else None
        n = len(json.loads(str(q.ecg_ids)))
        s = score_item(str(q.question_type), answers.get(str(q.qa_id), ""), ref, stamp, n)
        rows.append(
            {
                "qa_id": q.qa_id,
                "question_type": q.question_type,
                "condition": q.condition,
                "layout": q.layout,
                "patient_id": str(q.patient_id),
                **s,
            }
        )
    return pd.DataFrame(rows)


#: (question type, metric, item column or "micro_f1", description)
METRICS = [
    ("change", "f1_micro", "micro_f1", "set F1 of (new | resolved, finding) pairs and interval changes, micro"),
    ("change", "f1_item", "f1", "mean item F1 (1.0 for a correct 'no significant change')"),
    ("change", "no_change_accuracy", "no_change_ok", "says 'no significant change' exactly when there is none"),
    ("change", "flip_rate", "flip", "condition D: agrees better with the stamps than with the true order"),
    ("ischemia", "accuracy", "score", "new acute ischemia against an old pattern (angiography verdict)"),
    ("sequence", "exact_order", "exact", "the order of all images is right"),
    ("sequence", "pair_order", "concordance", "share of image pairs in the right order"),
    ("sequence", "names_change", "names_change", "the answer names the irreversible change"),
    ("sequence", "flip_rate", "flip", "condition D: the order follows the stamps"),
]


def summarise(items: pd.DataFrame, name: str, replicates: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimates with 95% intervals per question type, metric, condition and layout; and paired condition
    differences (A-C, A-B, B-C, D-C, D-A) and layout differences (side by side - separate) on the same draws."""
    tasks = load_tasks()
    boot = ClusterBootstrap(items["patient_id"], replicates or tasks["bootstrap"]["replicates"], tasks["seed"])
    rows, reps = [], {}
    for (qtype, cond, layout), g in items.groupby(["question_type", "condition", "layout"]):
        weights = boot.weights(g["patient_id"])
        for mtype, metric, col, _ in METRICS:
            if mtype != qtype or (col not in g.columns and col != "micro_f1"):
                continue
            if col == "micro_f1":
                est, rep = (
                    metrics.micro_f1(g.tp, g.fp, g.fn, np.ones(len(g))),
                    metrics.micro_f1(g.tp, g.fp, g.fn, weights),
                )
                n = len(g)
            else:
                ok = g[col].notna().to_numpy()
                if not ok.any():
                    continue
                x = g[col].to_numpy(dtype=np.float64)[ok]
                est, rep = metrics.mean(x, np.ones(int(ok.sum()))), metrics.mean(x, weights[:, ok])
                n = int(ok.sum())
            reps[(qtype, metric, cond, layout)] = (float(est), rep)
            parsed = float(g["parsed"].mean())
            rows.append(
                {
                    "model": name,
                    "question_type": qtype,
                    "metric": metric,
                    "condition": cond,
                    "layout": layout,
                    "n": n,
                    **interval(float(est), rep),
                    "parsed": round(parsed, 4),
                }
            )
    diffs = []
    for (qtype, metric, cond, layout), (est, rep) in reps.items():
        for other in {"A": ("C", "B"), "B": ("C",), "D": ("C", "A")}.get(str(cond), ()):
            if (qtype, metric, other, layout) not in reps:
                continue
            o_est, o_rep = reps[(qtype, metric, other, layout)]
            diffs.append(
                {
                    "model": name,
                    "question_type": qtype,
                    "metric": metric,
                    "contrast": f"{cond} - {other}",
                    "layout": layout,
                    **paired_difference(est, rep, o_est, o_rep),
                }
            )
        if layout == "side_by_side" and (qtype, metric, cond, "separate") in reps:
            o_est, o_rep = reps[(qtype, metric, cond, "separate")]
            diffs.append(
                {
                    "model": name,
                    "question_type": qtype,
                    "metric": metric,
                    "contrast": f"side_by_side - separate ({cond})",
                    "layout": "both",
                    **paired_difference(est, rep, o_est, o_rep),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def floor_answers(questions: pd.DataFrame) -> pd.Series:
    """Constant answers: 'No significant change.', 'No new acute ischemia: an old pattern.', and images in the order
    shown (never the true order: a sequence is never shown in order)."""
    out = {}
    for q in questions.itertuples(index=False):
        n = len(json.loads(str(q.ecg_ids)))
        out[str(q.qa_id)] = {
            "change": "No significant change.",
            "ischemia": "No new acute ischemia: an old pattern.",
            "sequence": "Chronological order: " + ", ".join(f"Image {k}" for k in range(1, n + 1)) + ".",
        }[str(q.question_type)]
    return pd.Series(out)


def left_out_findings(questions: Iterable[str]) -> int:
    """Number of reference findings (over the given reference JSON strings) that map to no concept."""
    return sum(reference_pairs(json.loads(r))[1] for r in questions)
