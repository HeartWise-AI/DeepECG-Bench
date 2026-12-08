"""Score one answer against the reference answer of its QA pair.

Every scorer returns a dict with `score` (0-1, the item score averaged per category) and `parsed` (whether the
model's answer could be read). Set-valued answers also return tp/fp/fn for micro-F1.

- structural_heart_disease, afib_risk, classification: exact match of the parsed value
- lvef: parsed EF within the tolerance of the reference EF (abs_err kept for MAE)
- acs_severity: acute occlusion yes/no (full = acuteness, completeness and culprit segment all correct)
- culprit_artery: culprit vessel (segment and completeness kept as secondary)
- category_* questions: the Yes/No of the reference must match; when the reference names findings, the score is the
  concept F1 within the question's scope. Open questions without Yes/No are scored by concept F1 alone.
- json_interpretation: (key, label) pairs over the requested keys; labels compared by canonical name
- interpretation: concept F1 between the generated and the reference report (findings only)
"""

from __future__ import annotations

import re

from . import concepts as C
from . import parsers as P


def set_scores(pred: set, ref: set) -> dict:
    tp, fp, fn = len(pred & ref), len(pred - ref), len(ref - pred)
    f1 = 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "f1": f1}


def _exact(ref, pred) -> dict:
    return {"score": float(pred is not None and pred == ref), "parsed": pred is not None}


def _lvef(reference, answer, tolerance) -> dict:
    ref, pred = P.ef_percent(reference), P.ef_percent(answer)
    if pred is None:
        return {"score": 0.0, "parsed": False, "abs_err": None, "category_ok": 0.0}
    return {
        "score": float(abs(pred - ref) <= tolerance),
        "parsed": True,
        "abs_err": abs(pred - ref),
        "category_ok": float(P.ef_category(answer) == P.ef_category(reference)),
    }


def _acs(reference, answer) -> dict:
    ref, pred = P.coronary_answer(reference), P.coronary_answer(answer)
    acute_ok = pred["acute"] is not None and pred["acute"] == ref["acute"]
    full = acute_ok and (
        not ref["acute"]
        or (
            pred["completeness"] == ref["completeness"]
            and (ref["segment"] is None or pred["segment"] == ref["segment"])
        )
    )
    return {"score": float(acute_ok), "parsed": pred["acute"] is not None, "full_ok": float(full)}


def _culprit(reference, answer) -> dict:
    ref, pred = P.coronary_answer(reference), P.coronary_answer(answer)
    return {
        "score": float(pred["vessel"] is not None and pred["vessel"] == ref["vessel"]),
        "parsed": pred["vessel"] is not None,
        "segment_ok": float(pred["segment"] is not None and pred["segment"] == ref["segment"]),
        "completeness_ok": float(pred["completeness"] == ref["completeness"]),
    }


def _category(category, prompt, reference, answer) -> dict:
    scope = C.scope_for(category, prompt) or C.FINDINGS
    ref_head = P.yes_no(reference)
    ref_found = C.concepts(P.answer_body(reference)) & scope
    pred_found = C.concepts(P.answer_body(answer)) & scope
    pred_head = P.yes_no(answer)
    if pred_head is None and ref_head is not None:
        # an answer that names a finding in scope implies "yes"; one that opens with a negation implies "no"
        if pred_found:
            pred_head = True
        elif re.match(r"(?:no|not|there (?:is|are) no|without)\b", P.normalize(answer)):
            pred_head = False
    if ref_head is None:
        return {"score": set_scores(pred_found, ref_found)["f1"], "parsed": bool(P.normalize(answer)), "gate_ok": None}
    gate_ok = pred_head is not None and pred_head == ref_head
    findings = set_scores(pred_found, ref_found)["f1"] if ref_found else 1.0
    return {"score": float(gate_ok) * findings, "parsed": pred_head is not None, "gate_ok": float(gate_ok)}


def _norm_label(label) -> str:
    return re.sub(r"\s+", " ", str(label).strip().lower())


def _json_pairs(obj: dict, keys) -> set:
    pairs = set()
    for key in keys:
        values = obj.get(key) or []
        for value in values if isinstance(values, list) else [values]:
            pairs.add((key, _norm_label(value)))
    return pairs


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _json(reference, answer, cfg, hr_tolerance) -> dict:
    ref, pred = P.parse_json(reference), P.parse_json(answer)
    ref_pairs = _json_pairs(ref, cfg["label_keys"])
    ref_hr = (
        _as_float(ref.get(cfg["hr_key"])) or None
    )  # missing or 0 (= not measured in MUSE): not scored for heart rate
    if pred is None:
        return {
            "score": 0.0,
            "parsed": False,
            "tp": 0,
            "fp": 0,
            "fn": len(ref_pairs),
            "hr_ok": None if ref_hr is None else 0.0,
            "class_ok": 0.0,
        }
    out = set_scores(_json_pairs(pred, cfg["label_keys"]), ref_pairs)
    pred_hr = _as_float(pred.get(cfg["hr_key"]))
    hr_ok = None if ref_hr is None else float(pred_hr is not None and abs(pred_hr - ref_hr) <= hr_tolerance)
    class_ok = _norm_label(pred.get(cfg["class_key"])) == _norm_label(ref.get(cfg["class_key"]))
    return {"score": out.pop("f1"), "parsed": True, **out, "hr_ok": hr_ok, "class_ok": float(class_ok)}


def _report(reference, answer, hr_tolerance) -> dict:
    ref_all, pred_all = C.concepts(reference), C.concepts(answer)
    out = set_scores(pred_all & C.FINDINGS, ref_all & C.FINDINGS)
    ref_hr, pred_hr = P.heart_rate(reference), P.heart_rate(answer)
    ref_cls = ref_all & C.ECG_CLASS
    return {
        "score": out.pop("f1"),
        "parsed": bool(P.normalize(answer)),
        **out,
        "hr_ok": None if ref_hr is None else float(pred_hr is not None and abs(pred_hr - ref_hr) <= hr_tolerance),
        "class_ok": None if len(ref_cls) != 1 else float(pred_all & C.ECG_CLASS == ref_cls),
    }


def score_answer(category: str, prompt: str, reference: str, answer, tasks: dict) -> dict:
    """Item score of `answer` for a QA pair of `category`; a missing answer scores 0."""
    qa_cfg = tasks["qa"]
    answer = "" if answer is None or (isinstance(answer, float) and answer != answer) else str(answer)
    if category == "structural_heart_disease":
        return _exact(P.yes_no(reference), P.binary_answer(answer, P.SHD_TERMS))
    if category == "lvef":
        return _lvef(reference, answer, qa_cfg["lvef_tolerance_pct"])
    if category == "afib_risk":
        return _exact(P.afib_risk_level(reference), P.afib_risk_level(answer))
    if category == "classification":
        return _exact(P.ecg_class(reference), P.ecg_class(answer))
    if category == "acs_severity":
        return _acs(reference, answer)
    if category == "culprit_artery":
        return _culprit(reference, answer)
    if category == "json_interpretation":
        return _json(reference, answer, tasks["json"], qa_cfg["hr_tolerance_bpm"])
    if category == "interpretation":
        return _report(reference, answer, qa_cfg["hr_tolerance_bpm"])
    return _category(category, prompt, reference, answer)
