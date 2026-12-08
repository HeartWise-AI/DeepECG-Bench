"""How each question is judged: its route, its ground truth, the reader prompts, and the per-question score.

Every answer is scored as given, through the judge's language model:

- ``findings``: free-text interpretation, JSON interpretation and open findings questions (``category_*`` whose
  reference has no leading Yes/No). Scored by the ECG LLM judge's ``InterpretationJudge`` unchanged (ontology F1 of the
  extracted findings minus its critical-claim penalty, with its own text-similarity fallbacks).
- reader routes: the judge's model reads what the answer states (never the reference, never correctness):
  ``yesno`` (``category_*`` with a Yes/No reference, structural heart disease), ``status`` (classification), ``lvef``,
  ``afrisk`` (AF risk) and ``coronary`` (acute occlusion, culprit artery). The reading is compared with the truth.

Ported unchanged from the scripts that produced the published judge results.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from .engine import judges_module

READER_ROUTE = {
    "classification": "status",
    "structural_heart_disease": "yesno",
    "lvef": "lvef",
    "afib_risk": "afrisk",
    "acs_severity": "coronary",
    "culprit_artery": "coronary",
}
READERS = ("yesno", "status", "lvef", "afrisk", "coronary")

COMMON = (
    "You read an answer that another system gave to a question about a 12-lead ECG. Report only what the answer "
    "states. Do not judge whether the answer is correct and do not add your own ECG knowledge. If the answer hedges "
    'but clearly leans one way ("probably", "likely", "suggests", "consistent with"), report that side. If the '
    'answer ends with a final answer line (for example "Answer: no"), that line decides. If the answer refuses, says '
    'it cannot tell, gives no reply to the question, or contradicts itself, report "not stated".\n\n'
)
PROMPTS = {
    "yesno": COMMON
    + (
        'The question is a yes/no question. Return a JSON object {"answer": "yes" | "no" | "not stated"}, where '
        '"yes" means the answer replies yes to the question as asked and "no" means it replies no. Read the reply relative '
        'to the question: for "Are the T waves normal?", an answer saying the T waves are normal is "yes"; for "Is there '
        'left ventricular hypertrophy?", an answer saying there is no LVH is "no".'
    ),
    "status": COMMON
    + (
        'Return a JSON object {"status": "normal" | "borderline" | "abnormal" | "not stated"}: the overall '
        'classification of the ECG that the answer states. "normal": normal ECG, within normal limits, or no significant '
        'abnormality. "borderline": borderline ECG or only minor/nonspecific changes, and the answer does not call it '
        'abnormal. "abnormal": abnormal or pathological ECG, or a significant abnormal finding stated as present. Use the '
        'question to read a bare Yes/No: for "Is this a normal ECG?" a "No" means abnormal; for "Should I be concerned '
        'about this ECG?" or "Is urgent action needed?" a "Yes" means abnormal and a "No" means normal.'
    ),
    "lvef": COMMON
    + (
        "The question asks about the left ventricular ejection fraction (LVEF) or LV function. Return a JSON object "
        '{"lvef_percent": number or null, "lvef_category": "normal" | "mildly reduced" | "moderately reduced" | '
        '"severely reduced" | "not stated"}. lvef_percent: the single LVEF value the answer gives as its estimate (for a '
        'range, its midpoint); null if it gives no value. lvef_category: the category the answer states ("preserved" = '
        'normal); "not stated" if it states none. If the answer only says that an ECG cannot measure the LVEF and gives no '
        'estimate, return null and "not stated".'
    ),
    "afrisk": COMMON
    + (
        "The question asks about this patient's risk of developing atrial fibrillation (AF) in the future. Return a JSON "
        'object {"af_risk": "low" | "moderate" | "high" | "not stated"}: the risk level the answer states for this '
        'patient. "unlikely to develop AF" = low; "likely to develop AF" = moderate unless the answer says high; a bare '
        '"Yes" to "Will this patient develop AF?" = high and a bare "No" = low. General population figures without a '
        'level for this patient are "not stated".'
    ),
    "coronary": COMMON
    + (
        "The question asks about an acute coronary occlusion and its culprit artery. Return a JSON object "
        '{"acute_occlusion": "yes" | "no" | "not stated", "occlusion_type": "complete" | "incomplete" | '
        '"not stated", "culprit_vessel": "LAD" | "RCA" | "LCx" | "LM" | "not stated", "culprit_segment": '
        '"proximal" | "mid" | "distal" | "not stated"}. Group branches with their parent artery: diagonal -> LAD; right '
        "ventricular branch -> RCA; obtuse marginal -> LCx. An answer that names a culprit artery for an acute occlusion "
        'states acute_occlusion "yes".'
    ),
}
ALLOWED: dict[str, dict[str, set[str]]] = {
    "yesno": {"answer": {"yes", "no", "not stated"}},
    "status": {"status": {"normal", "borderline", "abnormal", "not stated"}},
    "lvef": {"lvef_category": {"normal", "mildly reduced", "moderately reduced", "severely reduced", "not stated"}},
    "afrisk": {"af_risk": {"low", "moderate", "high", "not stated"}},
    "coronary": {
        "acute_occlusion": {"yes", "no", "not stated"},
        "occlusion_type": {"complete", "incomplete", "not stated"},
        "culprit_vessel": {"LAD", "RCA", "LCx", "LM", "not stated"},
        "culprit_segment": {"proximal", "mid", "distal", "not stated"},
    },
}


def route(category: str, reference: str) -> str:
    if category in ("interpretation", "json_interpretation"):
        return "findings"
    if category in READER_ROUTE:
        return READER_ROUTE[category]
    if category.startswith("category_"):
        return "yesno" if re.match(r"(?i)^\s*(yes|no)\b", str(reference)) else "findings"
    raise ValueError(f"no route for category {category}")


def text_key(text: str) -> str:
    """Key of a text in the findings cache."""
    return hashlib.sha1(str(text).strip().encode()).hexdigest()[:16]


def reader_key(rt: str, question: str, answer: str) -> str:
    """Key of a (reader, question, answer) triple in the reader cache."""
    return hashlib.sha1(f"{rt}\n{question.strip()}\n{str(answer).strip()}".encode()).hexdigest()[:16]


def lvef_category(x: float | None) -> str | None:
    if x is None:
        return None
    return (
        "severely reduced" if x < 30 else "moderately reduced" if x < 45 else "mildly reduced" if x < 55 else "normal"
    )


def vessel_group(name: str) -> str | None:
    n = name.lower()
    if "left main" in n:
        return "LM"
    if "lad" in n or "diagonal" in n:
        return "LAD"
    if "rca" in n or "right ventricular" in n:
        return "RCA"
    if "circumflex" in n or "obtuse marginal" in n:
        return "LCx"
    return None


def _segment(text: str) -> str:
    return next((s for s in ("proximal", "mid", "distal") if s in text.lower()), "not stated")


def truth(rt: str, category: str, reference: str, ecg_type: str | None) -> dict[str, Any]:
    """The ground truth of one question from its reference answer (and ``ecg_type`` for classification)."""
    judges = judges_module()
    ref = str(reference)
    if rt == "yesno":
        lab, _ = judges._extract_binary_label(judges.normalize_text(ref))
        return {"answer": lab}
    if rt == "status":
        return {
            "status": {"normal": "normal", "borderline": "borderline", "pathological": "abnormal"}.get(str(ecg_type))
        }
    if rt == "lvef":
        m = re.search(r"is (\d+(?:\.\d+)?)% \(([^)]+)\)", ref)
        return {"lvef_percent": float(m.group(1)), "lvef_category": m.group(2)} if m else {}
    if rt == "afrisk":
        r = ref.lower()
        level = (
            "low"
            if r.startswith("low risk")
            else "moderate"
            if r.startswith("moderate risk")
            else "high"
            if r.startswith("yes") and "high risk" in r
            else None
        )
        return {"af_risk": level}
    if rt == "coronary":
        if category == "culprit_artery":
            m = re.search(r"(?i)culprit artery is the (.+?) with (complete|incomplete) occlusion", ref)
            if not m:
                return {}
            return {
                "acute_occlusion": "yes",
                "occlusion_type": m.group(2).lower(),
                "culprit_vessel": vessel_group(m.group(1)),
                "culprit_segment": _segment(m.group(1)),
            }
        lab, _ = judges._extract_binary_label(judges.normalize_text(ref))
        out: dict[str, Any] = {"acute_occlusion": lab}
        if lab == "yes":
            m = re.search(r"(?i)(complete|incomplete) occlusion; culprit is the ([^;.]+)", ref)
            if m:
                out.update(
                    occlusion_type=m.group(1).lower(),
                    culprit_vessel=vessel_group(m.group(2)),
                    culprit_segment=_segment(m.group(2)),
                )
        return out
    raise ValueError(rt)


def clean(rt: str, out: Any) -> tuple[dict[str, Any], bool]:
    """Keep only allowed values; anything else becomes 'not stated' (and the reading is flagged invalid)."""
    if not isinstance(out, dict):
        return dict.fromkeys(ALLOWED[rt], "not stated") | ({"lvef_percent": None} if rt == "lvef" else {}), True
    bad, res = False, {}
    for f, ok in ALLOWED[rt].items():
        v = out.get(f)
        v = v.strip() if isinstance(v, str) else v
        if rt == "coronary" and f == "culprit_vessel" and isinstance(v, str):
            v = {"lad": "LAD", "rca": "RCA", "lcx": "LCx", "lm": "LM"}.get(v.lower(), v)
        elif isinstance(v, str) and f != "culprit_vessel":
            v = v.lower()
        if v not in ok:
            bad, v = True, "not stated"
        res[f] = v
    if rt == "lvef":
        x = out.get("lvef_percent")
        try:
            res["lvef_percent"] = None if x is None else float(x)
        except (TypeError, ValueError):
            res["lvef_percent"], bad = None, True
    return res, bad


def score_reading(rt: str, category: str, out: dict[str, Any], t: dict[str, Any]) -> tuple[float, bool, float | None]:
    """(score, not stated, absolute LVEF error) of one reader-route question."""
    if rt == "yesno":
        return float(out["answer"] == t["answer"]), out["answer"] == "not stated", None
    if rt == "status":
        ok = (
            out["status"] in ("borderline", "abnormal") if t["status"] == "borderline" else out["status"] == t["status"]
        )
        return float(ok), out["status"] == "not stated", None
    if rt == "lvef":
        x = out["lvef_percent"]
        cat = (
            lvef_category(x)
            if x is not None
            else (None if out["lvef_category"] == "not stated" else out["lvef_category"])
        )
        return float(cat == t["lvef_category"]), cat is None, (abs(x - t["lvef_percent"]) if x is not None else None)
    if rt == "afrisk":
        return float(out["af_risk"] == t["af_risk"]), out["af_risk"] == "not stated", None
    if rt == "coronary":
        f = "culprit_vessel" if category == "culprit_artery" else "acute_occlusion"
        return float(out[f] == t[f]), out[f] == "not stated", None
    raise ValueError(rt)
