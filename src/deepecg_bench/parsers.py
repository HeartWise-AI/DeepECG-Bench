"""Parse free-text answers into typed values (yes/no, risk level, LVEF, ECG class, coronary findings, JSON).

Parsers are strict: an answer that cannot be read returns None and is scored as wrong.
"""

from __future__ import annotations

import json
import re
from typing import Optional

_PREAMBLE = re.compile(r"^[\s*_#>:\-\"'`]*(?:(?:answer|response|assistant)\s*:\s*)?", re.I)


def normalize(text) -> str:
    return _PREAMBLE.sub("", str(text if text is not None else "")).strip().lower()


def yes_no(text) -> Optional[bool]:
    """Leading Yes/No of an answer ("Yes - ...", "No."); None if the answer does not open with one."""
    m = re.match(r"(yes|no)\b", normalize(text))
    return None if m is None else m.group(1) == "yes"


def answer_body(text) -> str:
    """The answer without its leading Yes/No."""
    return re.sub(r"^(?:yes|no)\b[\s,.:;\-]*", "", normalize(text))


_NEGATION = r"\b(?:no|not|without|absence of|negative for|unlikely|rule out)\b"


def binary_answer(text, positive_terms) -> Optional[bool]:
    """Yes/No from the leading word, else from whether a positive term is stated or negated."""
    head = yes_no(text)
    if head is not None:
        return head
    t = normalize(text)
    for term in positive_terms:
        if term in t:
            return not re.search(_NEGATION + r"[^.;]*" + re.escape(term), t)
    return None


SHD_TERMS = ("structural heart disease",)
ACCO_TERMS = ("acute coronary occlusion", "acute occlusion")


def afib_risk_level(text) -> Optional[int]:
    """Incident-AFib risk: 0 low, 1 moderate, 2 high."""
    t = normalize(text)[:200]
    found = {
        level
        for level, pattern in ((2, r"\bhigh\s+risk"), (1, r"\b(?:moderate|intermediate)\s+risk"), (0, r"\blow\s+risk"))
        if re.search(pattern, t)
    }
    return found.pop() if len(found) == 1 else None


def ef_percent(text) -> Optional[float]:
    """First percentage in 0-100 (e.g. 'The left ventricular ejection fraction is 45% (mildly reduced)')."""
    for m in re.finditer(r"(\d{1,3}(?:\.\d+)?)\s*%", str(text)):
        value = float(m.group(1))
        if 0 <= value <= 100:
            return value
    return None


def ef_category(text) -> Optional[str]:
    t = normalize(text)
    for category in ("severely reduced", "moderately reduced", "mildly reduced"):
        if category in t:
            return category
    return "normal" if re.search(r"\(normal\)|\bnormal\b|preserved", t) else None


def ecg_class(text) -> Optional[str]:
    """normal / borderline / abnormal from a classification answer (the leading Yes/No depends on the question)."""
    t = normalize(text)
    if not t:
        return None
    if "borderline" in t or "minor finding" in t:
        return "borderline"
    if (
        "no significant abnormalit" in t
        or re.search(r"\bnormal\s+ecg\b|\becg is normal\b", t)
        or "within normal limits" in t
    ):
        return "normal"
    if re.search(r"\babnormal\s+ecg\b", t) or "pathological finding" in t or "significant abnormalit" in t:
        return "abnormal"
    return None


# Culprit segments as named in the dataset's answers, and their vessel
CULPRIT_SEGMENTS = {
    "proximal lad": "LAD",
    "mid lad": "LAD",
    "first diagonal": "LAD",
    "second diagonal": "LAD",
    "proximal circumflex": "LCX",
    "mid circumflex": "LCX",
    "first obtuse marginal": "LCX",
    "second obtuse marginal": "LCX",
    "third obtuse marginal": "LCX",
    "proximal rca": "RCA",
    "mid rca": "RCA",
    "distal rca": "RCA",
    "first right ventricular branch": "RCA",
    "second right ventricular branch": "RCA",
    "right posterior ventricular": "RCA",
    "left main": "LM",
    "ramus": "RAMUS",
    "saphenous or mammary graft": "GRAFT",
}
_VESSEL_WORDS = [
    ("LAD", r"\blad\b|left anterior descending|diagonal"),
    ("LCX", r"\blcx\b|\bcx\b|circumflex|obtuse marginal"),
    ("RCA", r"\brca\b|right coronary"),
    ("LM", r"left main"),
    ("RAMUS", r"\bramus\b"),
    ("GRAFT", r"\bgraft\b"),
]


def coronary_answer(text) -> dict:
    """Acute occlusion (yes/no), completeness, culprit segment and vessel from an ACS / culprit answer."""
    t = normalize(text)
    segment = next((s for s in sorted(CULPRIT_SEGMENTS, key=len, reverse=True) if s in t), None)
    if segment is not None:
        vessel = CULPRIT_SEGMENTS[segment]
    else:
        vessels = {v for v, pattern in _VESSEL_WORDS if re.search(pattern, t)}
        vessel = vessels.pop() if len(vessels) == 1 else None
    completeness = "incomplete" if "incomplete" in t else ("complete" if re.search(r"\bcomplete\b", t) else None)
    return {
        "acute": binary_answer(text, ACCO_TERMS),
        "completeness": completeness,
        "segment": segment,
        "vessel": vessel,
    }


def heart_rate(text) -> Optional[float]:
    s = str(text)
    m = re.search(r"hr[:\s]*([0-9]+(?:\.[0-9]+)?)\s*bpm", s, re.I) or re.search(r"([0-9]+(?:\.[0-9]+)?)\s*bpm", s, re.I)
    return float(m.group(1)) if m else None


def parse_json(text) -> Optional[dict]:
    """A JSON object from the whole answer, a ```json fence, or the outermost {...}."""
    s = str(text).strip()
    candidates = [s]
    fence = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if fence:
        candidates.append(fence.group(1))
    if "{" in s and "}" in s:
        candidates.append(s[s.index("{") : s.rindex("}") + 1])
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    return None
