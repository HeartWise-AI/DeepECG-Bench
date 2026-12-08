"""Clinical concepts named in English ECG text, and the scope each question asks about.

The same extractor reads the reference answer and the model's answer, so scoring does not depend on wording that
only one generator uses. The lexicon follows the 77-class label names and common report phrasing.
"""

from __future__ import annotations

import re

LEXICON = [
    ("SINUS", r"(?<!non-)\bsinus\b|\bsinusal\b"),
    ("BRADY", r"bradycardi"),
    ("SINUS_TACHY", r"sinus tachy"),
    ("ATRIAL_TACHY", r"atrial tachycardia"),
    ("AFIB", r"atrial fibrillation|\bafib\b"),
    ("FLUTTER", r"flutter"),
    ("JUNCTIONAL", r"junctional"),
    ("ECTOPIC_ATRIAL", r"ectopic atrial"),
    ("SVT", r"supraventricular tachycardia"),
    ("VT", r"(?<!supra)ventricular tachycardia"),
    ("PVC", r"premature ventricular|ventricular extrasystole"),
    ("PAC", r"premature atrial|atrial extrasystole"),
    ("PACED_V", r"ventricular paced|ventricular pacing|\blv pacing"),
    ("PACED_A", r"atrial paced|atrial pacing"),
    ("AVB1", r"1st degree av block|first[- ]degree"),
    ("AVB2", r"2nd degree|second[- ]degree|mobitz"),
    ("AVB3", r"third degree|3rd degree|complete heart block"),
    ("RBBB", r"right bundle branch block"),
    ("LBBB", r"left bundle branch block"),
    ("LAFB", r"left anterior fascicular|left anterior hemiblock"),
    ("LPFB", r"left posterior fascicular|left posterior hemiblock"),
    ("NIVCD", r"intraventricular conduction"),
    ("WPW", r"wolff|pre-excitation|delta wave"),
    ("LVH", r"left ventricular hypertrophy|sv1 \+ rv5|ravl > 11"),
    ("RVH", r"right ventricular hypertrophy|rv1 \+ sv6|r/s ratio"),
    ("LAE", r"left atrial enlargement"),
    ("RAE", r"right atrial enlargement"),
    ("BIATRIAL", r"bi-?atrial enlargement"),
    ("LOW_VOLT", r"low voltage"),
    ("LAD", r"left axis deviation"),
    ("RAD", r"right axis deviation"),
    ("QT_LONG", r"prolonged qt|qt prolong"),
    (
        "OLD_MI",
        r"q waves? in|q wave \(|previous .*(?:\bmi\b|myocardial infarction)|old infarct|qs complex"
        r"|possible old infarction",
    ),
    ("ACUTE_MI", r"acute (?:mi|myocardial infarction)|stemi"),
    ("ST_ELEV", r"st elevation|st segment elevation"),
    ("ST_DEP", r"st depression|st segment depression|downslop"),
    ("T_ABN", r"t wave inversion|t wave abnorm"),
    ("EARLY_REPOL", r"early repolarization"),
    ("PERICARDITIS", r"pericardit"),
    ("NORMAL_ECG", r"within normal limits|\bnormal ecg"),
    ("BORDERLINE_ECG", r"borderline ecg"),
    ("ABNORMAL_ECG", r"abnormal ecg|pathological findings"),
]
_COMPILED = [(code, re.compile(pattern)) for code, pattern in LEXICON]

ECG_CLASS = {"NORMAL_ECG", "BORDERLINE_ECG", "ABNORMAL_ECG"}
RHYTHM = {
    "SINUS",
    "BRADY",
    "SINUS_TACHY",
    "ATRIAL_TACHY",
    "AFIB",
    "FLUTTER",
    "JUNCTIONAL",
    "ECTOPIC_ATRIAL",
    "SVT",
    "VT",
    "PVC",
    "PAC",
    "PACED_V",
    "PACED_A",
}
CONDUCTION = {
    "AVB1",
    "AVB2",
    "AVB3",
    "RBBB",
    "LBBB",
    "LAFB",
    "LPFB",
    "NIVCD",
    "WPW",
    "LAD",
    "RAD",
    "QT_LONG",
    "PACED_V",
    "PACED_A",
}
ISCHEMIA = {"OLD_MI", "ACUTE_MI", "ST_ELEV", "ST_DEP", "T_ABN", "EARLY_REPOL"}
CHAMBER = {"LVH", "RVH", "LAE", "RAE", "BIATRIAL", "LOW_VOLT"}
ARRHYTHMIA = {"AFIB", "FLUTTER", "ATRIAL_TACHY", "JUNCTIONAL", "ECTOPIC_ATRIAL", "SVT", "VT", "PVC", "PAC"}
FINDINGS = RHYTHM | CONDUCTION | ISCHEMIA | CHAMBER | {"PERICARDITIS"}

CATEGORY_SCOPE = {
    "category_rhythm": RHYTHM,
    "category_conduction": CONDUCTION,
    "category_infarct_ischemia": ISCHEMIA,
    "category_chamber_enlargement": CHAMBER,
    "category_pericarditis": {"PERICARDITIS", "ST_ELEV"},
    "category_other": {"QT_LONG", "LOW_VOLT", "EARLY_REPOL", "T_ABN", "WPW", "ST_DEP"},
    "localization_qrs_axis": {"LAD", "RAD"},
}
# Questions about one subject: only that subject's concepts count (lower-case prompt -> scope)
PROMPT_SCOPE = {
    "are there pathological q waves?": {"OLD_MI"},
    "is there evidence of old or new infarction?": {"OLD_MI", "ACUTE_MI"},
    "is there any st elevation or depression?": {"ST_ELEV", "ST_DEP"},
    "what do the st segments show?": {"ST_ELEV", "ST_DEP", "EARLY_REPOL"},
    "is there av dissociation?": {"AVB3"},
    "is av conduction normal?": {"AVB1", "AVB2", "AVB3"},
    "are there any fascicular blocks?": {"LAFB", "LPFB"},
    "are there any bundle branch blocks?": {"RBBB", "LBBB"},
    "what type of block is present if any?": {"AVB1", "AVB2", "AVB3", "RBBB", "LBBB", "LAFB", "LPFB"},
    "are the qrs voltages normal?": {"LVH", "RVH", "LOW_VOLT"},
    "is there biatrial or biventricular enlargement?": {"BIATRIAL", "LVH", "RVH"},
    "is there any arrhythmia present?": ARRHYTHMIA,
    "are there any rhythm abnormalities?": ARRHYTHMIA | {"PACED_V", "PACED_A"},
    "are there any ectopic beats?": {"PVC", "PAC"},
    "is there evidence of pre-excitation?": {"WPW"},
    "is there any heart block present?": {"AVB1", "AVB2", "AVB3"},
    "is there atrial enlargement?": {"LAE", "RAE", "BIATRIAL"},
    "does this ecg show acute mi?": {"ACUTE_MI"},
    "is there early repolarization?": {"EARLY_REPOL"},
}

_NEGATED_CLAUSE = re.compile(r"^(?:no|not|without|absence of|negative for|there (?:is|are) no)\b")
_CLAUSE_SPLIT = re.compile(r"[.;\n]|,(?!\s*\d)")


def concepts(text) -> set:
    """Concepts asserted in `text`. Clauses that open with a negation ("no ST elevation") assert nothing."""
    found = set()
    for clause in _CLAUSE_SPLIT.split(str(text).lower()):
        clause = clause.strip(" -:*")
        if clause and not _NEGATED_CLAUSE.match(clause):
            found.update(code for code, pattern in _COMPILED if pattern.search(clause))
    return found


def label_concepts(label: str) -> set:
    """Concepts of a 77-class label name (some labels, e.g. 'Monomorph', map to none)."""
    return {code for code, pattern in _COMPILED if pattern.search(label.lower())}


def scope_for(category: str, prompt: str):
    """Concepts a question is about; None when the category has no concept scope."""
    key = re.sub(r"\s+", " ", str(prompt).strip().lower())
    return PROMPT_SCOPE.get(key, CATEGORY_SCOPE.get(category))
