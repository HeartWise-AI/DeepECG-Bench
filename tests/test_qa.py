import json

from deepecg_bench.qa import score_answer
from deepecg_bench.tasks import load_tasks

TASKS = load_tasks()


def score(category, prompt, reference, answer):
    return score_answer(category, prompt, reference, answer, TASKS)


def test_gate_must_match():
    ref = "No - no bundle branch block"
    assert score("category_conduction", "Are there any bundle branch blocks?", ref, "No")["score"] == 1
    assert score("category_conduction", "Are there any bundle branch blocks?", ref, "Yes - LBBB")["score"] == 0


def test_findings_scored_within_the_question_scope():
    ref = "Yes - Sinus rhythm (HR: 66 bpm); Regular rhythm"
    # left bundle branch block is outside the rhythm question's scope and does not count against the answer
    out = score("category_rhythm", "Can you identify the cardiac rhythm?", ref, "Yes - sinus rhythm with LBBB")
    assert out["score"] == 1
    out = score("category_rhythm", "Can you identify the cardiac rhythm?", ref, "Yes - atrial fibrillation")
    assert out["score"] == 0


def test_open_question_uses_concept_f1():
    ref = "Bradycardia; Sinus rhythm (HR: 50 bpm); Regular rhythm"
    out = score("category_rhythm", "What is the rhythm in this ECG?", ref, "Sinus rhythm")
    assert round(out["score"], 3) == round(2 / 3, 3)


def test_answer_without_yes_no_implies_it():
    ref = "Yes - Q waves in inferior leads (II, III, aVF)"
    out = score("category_infarct_ischemia", "Are there pathological Q waves?", ref, "Q waves in II, III and aVF")
    assert out["score"] == 1


def test_lvef_tolerance_and_missing_answer():
    ref = "The left ventricular ejection fraction is 45% (mildly reduced)"
    assert score("lvef", "What is the ejection fraction?", ref, "about 49%")["score"] == 1
    assert score("lvef", "What is the ejection fraction?", ref, "60%")["score"] == 0
    assert score("lvef", "What is the ejection fraction?", ref, None) == {
        "score": 0.0,
        "parsed": False,
        "abs_err": None,
        "category_ok": 0.0,
    }


def test_acs_full_match_needs_segment():
    ref = "Yes - acute coronary occlusion; complete occlusion; culprit is the Mid LAD"
    out = score(
        "acs_severity", "q", ref, "Yes - acute coronary occlusion; complete occlusion; culprit is the Proximal LAD"
    )
    assert out["score"] == 1 and out["full_ok"] == 0


def test_json_pairs_ignore_unrequested_keys():
    ref = json.dumps(
        {
            "RHYTHM": ["Sinusal", "Regular"],
            "OTHER": ["Monomorph"],
            "heart_rate_bpm": 66,
            "ecg_classification": "pathological",
        }
    )
    pred = json.dumps({"RHYTHM": ["Sinusal"], "heart_rate_bpm": 70, "ecg_classification": "pathological"})
    out = score("json_interpretation", "json", ref, pred)
    assert (out["tp"], out["fp"], out["fn"]) == (1, 0, 1) and out["hr_ok"] == 1 and out["class_ok"] == 1
    assert score("json_interpretation", "json", ref, "not json")["parsed"] is False


def test_report_concepts_ignore_negated_clauses():
    ref = "Sinus rhythm. Left bundle branch block. Abnormal ECG (HR: 70 bpm)"
    out = score("interpretation", "q", ref, "Sinus rhythm, no left bundle branch block. Abnormal ECG. HR 70 bpm")
    assert (out["tp"], out["fn"]) == (1, 1) and out["class_ok"] == 1 and out["hr_ok"] == 1
