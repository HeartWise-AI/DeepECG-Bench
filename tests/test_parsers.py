import pytest

from deepecg_bench import parsers as P


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Yes - structural heart disease is present", True),
        ("No - no structural heart disease", False),
        ("**Yes**, there is", True),
        ("Answer: no.", False),
        ("Probably", None),
        ("Nothing abnormal", None),
    ],
)
def test_yes_no(text, expected):
    assert P.yes_no(text) is expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("The patient has structural heart disease.", True),
        ("There is no evidence of structural heart disease.", False),
        ("Normal study", None),
    ],
)
def test_binary_answer_without_leading_word(text, expected):
    assert P.binary_answer(text, P.SHD_TERMS) is expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Low risk - this patient is unlikely to develop atrial fibrillation in the next 5 years", 0),
        (
            "Moderate risk - this patient is likely to develop atrial fibrillation within 5 years "
            "but not within 2 years",
            1,
        ),
        ("Yes - this patient has a high risk of developing atrial fibrillation within the next 2 years", 2),
        ("Either low risk or high risk", None),
    ],
)
def test_afib_risk_level(text, expected):
    assert P.afib_risk_level(text) == expected


def test_ef():
    assert P.ef_percent("The left ventricular ejection fraction is 45% (mildly reduced)") == 45
    assert P.ef_category("The left ventricular ejection fraction is 45% (mildly reduced)") == "mildly reduced"
    assert P.ef_percent("EF cannot be determined") is None


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Normal ECG; No significant abnormalities detected", "normal"),
        ("No - ECG is normal", "normal"),
        ("Borderline ECG; Minor findings: 1st degree AV block", "borderline"),
        ("No - Abnormal ECG; Pathological findings: Ventricular paced", "abnormal"),
        ("Yes - ECG shows significant abnormalities; Pathological findings: Atrial fibrillation", "abnormal"),
    ],
)
def test_ecg_class(text, expected):
    assert P.ecg_class(text) == expected


def test_coronary_answer():
    out = P.coronary_answer("Yes - acute coronary occlusion; incomplete occlusion; culprit is the Proximal RCA")
    assert out == {"acute": True, "completeness": "incomplete", "segment": "proximal rca", "vessel": "RCA"}
    out = P.coronary_answer("No - obstructive coronary disease without acute occlusion")
    assert out["acute"] is False and out["vessel"] is None
    assert P.coronary_answer("Occlusion of the left anterior descending artery")["vessel"] == "LAD"


def test_parse_json_variants():
    assert P.parse_json('{"RHYTHM": ["Sinusal"]}') == {"RHYTHM": ["Sinusal"]}
    assert P.parse_json('Here:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert P.parse_json('text {"a": 2} trailing') == {"a": 2}
    assert P.parse_json('{"a": [1,') is None


def test_heart_rate():
    assert P.heart_rate("Sinus rhythm (HR: 66 bpm)") == 66
    assert P.heart_rate("no rate") is None
