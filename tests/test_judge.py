"""The judge module on the synthetic release, with a fake provider (no API calls)."""

from __future__ import annotations

import gzip
import json

import pandas as pd
import pytest

pytest.importorskip("requests")

from deepecg_bench.cli import main
from deepecg_bench.judge import JudgeCache, MissingJudgementsError, fill, questions, score_answers
from deepecg_bench.judge.rules import clean, reader_key, route, score_reading, text_key, truth
from deepecg_bench.judge.score import OVERALL
from golden_cases import RELEASE


class FakeProvider:
    """Findings = sorted words of the text; readings = what `truth` gives for the answer read as a reference."""

    model = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def extract_findings(self, text: str) -> tuple[list[str], str | None]:
        self.calls += 1
        return sorted(set(text.lower().split()))[:5], None

    def read(self, rt: str, question: str, answer: str) -> tuple[object, str | None]:
        self.calls += 1
        t = truth(rt, "culprit_artery" if "culprit" in question.lower() else "", answer, "normal")
        if rt == "status":
            t = {"status": "normal"}
        return {k: ("not stated" if v is None else v) for k, v in t.items()}, None


def test_routes_and_truth():
    assert route("interpretation", "x") == "findings"
    assert route("category_rhythm", "Yes - sinus rhythm") == "yesno"
    assert route("category_rhythm", "Sinus rhythm") == "findings"
    assert route("afib_risk", "Low risk") == "afrisk"
    assert truth("lvef", "lvef", "The left ventricular ejection fraction is 40% (moderately reduced)", None) == {
        "lvef_percent": 40.0,
        "lvef_category": "moderately reduced",
    }
    assert truth("coronary", "culprit_artery", "The culprit artery is the Mid RCA with complete occlusion", None) == {
        "acute_occlusion": "yes",
        "occlusion_type": "complete",
        "culprit_vessel": "RCA",
        "culprit_segment": "mid",
    }
    assert truth("status", "classification", "", "pathological") == {"status": "abnormal"}


def test_clean_and_score_reading():
    out, bad = clean("coronary", {"acute_occlusion": "Yes", "culprit_vessel": "lad"})
    assert out["culprit_vessel"] == "LAD" and out["acute_occlusion"] == "yes" and bad  # missing fields -> not stated
    assert clean("yesno", "not a dict") == ({"answer": "not stated"}, True)
    assert score_reading("status", "classification", {"status": "abnormal"}, {"status": "borderline"})[0] == 1.0
    s, ns, err = score_reading(
        "lvef",
        "lvef",
        {"lvef_percent": 38.0, "lvef_category": "normal"},
        {"lvef_percent": 40.0, "lvef_category": "moderately reduced"},
    )
    assert (s, ns, err) == (1.0, False, 2.0)  # a stated value decides the category


def test_fill_then_score_offline(tmp_path):
    qa = pd.read_parquet(RELEASE / "qa_pairs.parquet")
    answers = qa.set_index("qa_id").generated_answer  # the reference answers as the model's answers
    with pytest.raises(MissingJudgementsError):
        score_answers(answers, RELEASE, JudgeCache())
    provider = FakeProvider()
    texts, reads, errors = fill(answers, RELEASE, JudgeCache(), tmp_path, provider, workers=4)
    assert errors == 0 and texts > 0 and reads > 0 and provider.calls == texts + reads
    again = FakeProvider()
    assert fill(answers, RELEASE, JudgeCache.load(tmp_path), tmp_path, again) == (0, 0, 0) and again.calls == 0
    per, summary = score_answers(answers, RELEASE, JudgeCache.load(tmp_path), name="reference")
    assert len(per) == len(qa) and summary.category.iloc[-1] == OVERALL
    assert per[per.route == "findings"].score.eq(1.0).all()  # same text, same findings
    assert per[per.route.isin(["yesno", "afrisk", "lvef"])].score.eq(1.0).all()
    subset = sorted(qa.ecg_id.unique())[:20]
    per20, _ = score_answers(answers, RELEASE, JudgeCache.load(tmp_path), subset)
    assert set(per20.ecg_id) == set(subset) and len(per20) == len(questions(RELEASE, subset))


def test_package_cache_format_and_cli(tmp_path):
    qa = pd.read_parquet(RELEASE / "qa_pairs.parquet")
    answers = qa.set_index("qa_id").generated_answer
    filled = tmp_path / "filled"
    fill(answers, RELEASE, JudgeCache(), filled, FakeProvider(), workers=2)
    loaded = JudgeCache.load(filled)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    pd.DataFrame(
        {
            "text_key": list(loaded.findings),
            "findings": [json.dumps(v) for v in loaded.findings.values()],
            "fallback": False,
            "findings_resent": "",
        }
    ).to_csv(pkg / "findings.csv.gz", index=False)
    pd.DataFrame(
        {
            "key": list(loaded.readings),
            "reader": "x",
            "output": [json.dumps(v) for v in loaded.readings.values()],
            "invalid": False,
        }
    ).to_csv(pkg / "readers.csv.gz", index=False)
    with gzip.open(pkg / "findings.csv.gz", "rt") as f:
        assert f.readline().startswith("text_key")
    assert JudgeCache.load(pkg).findings == loaded.findings
    answers.rename("answer_text").rename_axis("qa_id").reset_index().to_csv(tmp_path / "answers.csv", index=False)
    out = tmp_path / "result"
    main(
        [
            "judge",
            "score",
            "--answers",
            str(tmp_path / "answers.csv"),
            "--release",
            str(RELEASE),
            "--cache",
            str(pkg),
            "--out",
            str(out),
        ]
    )
    summary = pd.read_csv(out / "judge_summary.csv")
    assert summary.category.iloc[-1] == OVERALL and (out / "judge_manifest.json").exists()
    k = text_key(qa.generated_answer.iloc[0])
    assert k in loaded.findings and reader_key("yesno", " q ", " a ") == reader_key("yesno", "q", "a")
