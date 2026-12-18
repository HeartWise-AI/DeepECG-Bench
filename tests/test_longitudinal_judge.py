"""The longitudinal LLM judge on synthetic patients, with a fake judge model (no API calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("requests")

from deepecg_bench.cli import main
from deepecg_bench.judge import JudgeCache
from deepecg_bench.judge import longitudinal as J
from deepecg_bench.qagen import longitudinal as L
from test_longitudinal import ecg

ST_DEP = "ST depression (lateral - I, avL, V5-V6)"
ST_ELEV = "ST elevation (anterior - V3-V4)"
Q_INF = "Q wave (inferior - II, III, aVF)"


class FakeJudge:
    """Readings: the answer is the JSON reading itself; findings: the text split on ";" (names kept)."""

    model = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def read(self, rt: str, question: str, answer: str) -> tuple[Any, str | None]:
        self.calls += 1
        assert "Days shown to the model, by ECG number:" in question
        try:
            return json.loads(answer), None
        except json.JSONDecodeError:
            return "not JSON", None

    def extract_findings(self, text: str) -> tuple[list[str], str | None]:
        self.calls += 1
        return [t.strip() for t in text.split(";") if t.strip()], None


@pytest.fixture
def qa() -> pd.DataFrame:
    table = pd.DataFrame(
        [
            # P1: AF resolves, LBBB appears with a wider QRS (change + sequence)
            ecg("P1", "E11", "2015-03-01 08:00", "Afib"),
            ecg("P1", "E12", "2016-03-01 09:00", "Left bundle branch block", **{L.QRS: 150.0}),
            # P2: a new anterior ST elevation, acute, 3 days after its prior (change, new ST pattern, ischemia)
            ecg("P2", "E21", "2018-01-01", Q_INF),
            ecg("P2", "E22", "2019-02-01", Q_INF),
            ecg("P2", "E23", "2019-02-04", Q_INF, ST_ELEV, acs_condition_is_acute=1.0),
            # P5: the same lateral ST depression on both ECGs (no change; ST pattern already present)
            ecg("P5", "E51", "2017-01-01", ST_DEP),
            ecg("P5", "E52", "2017-06-01", ST_DEP),
        ]
    )
    return L.build(table)


def right_reading(r: Any) -> dict[str, Any]:
    """What a fully right answer states, as a reading."""
    ref = json.loads(r.reference)
    if r.question_type == "sequence":
        return {"order": ref["order"]}
    if r.question_type == "newischemia":
        kinds = sorted(J._st_kinds(ref))
        return {"verdict": "new" if ref["new"] else "already present", "st_change": kinds}
    if r.question_type == "ischemia":
        return {"verdict": "new acute ischemia" if ref["acute"] else "old pattern"}
    if ref["no_change"]:
        return {"no_change": True}
    ivs = [
        {"measure": "QRS" if i["measure"].startswith("QRS") else "QTc",
         "direction": "longer" if i["to_ms"] > i["from_ms"] else "shorter"}
        for i in ref["intervals"]
    ]  # fmt: skip
    return {"most_recent_image": 2, "new": ref["new"], "resolved": ref["resolved"], "interval_changes": ivs}


def right_answers(qa: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"qa_id": qa["qa_id"], "answer_text": [json.dumps(right_reading(r)) for r in qa.itertuples(index=False)]}
    )


def row(qa: pd.DataFrame, qtype: str, condition: str) -> Any:
    g = qa[(qa.question_type == qtype) & (qa.condition == condition) & (qa.layout == "separate")]
    return next(g.itertuples(index=False))


def test_the_reader_sees_the_days_that_the_model_saw(qa: pd.DataFrame) -> None:
    a, b, c, d = (row(qa, "sequence", k) for k in "ABCD")
    assert J.shown_days(a) == [int(h.split()[-1]) for h in json.loads(a.image_headers)]
    assert J.shown_days(b) == json.loads(b.true_days)
    assert J.shown_days(c) is None
    assert J.shown_days(d) != json.loads(d.true_days)  # the wrong stamps, as the model saw them
    assert J.reader_question("Q?", [0, 366]).endswith("Days shown to the model, by ECG number: 1 = day 0; 2 = day 366.")
    assert J.reader_question("Q?", None).endswith("by ECG number: none.")


def test_a_prompt_change_changes_the_reader_key(qa: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    answers = right_answers(qa).head(3)
    before = J._rows(qa, answers)["key"].tolist()
    monkeypatch.setitem(J.PROMPT_HASH, "l_change", "changed0")
    monkeypatch.setitem(J.PROMPT_HASH, "l_sequence", "changed0")
    monkeypatch.setitem(J.PROMPT_HASH, "l_newst", "changed0")
    monkeypatch.setitem(J.PROMPT_HASH, "l_ischemia", "changed0")
    assert not set(before) & set(J._rows(qa, answers)["key"])


def test_clean_keeps_only_allowed_values() -> None:
    assert J.clean("l_newst", {"verdict": "New", "st_change": ["Depression", "elevation"]}) == (
        {"verdict": "new", "st_change": ["depression", "elevation"]},
        False,
    )
    assert J.clean("l_newst", {"verdict": "new", "st_change": "elevation"})[0]["st_change"] == ["elevation"]
    assert J.clean("l_newst", {"verdict": "probably"}) == ({"verdict": "not stated", "st_change": "not stated"}, True)
    assert J.clean("l_newst", {"verdict": "new", "st_change": ["T wave inversion"]})[1]
    assert J.clean("l_sequence", {"order": ["2", 1]}) == ({"order": [2, 1]}, False)
    assert J.clean("l_sequence", {"order": "not stated"}) == ({"order": "not stated"}, False)
    assert J.clean("l_sequence", {"order": "2, 1"}) == ({"order": "not stated"}, True)
    assert J.clean("l_ischemia", {"verdict": "old pattern"}) == ({"verdict": "old pattern"}, False)
    out, bad = J.clean(
        "l_change", {"most_recent_image": "2", "interval_changes": [{"measure": "qrs", "direction": "Longer"}]}
    )
    assert (out["most_recent_image"], out["interval_changes"], bad) == (
        2,
        [{"measure": "QRS", "direction": "longer"}],
        False,
    )
    assert J.clean("l_change", "not a reading")[1]


def test_a_new_st_answer_needs_the_right_kind_of_st_change() -> None:
    new = {"new": True, "new_ischemic": [ST_DEP], "already_present": []}
    both = {"new": False, "new_ischemic": [], "already_present": [ST_DEP, ST_ELEV, "Acute MI"]}

    def score(verdict: str, kinds: Any, ref: dict[str, Any]) -> dict[str, Any]:
        return J.score_item("newischemia", {"verdict": verdict, "st_change": kinds}, ref, None, 2)

    assert score("new", ["depression"], new)["correct"] == 1.0
    wrong_kind = score("new", ["elevation"], new)
    assert (wrong_kind["correct"], wrong_kind["verdict_ok"]) == (0.0, 1.0)
    assert score("new", ["depression", "elevation"], new)["correct"] == 0.0  # a kind outside the reference
    assert score("new", "not stated", new)["correct"] == 0.0  # no kind named
    assert score("already present", ["depression"], new)["correct"] == 0.0
    assert score("already present", ["elevation"], both)["correct"] == 1.0  # one right kind is enough
    s = score("new", ["depression"], new)
    assert s["sens"] == 1.0 and np.isnan(s["spec"])
    assert score("no ischemic pattern", "not stated", new)["parsed"]


def test_wrong_stamps_follower_of_a_new_st_item() -> None:
    ref = {"new": True, "new_ischemic": [ST_ELEV], "already_present": []}
    no_st = {"new": None, "new_ischemic": [], "already_present": []}  # in the stamp order the later ECG has none

    def flip(verdict: str, stamp: dict[str, Any]) -> Any:
        return J.score_item("newischemia", {"verdict": verdict, "st_change": ["elevation"]}, ref, stamp, 2).get("flip")

    assert flip("no ischemic pattern", no_st) == 1.0
    assert flip("new", no_st) == 0.0
    assert flip("already present", {"new": False, "new_ischemic": [], "already_present": [ST_ELEV]}) == 1.0
    assert flip("new", ref) is None  # the stamps give the same verdict: no flip to count


def test_sequence_order_scores() -> None:
    ref, stamp = {"order": [2, 1, 3]}, {"order": [3, 1, 2]}

    def score(order: Any) -> dict[str, Any]:
        return J.score_item("sequence", {"order": order}, ref, stamp, 3)

    assert (score([2, 1, 3])["exact"], score([2, 1, 3])["concordance"], score([2, 1, 3])["flip"]) == (1.0, 1.0, 0.0)
    assert score([1, 2, 3])["exact"] == 0.0 and score([1, 2, 3])["concordance"] == pytest.approx(2 / 3)
    assert score([3, 1, 2])["flip"] == 1.0
    for bad in ("not stated", [1, 1, 3], [1, 2]):
        assert (score(bad)["parsed"], score(bad)["exact"], score(bad)["concordance"]) == (False, 0.0, 0.0)


def test_change_score_is_the_paper_framework_f1() -> None:
    ref = {
        "new": ["Left bundle branch block"],
        "resolved": ["Atrial fibrillation"],
        "intervals": [{"measure": "QRS duration", "from_ms": 90, "to_ms": 150}],
        "no_change": False,
    }
    words = FakeJudge()

    def findings(text: str) -> list[str]:
        return words.extract_findings(text)[0]

    def score(**reading: Any) -> dict[str, Any]:
        base = J.clean("l_change", {"most_recent_image": 2})[0]
        return J.score_item("change", base | reading, ref, None, 2, findings)

    qrs = [{"measure": "QRS", "direction": "longer"}]
    assert score(new=["Left bundle branch block"], resolved=["Atrial fibrillation"], interval_changes=qrs)["score"] == 1
    assert score(new=["Atrial fibrillation"], resolved=["Left bundle branch block"])["score"] == 0  # sides swapped
    # an unsupported critical finding called new: F1 6/7 minus 0.1
    s = score(new=["Left bundle branch block", "Ventricular tachycardia"], resolved=["Atrial fibrillation"],
              interval_changes=qrs)  # fmt: skip
    assert s["f1"] == pytest.approx(6 / 7) and s["score"] == pytest.approx(6 / 7 - 0.1)
    # a synonym-like term (two shared words) counts as a match, with the framework's direct fp and fn: F1 3/4
    s = score(new=["Complete left bundle branch block"], resolved=["Atrial fibrillation"], interval_changes=qrs)
    assert s["f1"] == pytest.approx(0.75)
    # findings given for one ECG without a time order earn nothing and are counted
    s = score(
        most_recent_image="not stated", by_image={"1": ["Atrial fibrillation"], "2": ["Left bundle branch block"]}
    )
    assert (s["score"], s["unplaced"]) == (0, 2)


def test_change_items_without_change_and_unscorable_items() -> None:
    none = {"new": [], "resolved": [], "intervals": [], "no_change": True}
    base = J.clean("l_change", {})[0]
    ident = lambda t: [x.strip() for x in t.split(";")]  # noqa: E731
    assert J.score_item("change", base | {"no_change": True}, none, None, 2, ident)["score"] == 1
    assert J.score_item("change", base | {"unchanged": ["Sinus rhythm"]}, none, None, 2, ident)["score"] == 1
    assert J.score_item("change", base | {"no_change": True, "new": ["Afib"]}, none, None, 2, ident)["score"] == 0
    # per-image findings next to "no change" or a stated most recent ECG are not unplaced and cost nothing
    by_image = {"1": ["Sinus rhythm"], "2": ["Sinus rhythm"]}
    s = J.score_item("change", base | {"no_change": True, "by_image": by_image}, none, None, 2, ident)
    assert (s["score"], s["unplaced"]) == (1, 0)
    s = J.score_item("change", base | {"most_recent_image": 2, "by_image": by_image}, none, None, 2, ident)
    assert s["unplaced"] == 0
    # same findings on both ECGs but no order and different per-image findings: not a "no change" answer
    mixed = base | {"unchanged": ["LBBB"], "by_image": {"1": ["Afib"], "2": ["Sinus rhythm"]}}
    assert J.score_item("change", mixed, none, None, 2, ident)["score"] == 0
    odd = {"new": ["A label with no ontology term"], "resolved": [], "intervals": [], "no_change": False}
    s = J.score_item("change", base, odd, None, 2, lambda t: [])
    assert s["unscorable"] and np.isnan(s["score"])


def test_fill_once_then_score_offline(qa: pd.DataFrame, tmp_path: Path) -> None:
    answers = right_answers(qa)
    answers.loc[0, "answer_text"] = ""  # no answer: not read, scored as wrong
    judge = FakeJudge()
    with pytest.raises(J.MissingJudgementsError):
        J.score(qa, answers, JudgeCache())
    made, texts, errors = J.fill(qa, answers, JudgeCache(), tmp_path, judge, workers=2)
    assert made == len(qa) - 1 and texts > 0 and errors == 0
    calls = judge.calls
    cache = JudgeCache.load(tmp_path)
    assert J.fill(qa, answers, cache, tmp_path, judge) == (0, 0, 0) and judge.calls == calls
    items = J.score(qa, answers, cache)
    assert len(items) == len(qa)
    first = items.qa_id == qa.qa_id.iloc[0]
    main_score = items["score"].fillna(items["correct"]).fillna(items["exact"])
    assert (main_score[~first] == 1).all() and (main_score[first] == 0).all()
    summary, contrasts = J.summarise(items, "fake", replicates=20)
    acc = summary[(summary.question_type == "newischemia") & (summary.metric == "accuracy")]
    assert set(acc.condition) == {"A", "B", "C", "D"} and (acc.estimate == 1).all()
    assert {"A - C", "B - C", "D - C"} <= set(contrasts.contrast)
    seq, seq_diffs = J.sequence_by_n(items, qa, "fake", replicates=20)
    n_ecgs = qa[qa.question_type == "sequence"].ecg_ids.map(lambda e: len(json.loads(e)))
    groups = {str(n) for n in n_ecgs} | ({"3-4"} if (n_ecgs >= 3).any() else set())
    assert set(seq.ecgs) == groups and set(seq.metric) == {"exact_order", "pair_order"}
    assert (seq.n > 0).all() and seq.estimate.between(0, 1).all()
    assert set(seq_diffs.contrast) <= {"A - C", "B - C", "D - C"}


def test_cli_estimate_and_score(qa: pd.DataFrame, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    qa.to_parquet(tmp_path / "q.parquet", index=False)
    answers = right_answers(qa)
    answers.to_parquet(tmp_path / "a.parquet", index=False)
    cache = tmp_path / "cache"
    common = ["--questions", str(tmp_path / "q.parquet"), "--answers", str(tmp_path / "a.parquet")]
    main(["longitudinal", "judge", "estimate", *common, "--cache", str(tmp_path), "--json"])
    need = json.loads(capsys.readouterr().out)["distinct_readings"]
    assert need == {k: int(v) for k, v in J.readers_needed(qa, answers).items()}
    assert set(need) == {"l_change", "l_sequence", "l_newst", "l_ischemia"}
    J.fill(qa, answers, JudgeCache(), cache, FakeJudge())
    out = tmp_path / "out"
    main(["longitudinal", "judge", "score", *common, "--cache", str(cache), "--name", "fake", "--out", str(out),
          "--replicates", "20", "--json"])  # fmt: skip
    printed = json.loads(capsys.readouterr().out)
    assert printed["items"] == len(qa) and printed["invalid_readings"] == 0
    for f in (
        "judge_items.parquet",
        "judge_summary.csv",
        "judge_contrasts.csv",
        "judge_manifest.json",
        "judge_sequence_by_n.csv",
        "judge_sequence_by_n_contrasts.csv",
    ):
        assert (out / f).exists()
    assert "patient_id" not in pd.read_parquet(out / "judge_items.parquet").columns
