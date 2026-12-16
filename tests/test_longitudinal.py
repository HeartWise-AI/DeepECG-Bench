"""Longitudinal questions (change, ischemia, sequence) on small synthetic patients."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from deepecg_bench.qagen import longitudinal as L

QRS, QTC = L.QRS, L.QTC


def ecg(pid: str, eid: str, when: str, *labels: str, pool: bool = False, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = dict.fromkeys(L.FINDINGS, 0.0)
    row.update({"Sinusal": 1.0, QRS: 90.0, QTC: 420.0, "acs_condition_is_acute": None})
    row.update(dict.fromkeys(labels, 1.0))
    row.update(ecg_id=eid, patient_id=pid, acquired_at=pd.Timestamp(when), in_benchmark=not pool, **extra)
    return row


@pytest.fixture
def table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # P1: AF resolves, LBBB appears with a wider QRS (change + sequence)
            ecg("P1", "E11", "2015-03-01 08:00", "Afib"),
            ecg("P1", "E12", "2016-03-01 09:00", "Left bundle branch block", **{QRS: 150.0}),
            # P2: unchanged repeat, then an ACS ECG 3 days after its prior and 400 days after the baseline
            ecg("P2", "E21", "2018-01-01", "Q wave (inferior - II, III, aVF)"),
            ecg("P2", "E22", "2019-02-01", "Q wave (inferior - II, III, aVF)"),
            ecg(
                "P2",
                "E23",
                "2019-02-04",
                "Q wave (inferior - II, III, aVF)",
                "ST elevation (anterior - V3-V4)",
                acs_condition_is_acute=1.0,
            ),
            # P3: single ECG -> nothing
            ecg("P3", "E31", "2020-05-05"),
            # P4: pacing that disappears again -> no sequence; last ECG is pool-only -> never an index
            ecg("P4", "E41", "2012-01-01"),
            ecg("P4", "E42", "2013-01-01", "Ventricular paced"),
            ecg("P4", "E43", "2014-01-01", pool=True),
        ]
    )


def items(qa: pd.DataFrame, kind: str) -> pd.DataFrame:
    return qa[(qa.question_type == kind) & (qa.condition == "A") & (qa.layout == "separate")]


def test_days_are_relative_and_no_date_is_written(table: pd.DataFrame) -> None:
    qa = L.build(table)
    assert "acquired_at" not in qa.columns
    assert not qa.astype(str).apply(lambda c: c.str.contains(r"20\d\d-\d\d-\d\d")).any().any()
    days = L.prepare(table).set_index("ecg_id")["day"]
    assert days["E11"] == 0 and days["E12"] == 366 and days["E21"] == 0 and days["E23"] == 399


def test_every_item_has_four_conditions_and_two_layouts(table: pd.DataFrame) -> None:
    qa = L.build(table)
    per_item = qa.groupby(["question_type", "true_days", "patient_id"]).size()
    assert (per_item == len(L.CONDITIONS) * len(L.LAYOUTS)).all()
    assert qa.qa_id.is_unique


def test_change_reference_lists_new_resolved_and_intervals(table: pd.DataFrame) -> None:
    ref = json.loads(items(L.build(table), "change").set_index("patient_id").loc["P1", "reference"])
    assert ref["new"] == ["Left bundle branch block"]
    assert ref["resolved"] == ["Atrial fibrillation"]
    assert ref["intervals"] == [{"measure": "QRS duration", "from_ms": 90, "to_ms": 150}]
    assert not ref["no_change"]


def test_a_label_missing_on_one_ecg_is_not_a_change() -> None:
    earlier = pd.Series(ecg("P", "E1", "2020-01-01", "Left ventricular hypertrophy")).drop(
        "Left ventricular hypertrophy"
    )
    later = pd.Series(ecg("P", "E2", "2021-01-01", "Left ventricular hypertrophy", "Afib"))
    ref = L.change(earlier, later)
    assert ref["new"] == ["Atrial fibrillation"] and ref["resolved"] == []


def test_no_change_is_a_valid_answer(table: pd.DataFrame) -> None:
    change = items(L.build(table), "change")
    p2 = change[change.patient_id == "P2"]
    no_change = [json.loads(r)["no_change"] for r in p2.reference]
    assert sorted(no_change) == [False, True]
    assert "No significant change." in set(p2.generated_answer)


def test_ischemia_uses_a_baseline_outside_the_gap(table: pd.DataFrame) -> None:
    isch = items(L.build(table), "ischemia")
    assert len(isch) == 1
    row = isch.iloc[0]
    assert json.loads(row.true_days) in ([0, 399], [399, 0])  # baseline E21, not E22 three days before
    ref = json.loads(row.reference)
    assert ref == {
        "acute": True,
        "new_ischemic": ["ST elevation (anterior - V3-V4)"],
        "already_present": ["Q wave (inferior - II, III, aVF)"],
    }
    assert items(L.build(table, baseline_gap_days=1), "ischemia").true_days.map(json.loads).map(sorted).tolist() == [
        [396, 399]
    ]


def test_sequence_needs_a_persistent_irreversible_onset(table: pd.DataFrame) -> None:
    seq = items(L.build(table), "sequence")
    assert set(seq.patient_id) == {"P1"}  # P2: Q wave from the start; P4: pacing disappears
    row = seq.iloc[0]
    shown = json.loads(row.ecg_ids)
    assert shown != ["E11", "E12"]  # never shown in order
    ref = json.loads(row.reference)
    assert [shown[i - 1] for i in ref["order"]] == ["E11", "E12"]
    assert ref["irreversible"] == "Left bundle branch block"


def test_pool_ecgs_are_priors_only(table: pd.DataFrame) -> None:
    qa = L.build(table)
    assert not qa.ecg_ids.map(lambda s: "E43" in json.loads(s)).any()


def test_condition_d_contradicts_the_true_order(table: pd.DataFrame) -> None:
    qa = L.build(table)
    p1 = qa[(qa.patient_id == "P1") & (qa.question_type == "change") & (qa.layout == "separate")].set_index("condition")
    true = json.loads(p1.loc["A", "image_headers"])
    stamped = json.loads(p1.loc["D", "image_headers"])
    assert stamped == true[::-1]
    assert json.loads(p1.loc["C", "image_headers"]) == [] and "day" not in p1.loc["C", "prompt"].lower()
    assert '"day": ' in p1.loc["B", "prompt"]
    # a reader who trusts the swapped stamps reads the change backwards
    assert p1.loc["D", "answer_if_stamps_followed"].startswith("New: Atrial fibrillation")
    assert p1.loc["D", "generated_answer"] == p1.loc["A", "generated_answer"]
    assert (p1.loc[["A", "B", "C"], "answer_if_stamps_followed"] == p1.loc[["A", "B", "C"], "generated_answer"]).all()
    stamp_ref = json.loads(p1.loc["D", "reference_if_stamps_followed"])
    assert stamp_ref["new"] == ["Atrial fibrillation"] and "Left bundle branch block" in stamp_ref["resolved"]
    assert (p1.loc[["A", "B", "C"], "reference_if_stamps_followed"] == p1.loc[["A", "B", "C"], "reference"]).all()


def test_build_is_deterministic(table: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(L.build(table, seed=3), L.build(table, seed=3))


def test_cli_writes_parquet_and_prints_aggregates(
    table: pd.DataFrame, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    src, out = tmp_path / "ecgs.parquet", tmp_path / "qa.parquet"
    table.to_parquet(src)
    assert L.main(["--table", str(src), "--output", str(out)]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["items"] == {"change": 4, "ischemia": 1, "newischemia": 1, "sequence": 1}
    assert stats["pool_ecgs"] == 1 and stats["acs_with_any_earlier_ecg"] == 1
    assert len(pd.read_parquet(out)) == stats["rows"] == 7 * 8


def test_newischemia_uses_st_findings_only(table: pd.DataFrame) -> None:
    q4 = items(L.build(table), "newischemia")
    # P2: inferior Q waves on E21 and E22 do not count; E23 adds anterior ST elevation to them -> new
    assert len(q4) == 1 and q4.patient_id.iloc[0] == "P2"
    ref = json.loads(q4.reference.iloc[0])
    assert ref == {"new": True, "new_ischemic": ["ST elevation (anterior - V3-V4)"], "already_present": []}
    assert q4.generated_answer.iloc[0].startswith("New ischemic pattern, not present on the earlier ECG")
    assert "Q waves" not in q4.prompt.iloc[0] and "ST elevation or ST depression" in q4.prompt.iloc[0]
    st = "ST depression (lateral - I, avL, V5-V6)"
    old = L.build(pd.DataFrame([ecg("P8", "E81", "2020-01-01", st), ecg("P8", "E82", "2020-06-01", st)]))
    assert json.loads(items(old, "newischemia").reference.iloc[0]) == {
        "new": False,
        "new_ischemic": [],
        "already_present": [st],
    }
    mixed = L.build(pd.DataFrame([ecg("P7", "E71", "2020-01-01", st), ecg("P7", "E72", "2020-06-01", st, "Acute MI")]))
    assert items(mixed, "newischemia").empty
    # under D a reader who trusts the swapped stamps sees the new finding disappear: no ST finding on "the later ECG"
    new = L.build(pd.DataFrame([ecg("P9", "E91", "2020-01-01"), ecg("P9", "E92", "2020-06-01", st)]))
    d = new[(new.question_type == "newischemia") & (new.condition == "D")].iloc[0]
    assert json.loads(d.reference_if_stamps_followed)["new"] is None
