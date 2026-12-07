"""Submission checks on the synthetic release, in public mode (spec only) and credentialed mode (with the release)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deepecg_bench.spec import build_spec, load_spec
from deepecg_bench.validate import has_errors, validate_answers, validate_predictions
from golden_cases import RELEASE, SUBMISSIONS, load_synthetic

SPEC = Path(__file__).parent / "data" / "spec.json"


@pytest.fixture(scope="module")
def spec():
    return load_spec(SPEC)


@pytest.fixture(scope="module")
def release():
    return load_synthetic()[0]


@pytest.fixture(scope="module")
def predictions():
    return pd.read_parquet(SUBMISSIONS / "predictions_full.parquet")


@pytest.fixture(scope="module")
def answers():
    return pd.read_parquet(SUBMISSIONS / "answers_mixed.parquet")


def messages(problems, level):
    return [p.message for p in problems if p.level == level]


def test_committed_spec_matches_the_synthetic_release(spec, release):
    first = sorted(release.metadata.index)[:60]
    rebuilt = build_spec(RELEASE, {"generative_1k": release.qa.index[release.qa.ecg_id.isin(first)]})
    assert rebuilt == spec


def test_good_predictions_have_no_errors_and_flag_the_old_head_name(spec, predictions, release):
    for rel in (None, release):
        problems = validate_predictions(predictions, spec, rel)
        assert not has_errors(problems), problems
        assert any("'acco' is accepted as 'aco'" in m for m in messages(problems, "warning"))


def test_prediction_errors(spec, predictions):
    dup = pd.concat([predictions, predictions.head(3)])
    assert any("duplicate" in m for m in messages(validate_predictions(dup, spec), "error"))
    nan = predictions.copy()
    nan.loc[nan.index[:2], "value"] = np.nan
    assert any("missing, not numeric" in m for m in messages(validate_predictions(nan, spec), "error"))
    both = pd.concat([predictions, predictions[predictions["head"] == "acco"].assign(head="aco")])
    assert any("both 'acco'" in m for m in messages(validate_predictions(both, spec), "error"))
    partial = predictions[~((predictions["head"] == "dx:Afib") & (predictions.ecg_id == "ECG_000001"))]
    assert any("must cover all" in m for m in messages(validate_predictions(partial, spec), "error"))
    assert any(
        "missing column" in m for m in messages(validate_predictions(predictions.drop(columns="value"), spec), "error")
    )
    bad_id = predictions.assign(ecg_id=predictions.ecg_id.str.replace("ECG_", "X"))
    assert any("do not look like" in m for m in messages(validate_predictions(bad_id, spec), "error"))


def test_unknown_heads_and_ids(spec, predictions, release):
    extra = pd.concat([predictions, pd.DataFrame({"ecg_id": ["ECG_000001"], "head": ["my_head"], "value": [0.3]})])
    assert any("unknown head" in m for m in messages(validate_predictions(extra, spec), "warning"))
    stranger = pd.concat([predictions, pd.DataFrame({"ecg_id": ["ECG_999999"], "head": ["shd"], "value": [0.3]})])
    assert any("not in the release" in m for m in messages(validate_predictions(stranger, spec, release), "error"))


def test_answers(spec, answers, release):
    problems = validate_answers(answers, spec)
    assert not has_errors(problems)
    assert any("not exactly the 'full' set" in m for m in messages(problems, "warning"))
    assert any(
        "duplicate" in m for m in messages(validate_answers(pd.concat([answers, answers.head(2)]), spec), "error")
    )
    assert any(
        "unknown question set" in m for m in messages(validate_answers(answers, spec, question_set="x"), "error")
    )
    gen = answers[answers.qa_id.isin(release.qa.index[release.qa.ecg_id.isin(sorted(release.metadata.index)[:60])])]
    complete = release.qa.loc[release.qa.ecg_id.isin(sorted(release.metadata.index)[:60])].reset_index()
    complete = complete[["qa_id"]].assign(answer_text="Yes")
    assert not [p for p in validate_answers(complete, spec, question_set="generative_1k") if "not exactly" in p.message]
    assert not has_errors(validate_answers(gen, spec, release))
    stranger = pd.concat([answers, pd.DataFrame({"qa_id": ["QA_9999999"], "answer_text": ["Yes"]})])
    assert any("not in the release" in m for m in messages(validate_answers(stranger, spec, release), "error"))
