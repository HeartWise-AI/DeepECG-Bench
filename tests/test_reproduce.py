"""reproduce/reproduce.py and reproduce/check.py on a synthetic package (classifier and judge steps)."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

from golden_cases import RELEASE

pytest.importorskip("requests")
ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"reproduce_{name}", ROOT / "reproduce" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def package(tmp_path):
    from deepecg_bench.judge import JudgeCache, fill
    from test_judge import FakeProvider

    data = tmp_path / "pkg"
    shutil.copytree(RELEASE, data)
    res = data / "results"
    (res / "predictions").mkdir(parents=True)
    (res / "answers").mkdir()
    (res / "subsets").mkdir()
    pd.read_parquet(ROOT / "tests/data/submissions/predictions_full.parquet").to_csv(
        res / "predictions/model_a.csv.gz", index=False
    )
    qa = pd.read_parquet(RELEASE / "qa_pairs.parquet")
    answers = qa[["qa_id"]].assign(answer_text=qa.generated_answer)
    answers.to_csv(res / "answers/model_b.csv.gz", index=False)
    subset = sorted(qa.ecg_id.unique())[:50]
    pd.DataFrame({"ecg_id": subset}).to_csv(res / "subsets/generative_ecgs.csv", index=False)
    pd.DataFrame(
        {"model": ["model_a", "model_b"], "file": ["predictions/model_a.csv.gz", "answers/model_b.csv.gz"]}
    ).to_csv(res / "models.csv", index=False)
    fill(answers.set_index("qa_id").answer_text, data, JudgeCache(), res / "judge", FakeProvider(), subset, workers=2)
    return data


def test_reproduce_and_check(package, tmp_path, monkeypatch, capsys):
    reproduce, check = _load("reproduce"), _load("check")
    out = tmp_path / "out"
    reproduce.run(package, out, ["classifiers", "judge", "table"], labeler="", resent=False, workers=1, jobs=2)
    assert (out / "results/model_a/summary.csv").exists() and (out / "judge/model_b/judge_summary.csv").exists()
    assert (out / "main_table.md").exists()
    expected = tmp_path / "expected"
    expected.mkdir()
    shutil.copyfile(out / "results/model_a/summary.csv", expected / "results_summary.csv")  # exact copies
    shutil.copyfile(out / "judge/model_b/judge_summary.csv", expected / "judge_summary.csv")
    pd.DataFrame(columns=["model", "category"]).to_csv(expected / "lexical_summary.csv", index=False)
    monkeypatch.setattr(check, "EXPECTED", expected)
    assert check.compare("results_summary.csv", out, 0.0) and check.compare("judge_summary.csv", out, 0.0)
    s = pd.read_csv(expected / "results_summary.csv", float_precision="round_trip")
    s.loc[0, "estimate"] += 1e-9
    s.to_csv(expected / "results_summary.csv", index=False)
    assert not check.compare("results_summary.csv", out, 0.0) and check.compare("results_summary.csv", out, 1e-6)
