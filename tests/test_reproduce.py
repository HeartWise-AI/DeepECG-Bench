"""reproduce/reproduce.py and reproduce/check.py on a synthetic outputs folder (classifier and judge steps)."""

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
def outputs(tmp_path):
    """A synthetic baseline-outputs folder in the inference-package layout."""
    from deepecg_bench.judge import JudgeCache, fill
    from test_judge import FakeProvider

    root = tmp_path / "outputs"
    (root / "classifiers/model_a").mkdir(parents=True)
    (root / "generative/model_b").mkdir(parents=True)
    (root / "subsets").mkdir()
    shutil.copyfile(
        ROOT / "tests/data/submissions/predictions_full.parquet", root / "classifiers/model_a/predictions.parquet"
    )
    qa = pd.read_parquet(RELEASE / "qa_pairs.parquet")
    answers = qa[["qa_id"]].assign(answer_text=qa.generated_answer, n_new_tokens=1)
    answers.to_parquet(root / "generative/model_b/answers.parquet", index=False)
    subset = sorted(qa.ecg_id.unique())[:50]
    pd.DataFrame({"ecg_id": subset}).to_csv(root / "subsets/generative_ecgs.csv", index=False)
    pd.DataFrame(
        {"model": ["model_a", "model_b"], "type": ["classifier", "generator"],
         "folder": ["classifiers/model_a", "generative/model_b"]}
    ).to_csv(root / "models.csv", index=False)  # fmt: skip
    fill(
        answers.set_index("qa_id").answer_text,
        RELEASE,
        JudgeCache(),
        root / "judge_cache",
        FakeProvider(),
        subset,
        workers=2,
    )
    return root


def test_reproduce_and_check(outputs, tmp_path, monkeypatch):
    reproduce, check = _load("reproduce"), _load("check")
    out = tmp_path / "out"
    reproduce.run(RELEASE, outputs, out, ["classifiers", "judge", "table"], labeler="", resent=False, workers=1, jobs=2)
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
