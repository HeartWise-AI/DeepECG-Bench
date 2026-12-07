"""Lexical metrics (needs the [lexical] extra and the NLTK data)."""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("nltk")
pytest.importorskip("rouge_score")

from deepecg_bench.cli import main
from deepecg_bench.lexical import ALL, METRICS, score_pair, summarise
from golden_cases import RELEASE


@pytest.fixture(autouse=True)
def nltk_data():
    import nltk

    try:
        nltk.word_tokenize("x")
        nltk.corpus.wordnet.ensure_loaded()
    except LookupError:
        pytest.skip("NLTK data missing: python -m nltk.downloader punkt punkt_tab wordnet omw-1.4")


def test_score_pair():
    same = score_pair(("QA_1", "Sinus rhythm with first degree AV block", "Sinus rhythm with first degree AV block"))
    assert same["rouge1"] == same["rougeL"] == 1.0 and same["bleu4"] == pytest.approx(1.0) and same["meteor"] > 0.9
    empty = score_pair(("QA_2", "  ", "Sinus rhythm"))
    assert all(empty[m] is None for m in METRICS)
    other = score_pair(("QA_3", "Atrial fibrillation", "Sinus rhythm with first degree AV block"))
    assert other["rouge1"] == 0.0 and other["bleu4"] < 0.1


def test_cli_lexical_on_reference_answers(tmp_path):
    qa = pd.read_parquet(RELEASE / "qa_pairs.parquet")
    qa[["qa_id"]].assign(answer_text=qa.generated_answer).to_csv(tmp_path / "answers.csv", index=False)
    answers, out = str(tmp_path / "answers.csv"), str(tmp_path / "r")
    main(["lexical", "--answers", answers, "--release", str(RELEASE), "--out", out, "--workers", "1"])
    s = pd.read_csv(tmp_path / "r" / "lexical_summary.csv")
    top = s[s.category == ALL].iloc[0]
    assert top.questions == len(qa) and top.rouge1 == pytest.approx(1.0) and top.rougeL == pytest.approx(1.0)
    per = pd.read_parquet(tmp_path / "r" / "lexical_items.parquet")
    assert summarise(per, RELEASE, "x").category.iloc[0] == ALL
