"""Lexical similarity of answers to the reference answers: ROUGE-1/2/L, BLEU-4 and METEOR (needs the [lexical] extra).

Computed as in the DeepECG-Tok code (HeartWise-AI/ECG_tokenizer @64f7963, utils/metrics/aggregate_text_metrics.py) and
the published results: for each (answer, reference) pair with both texts non-empty after strip,
  ROUGE-1/2/L F-measure: ``rouge_score.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True).score(ref, pred)``;
  BLEU-4: ``nltk sentence_bleu([ref_tokens], pred_tokens, weights=(0.25,) * 4, smoothing_function=method1)``;
  METEOR: ``nltk meteor_score([ref_tokens], pred_tokens)``; tokens = ``nltk.word_tokenize(text.lower())``.
A pair with an empty text, or one that raises an error, is not scored. Means are taken over the scored pairs, with the
benchmark's patient-level bootstrap. Published versions: nltk 3.10.0 and rouge-score 0.1.2, with the NLTK data
``punkt``, ``punkt_tab``, ``wordnet`` and ``omw-1.4`` (``python -m nltk.downloader punkt punkt_tab wordnet omw-1.4``).
With these versions and numpy 1.26.4, per-question scores and summaries are identical to the published ones (checked for
all 11 generative models); a newer numpy changes summaries in the last digit only (sums in another order).
"""

from __future__ import annotations

from collections.abc import Iterable
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pandas as pd

from .bootstrap import ClusterBootstrap, interval
from .tasks import load_tasks

METRICS = ("rouge1", "rouge2", "rougeL", "bleu4", "meteor")
ALL = "ALL questions"
_tools: dict[str, Any] = {}


def _init() -> None:
    from nltk import word_tokenize
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from nltk.translate.meteor_score import meteor_score
    from rouge_score import rouge_scorer

    _tools.update(
        scorer=rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True),
        bleu=sentence_bleu,
        meteor=meteor_score,
        tokenize=word_tokenize,
        smooth=SmoothingFunction(),
    )


def score_pair(item: tuple[str, Any, Any]) -> dict[str, Any]:
    """Scores of one (qa_id, answer, reference); None for a metric that could not be computed."""
    if not _tools:
        _init()
    qa_id, pred, ref = item
    out: dict[str, Any] = {"qa_id": qa_id, **dict.fromkeys(METRICS)}
    pred = "" if pred is None else str(pred).strip()
    ref = "" if ref is None else str(ref).strip()
    if not pred or not ref:
        return out
    try:
        s = _tools["scorer"].score(ref, pred)
        out.update(rouge1=s["rouge1"].fmeasure, rouge2=s["rouge2"].fmeasure, rougeL=s["rougeL"].fmeasure)
    except Exception:
        pass
    try:
        rt, pt = _tools["tokenize"](ref.lower()), _tools["tokenize"](pred.lower())
        if rt and pt:
            out["bleu4"] = _tools["bleu"](
                [rt], pt, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=_tools["smooth"].method1
            )
            out["meteor"] = _tools["meteor"]([rt], pt)
    except Exception:
        pass
    return out


def score_answers(
    answers: pd.Series, release: str | Path, ecg_ids: Iterable[str] | None = None, workers: int = 8
) -> pd.DataFrame:
    """Per-question scores (qa_id, ecg_id, prompt_category and the five metrics) of ``answers`` (qa_id -> text)."""
    qa = pd.read_parquet(
        Path(release) / "qa_pairs.parquet", columns=["qa_id", "ecg_id", "prompt_category", "generated_answer"]
    )
    if ecg_ids is not None:
        qa = qa[qa.ecg_id.isin(set(ecg_ids))]
    missing = ~qa.qa_id.isin(answers.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum()):,} of {len(qa):,} questions have no answer")
    items = list(zip(qa.qa_id, qa.qa_id.map(answers), qa.generated_answer, strict=True))
    if workers > 1:
        with Pool(workers, initializer=_init) as pool:
            rows = pool.map(score_pair, items, chunksize=200)
    else:
        rows = [score_pair(i) for i in items]
    scores = pd.DataFrame(rows, columns=["qa_id", *METRICS])
    result: pd.DataFrame = qa[["qa_id", "ecg_id", "prompt_category"]].merge(scores, on="qa_id", how="left")
    return result


def summarise(per: pd.DataFrame, release: str | Path, name: str) -> pd.DataFrame:
    """Mean of each metric with its patient-level bootstrap 95% interval: all questions, then per question type."""
    tasks = load_tasks()
    meta = pd.read_csv(Path(release) / "metadata.csv", usecols=["ecg_id", "patient_id"]).set_index("ecg_id").patient_id
    boot = ClusterBootstrap(meta.to_numpy(), tasks["bootstrap"]["replicates"], tasks["seed"])
    rows = []
    for cat, g in [(ALL, per), *per.groupby("prompt_category")]:
        row: dict[str, Any] = {"model": name, "category": cat, "questions": len(g)}
        for mt in METRICS:
            ok = g[g[mt].notna()]
            w = boot.weights(meta.loc[ok.ecg_id].to_numpy())
            iv = interval(float(ok[mt].mean()), (w @ ok[mt].to_numpy(dtype=float)) / w.sum(1))
            row[mt], row[mt + "_lo"], row[mt + "_hi"] = iv["estimate"], iv["ci_low"], iv["ci_high"]
        rows.append(row)
    summary: pd.DataFrame = pd.DataFrame(rows)
    return summary
