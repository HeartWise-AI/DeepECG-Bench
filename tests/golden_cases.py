"""Golden cases: canned submissions on the synthetic release that exercise every scoring branch.

``tests/make_test_data.py`` writes the submissions and the outputs of the scoring code; ``tests/test_golden.py`` scores
the committed submissions again and requires identical outputs.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from deepecg_bench.evaluate import Evaluation, evaluate
from deepecg_bench.labeler import CachedLabels
from deepecg_bench.release import Release, load_release
from deepecg_bench.tasks import load_tasks

DATA = Path(__file__).with_name("data")
RELEASE = DATA / "release"
SUBMISSIONS = DATA / "submissions"
GOLDEN = Path(__file__).with_name("golden")
REPLICATES = 200


def fake_labeler(release: Release, texts: list[str]) -> CachedLabels:
    """Deterministic stand-in for the BERT labeler: a class is present when its name appears in the text."""
    names = [c.lower() for c in release.classes]
    labels = np.array([[n in t.lower() for n in names] for t in texts], dtype=bool)
    return CachedLabels(texts, labels)


def make_predictions(release: Release, rng: np.random.Generator, lvef_pct: bool) -> pd.DataFrame:
    """Noisy scores for every head; with ``lvef_pct`` the LVEF task is answered by a percentage, not a probability."""
    rows = []
    for c in release.classes:
        y = release.labels[c].to_numpy(dtype=float)
        rows.append(
            pd.DataFrame({"ecg_id": release.labels.index, "head": f"dx:{c}", "value": y + rng.normal(0, 0.7, len(y))})
        )
    tasks = load_tasks()
    for name, spec in tasks["biomarkers"].items():
        y = release.labels[spec["label"]].astype(float)
        if name == "lvef_le40" and lvef_pct:
            ef = release.labels[spec["label"]].astype(float).fillna(55.0)
            rows.append(pd.DataFrame({"ecg_id": ef.index, "head": "lvef_pct", "value": ef + rng.normal(0, 8, len(ef))}))
            continue
        base = (y <= spec["threshold_le"]).astype(float) if "threshold_le" in spec else y
        rows.append(
            pd.DataFrame(
                {"ecg_id": y.index, "head": spec["head"], "value": base.fillna(0.5) + rng.normal(0, 0.6, len(y))}
            )
        )
    return pd.concat(rows, ignore_index=True)


def make_answers(release: Release, rng: np.random.Generator) -> pd.DataFrame:
    """Exact, wrong, unreadable, prefixed, invalid-JSON and missing answers."""
    qa = release.qa.reset_index()
    out = []
    for cat, g in qa.groupby("prompt_category", sort=True):
        refs = g.generated_answer.to_numpy()
        shuffled = rng.permutation(refs)
        for (qa_id, ref), other in zip(zip(g.qa_id, refs, strict=True), shuffled, strict=True):
            u = rng.random()
            if u < 0.10:
                continue  # missing
            if u < 0.55:
                text = ref
            elif u < 0.70:
                text = other  # usually wrong
            elif u < 0.80:
                text = "I am not able to determine this from the tracing."
            elif u < 0.90:
                text = f"Answer: {ref}"
            elif cat == "json_interpretation":
                text = "{not valid json"
            else:
                text = ref.upper()
            out.append((qa_id, text))
    return pd.DataFrame(out, columns=["qa_id", "answer_text"])


@dataclass(frozen=True)
class Case:
    name: str
    run: Callable[[Release, dict], Evaluation]


def _predictions(file: str) -> Callable[[Release, dict], Evaluation]:
    def run(release: Release, tasks: dict) -> Evaluation:
        preds = pd.read_parquet(SUBMISSIONS / file)
        return evaluate(release, tasks, None, preds, file.split(".")[0], REPLICATES)

    return run


def _answers(release: Release, tasks: dict) -> Evaluation:
    answers = pd.read_parquet(SUBMISSIONS / "answers_mixed.parquet")
    texts = sorted(set(answers.answer_text) | set(release.qa.generated_answer))
    return evaluate(release, tasks, answers, None, "answers_mixed", REPLICATES, labeler=fake_labeler(release, texts))


CASES = [
    Case("predictions_full", _predictions("predictions_full.parquet")),
    Case("predictions_lvef_pct", _predictions("predictions_lvef_pct.parquet")),
    Case("answers_mixed", _answers),
]


def outputs(ev: Evaluation) -> dict[str, pd.DataFrame | dict[str, np.ndarray]]:
    """The scoring outputs that must stay identical."""
    out: dict[str, pd.DataFrame | dict[str, np.ndarray]] = {"summary": ev.summary.reset_index(drop=True)}
    if ev.items is not None:
        out["items"] = ev.items.reset_index(drop=True)
    if ev.classes is not None and not ev.classes.empty:
        out["classes"] = ev.classes.reset_index(drop=True)
    out["replicates"] = {"|".join(k): np.asarray(r, dtype=np.float64) for k, (_, r) in ev.replicates.items()}
    return out


def write_golden(name: str, out: dict[str, pd.DataFrame | dict[str, np.ndarray]]) -> None:
    d = GOLDEN / name
    d.mkdir(parents=True, exist_ok=True)
    for key, value in out.items():
        if isinstance(value, dict):
            np.savez_compressed(d / f"{key}.npz", **value)
        else:
            value.to_csv(d / f"{key}.csv", index=False)
    (d / "README.json").write_text(json.dumps({"case": name, "replicates": REPLICATES}, indent=1) + "\n")


def load_synthetic() -> tuple[Release, dict]:
    return load_release(RELEASE), load_tasks()
