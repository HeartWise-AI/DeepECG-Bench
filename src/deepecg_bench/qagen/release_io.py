"""Bridge between a released DeepECG-Bench folder and the question-answer generator.

The generator was written for the internal cohort table. A released folder holds the same information under a few
different column names; :func:`generator_input` maps it back. :class:`AnswerEngine` configures the generator exactly as
the builder that produced the released pairs did (built-in templates, canonical answers).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from .build_full_test_qa import builtin_prompt_maker, select_prompts
from .ecg_answer_generator import ECGAnswerGenerator
from .ecg_prompt_maker import QAFeatureFlags

#: Release column -> generator column.
RENAMES = {"echonext_shd_binary": "echonext_shd"}
#: Columns the generator reads as the strings "True" / "False"; they must not be converted to numbers.
STRING_COLUMNS = ("afib_label_2y", "afib_label_5y")
#: Seed of the released question selection.
RELEASE_SEED = 20261103


def generator_input(release_dir: str | Path) -> pd.DataFrame:
    """One row per ECG with the columns the generator expects (``waveform_name`` = ``ecg_id``)."""
    root = Path(release_dir)
    meta = pd.read_csv(root / "metadata.csv", low_memory=False)
    labels = pd.read_csv(root / "labels.csv", low_memory=False, dtype=dict.fromkeys(STRING_COLUMNS, str))
    shared = [c for c in labels.columns if c in meta.columns and c != "ecg_id"]
    df: pd.DataFrame = meta.merge(labels.drop(columns=shared), on="ecg_id", validate="one_to_one")
    df = df.rename(columns=RENAMES)
    df["report"] = df["translated_diagnosis"]
    df["original_report"] = df["translated_diagnosis"]
    df["dataset"] = "mhi"
    df["waveform_name"] = df["ecg_id"]
    return df


class AnswerEngine:
    """The generator configured as for the released pairs (see ``build_full_test_qa._init``)."""

    def __init__(self, flags: QAFeatureFlags) -> None:
        self.flags = flags
        self._gen = ECGAnswerGenerator(language="en", dataset="mhi", qa_feature_flags=flags)
        self._gen._answer_variations = {}  # canonical answers (no random prefix diversification)
        self._maker = builtin_prompt_maker()

    @classmethod
    def for_table(cls, table: pd.DataFrame) -> AnswerEngine:
        return cls(QAFeatureFlags.detect(table))

    def answer(self, row: pd.Series, prompt: str, category: str) -> str:
        """Reference answer for one question about the ECG in ``row``."""
        q = row.copy()
        q["prompt"], q["prompt_category"], q["generated_answer"] = prompt, category, ""
        return str(self._gen.generate_answer(q))

    def questions(self, row: pd.Series, seed: int) -> list[tuple[str, str]]:
        """The builder's fixed question rule for one ECG: list of (prompt, prompt_category)."""
        return list(select_prompts(self._maker, row, self.flags, seed))


def regenerate(table: pd.DataFrame, qa: pd.DataFrame) -> pd.DataFrame:
    """Answer the given released questions again.

    Returns one row per question: ``qa_id, prompt_category, generated_answer, regenerated, match``.
    """
    engine = AnswerEngine.for_table(table)
    rows = table.set_index("ecg_id", drop=False)
    out = qa[["qa_id", "ecg_id", "prompt_category", "prompt", "generated_answer"]].copy()
    out["regenerated"] = [
        engine.answer(rows.loc[e], p, c) for e, p, c in zip(out.ecg_id, out.prompt, out.prompt_category, strict=True)
    ]
    out["match"] = out.regenerated == out.generated_answer
    result: pd.DataFrame = out.drop(columns=["ecg_id", "prompt"])
    return result


def build_pairs(table: pd.DataFrame, seed: int) -> Iterator[tuple[str, str, str, str]]:
    """New question-answer pairs for every ECG of ``table``: (ecg_id, prompt, prompt_category, answer).

    The question choice is seeded on ``seed`` and ``waveform_name``; set ``waveform_name`` to your ECG identifier.
    """
    engine = AnswerEngine.for_table(table)
    for _, row in table.iterrows():
        for prompt, category in engine.questions(row, seed):
            yield str(row["ecg_id"]), prompt, category, engine.answer(row, prompt, category)
