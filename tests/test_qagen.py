"""The question-answer generator on the synthetic release (whose pairs it wrote)."""

from __future__ import annotations

import pandas as pd

from deepecg_bench.qagen.release_io import build_pairs, generator_input, regenerate
from golden_cases import RELEASE


def test_regenerate_reproduces_every_answer():
    qa = pd.read_parquet(RELEASE / "qa_pairs.parquet")
    result = regenerate(generator_input(RELEASE), qa)
    assert result.match.all() and len(result) == len(qa)


def test_build_is_deterministic_and_seeded_on_the_ecg_id():
    table = generator_input(RELEASE).head(25)
    first = list(build_pairs(table, seed=5))
    assert first == list(build_pairs(table, seed=5))
    other = list(build_pairs(table, seed=6))
    assert [p[2] for p in first] != [p[2] for p in other] or [p[1] for p in first] != [p[1] for p in other]
    assert {p[0] for p in first} == set(table.ecg_id)
