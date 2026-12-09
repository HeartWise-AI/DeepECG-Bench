"""Named ECG subsets of the benchmark, listed by the identifiers of the PhysioNet release.

- ``generative_1k``: the 1,000 ECGs whose questions (all 5,497 of them) scored the generative models in the paper,
  with the LLM judge and the lexical metrics. ``validate --set generative_1k`` checks answers against the published
  hash of these questions.

Each list (``subset_lists/<name>.csv``) has ``ecg_id`` (the WFDB record name) and ``path`` (the record path in the
dataset folder, as in ``RECORDS`` and ``record_list.csv``). A list holds no labels and no question identifiers; the
questions of a subset are the dataset's questions of its ECGs.

Use a subset by name wherever an ECG list is taken: ``run --set``, ``collect --set``, and ``--subset`` of ``judge`` and
``lexical`` (which also take a table with an ``ecg_id`` column).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

LISTS = Path(__file__).with_name("subset_lists")


def subset_names() -> list[str]:
    return sorted(p.stem for p in LISTS.glob("*.csv"))


def load_subset(name: str) -> pd.DataFrame:
    """The ``ecg_id`` and ``path`` of the ECGs of subset ``name``."""
    path = LISTS / f"{name}.csv"
    if not path.exists():
        raise KeyError(f"unknown subset {name!r}; known subsets: {', '.join(subset_names())}")
    return pd.read_csv(path, dtype=str)


def ecg_list(value: str | None) -> list[str] | None:
    """ECG identifiers from a subset name or a table (CSV or parquet) with an ``ecg_id`` column; None stays None."""
    if value is None:
        return None
    if value in subset_names():
        return load_subset(value)["ecg_id"].tolist()
    table = pd.read_parquet(value) if value.endswith(".parquet") else pd.read_csv(value, dtype=str)
    return table["ecg_id"].astype(str).tolist()
