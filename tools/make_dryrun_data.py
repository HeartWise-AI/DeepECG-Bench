"""Build the synthetic data of ``deepecg-bench dry-run`` (``src/deepecg_bench/dryrun_data``) from the synthetic release.

The synthetic release (``tests/data/release``) holds random values in the released formats: no patient data. This tool
takes a few of its ECGs so that every question type appears, and writes their table rows as package data. The waveforms
are made at run time by :mod:`deepecg_bench.dryrun`.

python tools/make_dryrun_data.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests" / "data" / "release"
TARGET = ROOT / "src" / "deepecg_bench" / "dryrun_data"
N_ECGS = 12


def choose(qa: pd.DataFrame, n: int) -> list[str]:
    """ECGs that together have every question type (greedy, in identifier order), then the first others up to ``n``."""
    types = set(qa.prompt_category)
    by_ecg = qa.groupby("ecg_id").prompt_category.apply(set).sort_index()
    chosen: list[str] = []
    while types:
        best = max(by_ecg.index, key=lambda e: (len(by_ecg[e] & types), -by_ecg.index.get_loc(e)))
        chosen.append(str(best))
        types -= by_ecg[best]
    for e in by_ecg.index:
        if len(chosen) >= n:
            break
        if e not in chosen:
            chosen.append(str(e))
    return sorted(chosen)


def main() -> None:
    qa = pd.read_parquet(SOURCE / "qa_pairs.parquet")
    ids = choose(qa, N_ECGS)
    TARGET.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(SOURCE / "metadata.csv", dtype=str, keep_default_na=False)
    labels = pd.read_csv(SOURCE / "labels.csv", dtype=str, keep_default_na=False)
    meta[meta.ecg_id.isin(ids)].to_csv(TARGET / "metadata.csv", index=False)
    labels[labels.ecg_id.isin(ids)].to_csv(TARGET / "labels.csv", index=False)
    qa[qa.ecg_id.isin(ids)].sort_values("qa_id").to_csv(TARGET / "qa_pairs.csv", index=False)
    shutil.copyfile(SOURCE / "label_vocabulary.json", TARGET / "label_vocabulary.json")
    sub = qa[qa.ecg_id.isin(ids)]
    n_types, all_types = sub.prompt_category.nunique(), qa.prompt_category.nunique()
    print(f"{len(ids)} ECGs, {len(sub)} questions, {n_types} of {all_types} question types")


if __name__ == "__main__":
    main()
