"""Combine result directories into the models x tasks table, and compare two models on paired bootstrap draws."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .bootstrap import paired_difference
from .report import fmt

# (column title, track, task, metrics in order of preference: probability readout first, then text readout)
MAIN_COLUMNS = [
    ("Diagnosis macro-AUROC", "A", "diagnosis", ["macro_auroc"]),
    ("SHD AUROC", "B", "shd", ["auroc", "auroc_text"]),
    ("LVEF<=40% AUROC", "B", "lvef_le40", ["auroc", "auroc_text"]),
    ("LVEF MAE", "B", "lvef", ["mae", "mae_parsed"]),
    ("ACCO AUROC", "B", "acco", ["auroc", "auroc_text"]),
    ("AFib 5y AUROC", "B", "afib_5y", ["auroc", "auroc_text"]),
    ("Closed QA (macro)", "C", "closed_qa", ["macro_item_score"]),
    ("JSON micro-F1", "D", "json_interpretation", ["micro_f1"]),
    ("Report labeler F1", "E", "interpretation", ["labeler_f1"]),
    ("Report concept F1", "E", "interpretation", ["micro_f1"]),
]


def load_results(dirs) -> pd.DataFrame:
    frames = []
    for d in dirs:
        s = pd.read_csv(Path(d) / "summary.csv")
        frames.append(s.assign(result_dir=str(d)))
    return pd.concat(frames, ignore_index=True)


def main_table(results: pd.DataFrame) -> pd.DataFrame:
    if results.gt_hash.nunique() > 1 or results.tasks_hash.nunique() > 1:
        raise ValueError("results come from different ground truth or task versions and cannot share a table")
    rows = []
    for model, g in results.groupby("model", sort=False):
        row = {"model": model}
        for title, track, task, metric_order in MAIN_COLUMNS:
            hit = next(
                (
                    g[(g.track == track) & (g.task == task) & (g.metric == m)]
                    for m in metric_order
                    if not g[(g.track == track) & (g.task == task) & (g.metric == m)].empty
                ),
                None,
            )
            if hit is None:
                row[title] = ""
            else:
                r = hit.iloc[0]
                row[title] = fmt(r) + (" †" if str(r.metric).endswith(("_text", "_parsed")) else "")
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(table: pd.DataFrame, footnotes=()) -> str:
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    notes = ["† read from the model's text answers (no probability output).", *footnotes]
    return "\n".join(lines) + "\n\n" + "\n".join(notes)


def compare(dir_a, dir_b, ci: float = 0.95) -> pd.DataFrame:
    """Paired differences A - B for every metric both runs report."""
    sa, sb = (pd.read_csv(Path(d) / "summary.csv") for d in (dir_a, dir_b))
    if sa.gt_hash.iloc[0] != sb.gt_hash.iloc[0] or sa.tasks_hash.iloc[0] != sb.tasks_hash.iloc[0]:
        raise ValueError("runs use different ground truth or task versions")
    ra, rb = (np.load(Path(d) / "replicates.npz") for d in (dir_a, dir_b))
    est_a = {(r.track, r.task, r.metric): r.estimate for r in sa.itertuples()}
    est_b = {(r.track, r.task, r.metric): r.estimate for r in sb.itertuples()}
    rows = []
    for key in sorted(set(ra.files) & set(rb.files)):
        k = tuple(key.split("|"))
        if ra[key].shape != rb[key].shape or k not in est_a or k not in est_b:
            continue
        rows.append(
            {
                "track": k[0],
                "task": k[1],
                "metric": k[2],
                "a": est_a[k],
                "b": est_b[k],
                **paired_difference(est_a[k], ra[key], est_b[k], rb[key], ci),
            }
        )
    return pd.DataFrame(rows)


def compare_metrics(dir_a, key_a, dir_b, key_b, ci: float = 0.95) -> dict:
    """Paired difference A - B between any two metrics scored on the same items, e.g. a text readout
    ("B", "shd", "auroc_text") against a probability readout ("B", "shd", "auroc")."""
    out = {}
    for d, key, tag in ((dir_a, key_a, "a"), (dir_b, key_b, "b")):
        s = pd.read_csv(Path(d) / "summary.csv")
        row = s[(s.track == key[0]) & (s.task == key[1]) & (s.metric == key[2])]
        if row.empty:
            raise KeyError(f"{key} not in {d}")
        out[tag] = (row.iloc[0], np.load(Path(d) / "replicates.npz")["|".join(key)])
    (ra, reps_a), (rb, reps_b) = out["a"], out["b"]
    if (ra.gt_hash, ra.tasks_hash) != (rb.gt_hash, rb.tasks_hash):
        raise ValueError("runs use different ground truth or task versions")
    if ra.n != rb.n:
        raise ValueError(f"metrics are scored on different item counts ({ra.n} vs {rb.n})")
    return {
        "a": ra.estimate,
        "b": rb.estimate,
        "n": int(ra.n),
        **paired_difference(ra.estimate, reps_a, rb.estimate, reps_b, ci),
    }
