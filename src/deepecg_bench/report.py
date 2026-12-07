"""Write evaluation results: tidy CSV tables, a Markdown summary and the run manifest."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__


def fmt(row) -> str:
    if pd.isna(row.estimate):
        return "n/a"
    digits = 1 if row.metric.startswith("mae") else 3
    ci = "" if pd.isna(row.ci_low) else f" ({row.ci_low:.{digits}f}-{row.ci_high:.{digits}f})"
    return f"{row.estimate:.{digits}f}{ci}"


def markdown(summary: pd.DataFrame) -> str:
    lines = ["| track | task | metric | n | estimate (95% CI) |", "|---|---|---|---|---|"]
    for row in summary.itertuples():
        lines.append(f"| {row.track} | {row.task} | {row.metric} | {row.n:,} | {fmt(row)} |")
    return "\n".join(lines)


def write(evaluation, out_dir, release, tasks, extra_manifest: dict = None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    evaluation.summary.to_csv(out / "summary.csv", index=False)
    if evaluation.items is not None:
        evaluation.items.drop(columns=["patient_id"]).to_csv(out / "qa_items.csv", index=False)
    if evaluation.classes is not None and not evaluation.classes.empty:
        evaluation.classes.to_csv(out / "diagnosis_classes.csv", index=False)
    (out / "summary.md").write_text(f"# {evaluation.model}\n\n{markdown(evaluation.summary)}\n")
    # bootstrap replicates, for paired comparisons between runs (same release + tasks hash = same draws)
    np.savez_compressed(
        out / "replicates.npz",
        **{"|".join(k): np.asarray(reps, dtype=np.float64) for k, (_, reps) in evaluation.replicates.items()},
    )
    manifest = {
        "model": evaluation.model,
        "deepecg_bench": __version__,
        "gt_hash": release.gt_hash,
        "tasks_hash": tasks["hash"],
        "seed": tasks["seed"],
        "python": platform.python_version(),
        **(extra_manifest or {}),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
