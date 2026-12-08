"""Self-test of the scoring code on a release (logic moved unchanged from the original ``cli.selftest``).

The ground truth submitted as a model must score perfectly; shuffled labels must score at chance; two runs with the
same seed must be identical.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .evaluate import evaluate
from .release import Release

#: Metrics that equal 1 when the ground truth is submitted as a model.
_PERFECT = [
    "item_score",
    "parsed",
    "micro_f1",
    "auroc",
    "auprc",
    "auroc_text",
    "macro_auroc",
    "macro_auprc",
    "macro_item_score",
    "full_ok",
    "gate_ok",
    "segment_ok",
    "completeness_ok",
    "hr_ok",
    "class_ok",
    "sensitivity",
    "specificity",
]


def selftest(release: Release, tasks: dict[str, Any], replicates: int = 50) -> list[str]:
    """Return the list of failures (empty when the scoring code behaves as expected on ``release``)."""
    failures = []
    answers = release.qa.reset_index()[["qa_id", "generated_answer"]].rename(
        columns={"generated_answer": "answer_text"}
    )
    preds = [
        pd.DataFrame({"ecg_id": release.labels.index, "head": f"dx:{c}", "value": release.labels[c].to_numpy()})
        for c in release.classes
    ]
    for spec in tasks["biomarkers"].values():
        y = release.labels[spec["label"]].dropna()
        value = -y if "threshold_le" in spec else y
        preds.append(pd.DataFrame({"ecg_id": y.index, "head": spec["head"], "value": value.to_numpy()}))
    ef = release.labels[tasks["lvef_regression"]["label"]].dropna()
    preds.append(pd.DataFrame({"ecg_id": ef.index, "head": tasks["lvef_regression"]["head"], "value": ef.to_numpy()}))
    ev = evaluate(release, tasks, answers, pd.concat(preds), "ground_truth", replicates)
    s = ev.summary
    for row in s[s.metric.isin(_PERFECT)].itertuples():
        if not np.isclose(row.estimate, 1.0):
            failures.append(f"{row.track}/{row.task}/{row.metric} = {row.estimate:.4f} (expected 1)")
    for row in s[s.metric.isin(["mae", "mae_parsed"])].itertuples():
        if row.estimate > 0.5:
            failures.append(f"{row.track}/{row.task}/{row.metric} = {row.estimate:.3f} (expected ~0)")
    rng = np.random.default_rng(0)
    shuffled = pd.concat(preds)
    shuffled["value"] = shuffled.groupby("head")["value"].transform(lambda v: rng.permutation(v.to_numpy()))
    chance = evaluate(release, tasks, None, shuffled, "shuffled", replicates).summary
    for row in chance[chance.metric.isin(["auroc", "macro_auroc"])].itertuples():
        if abs(row.estimate - 0.5) > 0.05:
            failures.append(f"shuffled {row.task}/{row.metric} = {row.estimate:.3f} (expected ~0.5)")
    again = evaluate(release, tasks, answers.head(2000), None, "ground_truth", replicates).summary
    first = evaluate(release, tasks, answers.head(2000), None, "ground_truth", replicates).summary
    if not again.equals(first):
        failures.append("two runs with the same seed differ")
    return failures
