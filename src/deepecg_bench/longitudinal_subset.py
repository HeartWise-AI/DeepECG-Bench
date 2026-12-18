"""The 660-item longitudinal evaluation subset, drawn again from the released files.

The subset of the article was drawn in two seeded steps, and both use only what the release contains (the questions
file in its released row order, and ``ecg_type`` from ``metadata.csv``):

1. An evaluation set of 1,200 items (seed 20261211): change items by stratum (new AF, new bundle branch block, normal
   to abnormal ECG, interval change, no change, other; a short stratum gives its rest to "other"), every angiography
   ischemia item, and sequence items by number of ECGs (a short group gives its rest to 2 ECGs).
2. The subset (seed 20261215), from that set: 50 change items per stratum, 50 sequence items with 2, 3 and 4 ECGs,
   the acute ischemia items and 54 non-acute ones; and 75 + 75 new-ST-pattern items (new, already present), one per
   patient, from patients in no other subset item.

``draw_subset`` gives the released ``longitudinal_subset.csv`` row for row (checked in the tests on the release when
it is present). The two steps exist because the first evaluation set was drawn before the new-ST-pattern questions;
a new subset of a new question set can call ``draw_subset`` with other seeds.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

EVAL_SEED, SUBSET_SEED = 20261211, 20261215
#: step 1, change strata in priority order with their quota; "other" takes what a short stratum leaves
CHANGE_QUOTA = {
    "new_af": 120, "new_bbb": 120, "normal_to_abnormal": 100, "interval": 100, "no_change": 120, "other": 140,
}  # fmt: skip
#: step 1, sequence items by number of ECGs; 2 ECGs take what a short group leaves
SEQ_QUOTA = {4: 50, 3: 75, 2: 75}
#: step 2
CHANGE_PER_STRATUM, SEQ_PER_STRATUM, ISCH_NOT_ACUTE, NEWST_PER_CLASS = 50, 50, 54, 75


def item_of(qa_id: str) -> str:
    """Item identifier: the first three parts of ``qa_id`` (type, key)."""
    return "_".join(qa_id.split("_")[:3])


def change_stratum(ref: dict[str, Any], types: list[str]) -> str:
    """Stratum of a change item from its reference and the ECG types in time order."""
    new = set(ref["new"])
    if "Atrial fibrillation" in new:
        return "new_af"
    if new & {"Left bundle branch block", "Right bundle branch block"}:
        return "new_bbb"
    if types[0] == "normal" and types[1] == "pathological":
        return "normal_to_abnormal"
    if ref["intervals"]:
        return "interval"
    return "no_change" if ref["no_change"] else "other"


def _one(questions: pd.DataFrame) -> pd.DataFrame:
    """One row per item (condition A, separate images), in the file's row order."""
    one = questions[(questions["condition"] == "A") & (questions["layout"] == "separate")].copy()
    one["item_id"] = one["qa_id"].map(item_of)
    out: pd.DataFrame = one  # typed: newer pandas-stubs give Any
    return out


def evaluation_set(questions: pd.DataFrame, ecg_type: pd.Series, seed: int = EVAL_SEED) -> pd.DataFrame:
    """Step 1: the evaluation set (item_id, question_type, stratum), sorted by item_id."""
    one = _one(questions)
    rng = np.random.default_rng(seed)
    picks: list[tuple[str, str, str]] = []
    ch = one[one["question_type"] == "change"].copy()

    def chrono_types(row: Any) -> list[str]:
        e, d = json.loads(row.ecg_ids), json.loads(row.true_days)
        return [str(ecg_type[e[i]]) for i in sorted(range(len(e)), key=lambda i: d[i])]

    ch["stratum"] = [change_stratum(json.loads(str(r.reference)), chrono_types(r)) for r in ch.itertuples()]
    spare = 0
    for s, quota in CHANGE_QUOTA.items():
        pool = ch[ch["stratum"] == s]["item_id"].tolist()
        take = min(len(pool), quota + (spare if s == "other" else 0))
        spare += quota - take if s != "other" else 0
        picks += [(str(i), "change", s) for i in rng.choice(sorted(pool), take, replace=False)]
    isch = one[one["question_type"] == "ischemia"]
    picks += [
        (str(i), "ischemia", "acute" if json.loads(r)["acute"] else "not_acute")
        for i, r in zip(isch["item_id"], isch["reference"], strict=True)
    ]
    sq = one[one["question_type"] == "sequence"].copy()
    sq["n"] = sq["ecg_ids"].map(lambda x: len(json.loads(x)))
    spare = 0
    for n, quota in SEQ_QUOTA.items():
        pool = sorted(sq[sq["n"] == n]["item_id"])
        take = min(len(pool), quota + (spare if n == 2 else 0))
        spare += quota - take if n != 2 else 0
        picks += [(str(i), "sequence", f"{n}_ecgs") for i in rng.choice(pool, take, replace=False)]
    ev = pd.DataFrame(picks, columns=["item_id", "question_type", "stratum"]).sort_values("item_id")
    assert ev["item_id"].is_unique
    out: pd.DataFrame = ev.reset_index(drop=True)
    return out


def draw_subset(
    questions: pd.DataFrame, metadata: pd.DataFrame, eval_seed: int = EVAL_SEED, seed: int = SUBSET_SEED
) -> pd.DataFrame:
    """The subset (item_id, question_type, stratum). ``questions``: the release's ``longitudinal_questions`` in its
    row order; ``metadata``: the release's ``metadata.csv`` (``ecg_id``, ``ecg_type``)."""
    ev = evaluation_set(questions, metadata.set_index("ecg_id")["ecg_type"], eval_seed)
    rng = np.random.default_rng(seed)

    def pick(g: pd.DataFrame, k: int) -> pd.DataFrame:
        drawn: pd.DataFrame = g.sample(min(k, len(g)), random_state=int(rng.integers(2**31)))
        return drawn

    parts = [pick(g, CHANGE_PER_STRATUM) for _, g in ev[ev["question_type"] == "change"].groupby("stratum")]
    parts += [pick(g, SEQ_PER_STRATUM) for _, g in ev[ev["question_type"] == "sequence"].groupby("stratum")]
    isch = ev[ev["question_type"] == "ischemia"]
    parts += [isch[isch["stratum"] == "acute"], pick(isch[isch["stratum"] == "not_acute"], ISCH_NOT_ACUTE)]
    sub = pd.concat(parts, ignore_index=True)

    one = _one(questions)
    taken = one[one["item_id"].isin(set(sub["item_id"]))]
    q4 = one[one["question_type"] == "newischemia"].copy()
    q4["stratum"] = q4["reference"].map(lambda r: "new" if json.loads(r)["new"] else "already_present")
    free = q4[~q4["patient_id"].isin(set(taken["patient_id"]))]
    if free.groupby("stratum").size().min() < NEWST_PER_CLASS:  # too few: other patients, never the same ECG pair
        pairs = set(taken["ecg_ids"].map(lambda e: tuple(sorted(json.loads(e)))))
        free = q4[~q4["ecg_ids"].map(lambda e: tuple(sorted(json.loads(e)))).isin(pairs)]
    for _, g in free.groupby("stratum"):
        parts_q4 = pick(g.drop_duplicates("patient_id"), NEWST_PER_CLASS)[["item_id", "question_type", "stratum"]]
        sub = pd.concat([sub, parts_q4], ignore_index=True)
    assert sub["item_id"].is_unique
    out: pd.DataFrame = sub[["item_id", "question_type", "stratum"]].reset_index(drop=True)
    return out
