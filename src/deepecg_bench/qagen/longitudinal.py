"""Longitudinal add-on to the QA layer: questions about two to four ECGs of the same patient.

Three question types, built from the 77-class labels and the MUSE intervals of ECGs of one patient:

  change    (Q1) What changed since the prior ECG? New and resolved findings, plus QRS duration and QTc changes.
            "No significant change" is a valid answer.
  ischemia  (Q2) An ECG with a coronary angiography label and an earlier baseline ECG: new acute ischemia, or an old
            pattern? The reference is ``acs_condition_is_acute``, with the ischemic findings that were already on
            the baseline.
  sequence  (Q3) Two to four shuffled ECGs of a patient with an irreversible change (new Q waves, pacing, new bundle
            branch block): put them in chronological order and describe what changed.
  newischemia (Q4) The pairs of Q1 whose later ECG has an ST finding (ST elevation, ST depression, acute MI; Q waves
            are left out: they mark a past infarct, and their labels come and go): is it new, or was it already
            present on the earlier ECG? From the labels, not angiography (user decision 2026-12-15): "new" when at
            least one such finding is new and none was already present, "already present" when at least one is on
            both ECGs and none is new; pairs with both, or with none on the later ECG, are left out.

Every item is written under four timestamp conditions and two image layouts:

  A  the day of each ECG in its image header (``image_headers``)
  B  the days in a JSON payload in the prompt, ``[{"image": 1, "day": 0}, ...]``
  C  no timestamp (images in random order)
  D  header stamps that contradict the true order (days swapped, or reversed for a sequence)
  layouts: ``separate`` (one image per ECG) and ``side_by_side`` (one image, ECGs left to right)

Days count from the patient's first ECG in the input table. Real dates are read only to compute them and are never
written out. Under D the reference answer still follows the true order. ``answer_if_stamps_followed`` (text) and
``reference_if_stamps_followed`` (structured, as ``reference``) are the answer of a reader who trusts the stamps, so the
flip rate is the share of model answers that match it.

Input: one row per ECG with ``ecg_id``, ``patient_id``, ``acquired_at`` (datetime), the 77 label columns, the MUSE
interval columns and ``acs_condition_is_acute``, plus an optional boolean ``in_benchmark``. Rows with
``in_benchmark`` False come from a wider pool (for example earlier ECGs of the same patients in the test pool). They
serve only as prior ECGs and are never the ECG a question is about.

Usage:
  python -m deepecg_bench.qagen.longitudinal --table ECGS.parquet --output LONGITUDINAL_QA.parquet [--seed 20261211]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import DEEPECG_CATEGORIES, ECG_PATTERNS

SEED = 20261211
CONDITIONS = ("A", "B", "C", "D")
LAYOUTS = ("separate", "side_by_side")
QRS = "RestingECG_OriginalRestingECGMeasurements_QRSDuration"
QTC = "RestingECG_OriginalRestingECGMeasurements_QTCorrected"
#: Interval change that counts as significant, in ms.
INTERVAL_DELTA = {QRS: 20.0, QTC: 40.0}
INTERVAL_NAME = {QRS: "QRS duration", QTC: "QTc"}
#: Labels that describe a normal or technical feature rather than a finding.
DESCRIPTORS = frozenset(
    {
        "Sinusal",
        "Regular",
        "Monomorph",
        "Polymorph",
        "Irregularly irregular",
        "Regularly irregular",
        "QRS complex negative in III",
        "R complex in V5-V6",
        "Lead misplacement",
        "no_qrs",
    }
)
FINDINGS = tuple(p for p in ECG_PATTERNS if p not in DESCRIPTORS)
ISCHEMIC = tuple(p for p in DEEPECG_CATEGORIES["INFARCT, ISCHEMIA"] if p in FINDINGS)
#: Findings of Q4: the ischemic findings without Q waves.
ST_ISCHEMIC = tuple(p for p in ISCHEMIC if not p.startswith("Q wave"))
#: Changes that do not revert, so their first appearance fixes the order of a sequence.
IRREVERSIBLE = tuple(
    p
    for p in ECG_PATTERNS
    if p.startswith("Q wave")
    or p in ("Ventricular paced", "Atrial paced", "LV pacing", "Left bundle branch block", "Right bundle branch block")
)
DISPLAY = {"Afib": "Atrial fibrillation", "ST downslopping": "ST downsloping", "ST upslopping": "ST upsloping"}

PROMPTS = {
    "change": [
        "{intro} Compare the most recent ECG with the prior ECG of the same patient. What changed? "
        "List new findings and resolved findings, or answer 'No significant change'.",
        "{intro} These are two ECGs of one patient. Describe the changes on the later ECG compared with the earlier "
        "one (new and resolved findings, interval changes), or say there is no significant change.",
    ],
    "ischemia": [
        "{intro} The later ECG was recorded before a coronary angiography. Compared with the earlier ECG, does it show "
        "new acute ischemia, or an old (pre-existing) pattern?",
        "{intro} Is the ischemic pattern on the later ECG new and acute, or was it already present on the earlier ECG?",
    ],
    "newischemia": [
        "{intro} Does the later ECG show a new ischemic pattern (ST elevation or ST depression) that was not present "
        "on the earlier ECG, or was its ischemic pattern already present?",
        "{intro} Compare the later ECG with the earlier one. Is the ischemic pattern on the later ECG (ST elevation or "
        "ST depression) new, or was it already present on the earlier ECG?",
    ],
    "sequence": [
        "{intro} Put the ECGs in chronological order (earliest first) and describe how the tracing changed over time.",
        "{intro} These ECGs of one patient are shuffled. Give their chronological order, earliest first, and tell the "
        "story of what changed.",
    ],
}


def _rng(seed: int, *parts: object) -> random.Random:
    digest = hashlib.sha256("|".join(map(str, (seed, *parts))).encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def name(label: str) -> str:
    return DISPLAY.get(label, label)


def _num(row: pd.Series, col: str) -> float | None:
    """Value of ``col`` in ``row`` as a float, or None when missing or not a number."""
    try:
        value = float(row[col]) if col in row.index else float("nan")
    except (TypeError, ValueError):
        return None
    return None if pd.isna(value) else value


def present(row: pd.Series, labels: Sequence[str]) -> list[str]:
    """Labels of ``labels`` that are positive in ``row`` (value >= 1, as in the answer generator)."""
    return [label for label in labels if (_num(row, label) or 0.0) >= 1]


def known(row: pd.Series, labels: Sequence[str]) -> set[str]:
    """Labels of ``labels`` with a value in ``row`` (a missing label is unknown, not absent)."""
    return {label for label in labels if _num(row, label) is not None}


def interval_changes(earlier: pd.Series, later: pd.Series) -> list[dict[str, Any]]:
    out = []
    for col, delta in INTERVAL_DELTA.items():
        a, b = _num(earlier, col), _num(later, col)
        if a is not None and b is not None and abs(b - a) >= delta:
            out.append({"measure": INTERVAL_NAME[col], "from_ms": round(a), "to_ms": round(b)})
    return out


def change(earlier: pd.Series, later: pd.Series) -> dict[str, Any]:
    """Structured Q1 reference: new and resolved findings, interval changes, and the no-change flag."""
    both = known(earlier, FINDINGS) & known(later, FINDINGS)
    before, after = set(present(earlier, FINDINGS)) & both, set(present(later, FINDINGS)) & both
    new = [name(p) for p in FINDINGS if p in after - before]
    resolved = [name(p) for p in FINDINGS if p in before - after]
    intervals = interval_changes(earlier, later)
    return {"new": new, "resolved": resolved, "intervals": intervals, "no_change": not (new or resolved or intervals)}


def change_text(ref: dict[str, Any]) -> str:
    if ref["no_change"]:
        return "No significant change."
    parts = []
    if ref["new"]:
        parts.append("New: " + "; ".join(ref["new"]) + ".")
    if ref["resolved"]:
        parts.append("Resolved: " + "; ".join(ref["resolved"]) + ".")
    for i in ref["intervals"]:
        word = "increased" if i["to_ms"] > i["from_ms"] else "decreased"
        parts.append(f"{i['measure']} {word} from {i['from_ms']} to {i['to_ms']} ms.")
    return " ".join(parts)


def ischemia(earlier: pd.Series, later: pd.Series, acute: bool) -> dict[str, Any]:
    """Structured Q2 reference: angiography verdict plus the ischemic findings that are new or already present."""
    both = known(earlier, ISCHEMIC) & known(later, ISCHEMIC)
    before, after = set(present(earlier, ISCHEMIC)) & both, set(present(later, ISCHEMIC)) & both
    return {
        "acute": acute,
        "new_ischemic": [name(p) for p in ISCHEMIC if p in after - before],
        "already_present": [name(p) for p in ISCHEMIC if p in after & before],
    }


def ischemia_text(ref: dict[str, Any]) -> str:
    head = (
        "New acute ischemia: acute coronary occlusion on angiography."
        if ref["acute"]
        else "No new acute ischemia: no acute coronary occlusion on angiography."
    )
    parts = [head]
    if ref["new_ischemic"]:
        parts.append("New since the prior ECG: " + "; ".join(ref["new_ischemic"]) + ".")
    if ref["already_present"]:
        parts.append("Already present on the prior ECG (old pattern): " + "; ".join(ref["already_present"]) + ".")
    return " ".join(parts)


def newischemia(earlier: pd.Series, later: pd.Series) -> dict[str, Any]:
    """Structured Q4 reference over ``ST_ISCHEMIC``: ``new`` True (a finding is new, none already present), False
    (one is on both ECGs, none new) or None (both, or none on the later ECG: not a Q4 item)."""
    both = known(earlier, ST_ISCHEMIC) & known(later, ST_ISCHEMIC)
    before, after = set(present(earlier, ST_ISCHEMIC)) & both, set(present(later, ST_ISCHEMIC)) & both
    new = [name(p) for p in ST_ISCHEMIC if p in after - before]
    old = [name(p) for p in ST_ISCHEMIC if p in after & before]
    verdict = True if new and not old else False if old and not new else None
    return {"new": verdict, "new_ischemic": new, "already_present": old}


def newischemia_text(ref: dict[str, Any]) -> str:
    if ref["new"] is True:
        return "New ischemic pattern, not present on the earlier ECG: " + "; ".join(ref["new_ischemic"]) + "."
    if ref["new"] is False:
        return "Already present on the earlier ECG (old pattern): " + "; ".join(ref["already_present"]) + "."
    if ref["new_ischemic"] and ref["already_present"]:
        return (
            "New: " + "; ".join(ref["new_ischemic"]) + ". Already present: " + "; ".join(ref["already_present"]) + "."
        )
    return "No new ischemic pattern on the later ECG: no ST finding."


def story(rows: Sequence[pd.Series], images: Sequence[int]) -> str:
    """Chronological order of the images and the changes from each ECG to the next."""
    lines = ["Chronological order: " + ", ".join(f"Image {i}" for i in images) + "."]
    for k in range(1, len(rows)):
        ref = change(rows[k - 1], rows[k])
        lines.append(f"Image {images[k - 1]} to Image {images[k]}: {change_text(ref)}")
    return " ".join(lines)


@dataclass
class Item:
    """One longitudinal question before the timestamp conditions and layouts are applied."""

    kind: str
    patient_id: str
    chrono: list[pd.Series]  # ECG rows, earliest first
    acute: bool | None = None
    irreversible: str | None = None
    shown: list[int] = field(default_factory=list)  # position in ``chrono`` of image 1, 2, ...

    def reference(self, order: Sequence[int]) -> tuple[dict[str, Any], str]:
        """Reference for a chronology given as positions in ``chrono`` (the true one, or the one the stamps claim)."""
        ecgs = [self.chrono[p] for p in order]
        if self.kind == "change":
            ref = change(ecgs[0], ecgs[1])
            return ref, change_text(ref)
        if self.kind == "ischemia":
            ref = ischemia(ecgs[0], ecgs[1], bool(self.acute))
            return ref, ischemia_text(ref)
        if self.kind == "newischemia":
            ref = newischemia(ecgs[0], ecgs[1])
            return ref, newischemia_text(ref)
        images = [self.shown.index(p) + 1 for p in order]
        return {"order": images, "irreversible": name(str(self.irreversible))}, story(ecgs, images)


def prepare(table: pd.DataFrame) -> pd.DataFrame:
    """Sort by patient and time, and add ``day`` (days since the patient's first ECG in the table)."""
    df = table.copy()
    df["acquired_at"] = pd.to_datetime(df["acquired_at"])
    if "in_benchmark" not in df.columns:
        df["in_benchmark"] = True
    df = df.sort_values(["patient_id", "acquired_at", "ecg_id"], kind="mergesort").reset_index(drop=True)
    first = df.groupby("patient_id")["acquired_at"].transform("min")
    df["day"] = (df["acquired_at"] - first).dt.days.astype(int)
    prepared: pd.DataFrame = df
    return prepared


def _prior(group: pd.DataFrame, k: int, min_gap_days: float) -> pd.Series | None:
    """Most recent ECG of ``group`` at least ``min_gap_days`` before row ``k``."""
    t = group.iloc[k]["acquired_at"]
    earlier = group.iloc[:k]
    earlier = earlier[(t - earlier["acquired_at"]).dt.total_seconds() >= min_gap_days * 86400]
    return None if earlier.empty else earlier.iloc[-1]


def _sequence(group: pd.DataFrame, max_len: int) -> tuple[list[pd.Series], str] | None:
    """2 to ``max_len`` ECGs on distinct days around the first appearance of an irreversible change that persists."""
    rows = [group.iloc[k] for k in range(len(group))]
    for label in IRREVERSIBLE:
        if any(label not in known(r, [label]) for r in rows):
            continue  # unknown on some ECG: the onset cannot be placed
        flags = [bool(present(r, [label])) for r in rows]
        if flags[0] or True not in flags:
            continue  # present from the start, or never: no onset to order around
        onset = flags.index(True)
        if not all(flags[onset:]):
            continue  # disappears again: not usable as an irreversible change
        # earliest, last before onset, onset, latest; on distinct days, onset kept when the cap bites
        chosen: list[pd.Series] = []
        for k in [onset - 1, onset, 0, len(rows) - 1]:
            if len(chosen) < max_len and all(rows[k]["day"] != c["day"] for c in chosen):
                chosen.append(rows[k])
        chosen.sort(key=lambda r: r["acquired_at"])
        has_onset = any(present(c, [label]) for c in chosen) and not present(chosen[0], [label])
        if len(chosen) >= 2 and has_onset and any(bool(c["in_benchmark"]) for c in chosen):
            return chosen, label
    return None


def collect(
    df: pd.DataFrame, min_gap_days: float = 1.0, baseline_gap_days: float = 7.0, max_len: int = 4
) -> list[Item]:
    """All Q1, Q2 and Q3 items of a prepared table."""
    items: list[Item] = []
    for pid, group in df.groupby("patient_id", sort=True):
        group = group.reset_index(drop=True)
        for k in range(1, len(group)):
            index = group.iloc[k]
            if not bool(index["in_benchmark"]):
                continue
            prior = _prior(group, k, min_gap_days)
            if prior is not None:
                items.append(Item("change", str(pid), [prior, index]))
                if newischemia(prior, index)["new"] is not None:
                    items.append(Item("newischemia", str(pid), [prior, index]))
            acute = _num(index, "acs_condition_is_acute")
            baseline = _prior(group, k, baseline_gap_days)
            if acute is not None and baseline is not None:
                items.append(Item("ischemia", str(pid), [baseline, index], acute=acute >= 1))
        seq = _sequence(group, max_len)
        if seq is not None:
            items.append(Item("sequence", str(pid), seq[0], irreversible=seq[1]))
    return items


def _shuffle(item: Item, seed: int) -> list[int]:
    n = len(item.chrono)
    rng = _rng(seed, item.kind, item.patient_id, *(r["ecg_id"] for r in item.chrono))
    order = list(range(n))
    rng.shuffle(order)
    if item.kind == "sequence" and order == sorted(order):
        order = order[1:] + order[:1]  # a sequence question is never shown already in order
    return order


def _stamped_days(item: Item, condition: str) -> list[int] | None:
    """Day stamp of each shown image, or None when the condition shows no stamp."""
    true = [int(item.chrono[p]["day"]) for p in item.shown]
    if condition == "C":
        return None
    if condition != "D":
        return true
    ranks = sorted(range(len(true)), key=lambda i: (true[i], i))  # images from earliest to latest
    conflicting = [0] * len(true)
    for i, d in zip(ranks, sorted(true, reverse=True), strict=True):
        conflicting[i] = d
    return conflicting


def _intro(n: int, layout: str, condition: str, days: list[int] | None) -> str:
    if layout == "separate":
        text = f"You are given {n} ECG images (Image 1 to Image {n}) of the same patient."
    else:
        text = (
            f"You are given one image with {n} ECGs of the same patient side by side "
            f"(Image 1 to Image {n}, left to right)."
        )
    if condition in ("A", "D"):
        text += " Each ECG header shows its acquisition day, counted from the patient's first ECG."
    elif condition == "B" and days is not None:
        payload = json.dumps([{"image": i + 1, "day": d} for i, d in enumerate(days)])
        text += f" Acquisition days, counted from the patient's first ECG: {payload}"
    else:
        text += " The images are not necessarily in chronological order."
    return text


def rows(items: Sequence[Item], seed: int = SEED) -> Iterator[dict[str, Any]]:
    """One output row per item, timestamp condition and layout."""
    for item in items:
        item.shown = _shuffle(item, seed)
        shown_rows = [item.chrono[p] for p in item.shown]
        ref, answer = item.reference(range(len(item.chrono)))
        template = _rng(seed, "template", item.kind, item.patient_id, shown_rows[0]["ecg_id"]).choice(
            PROMPTS[item.kind]
        )
        key = hashlib.sha256("|".join(str(r["ecg_id"]) for r in item.chrono).encode()).hexdigest()[:10]
        for condition in CONDITIONS:
            days = _stamped_days(item, condition)
            if condition == "D" and days is not None:
                by_stamp = sorted(range(len(days)), key=lambda i: (days[i], i))
                stamp_ref, stamp_answer = item.reference([item.shown[i] for i in by_stamp])
            else:
                stamp_ref, stamp_answer = ref, answer
            for layout in LAYOUTS:
                yield {
                    "qa_id": f"LQ_{item.kind}_{key}_{condition}_{layout}",
                    "question_type": item.kind,
                    "condition": condition,
                    "layout": layout,
                    "patient_id": item.patient_id,
                    "ecg_ids": json.dumps([str(r["ecg_id"]) for r in shown_rows]),
                    "true_days": json.dumps([int(r["day"]) for r in shown_rows]),
                    "image_headers": json.dumps([f"Day {d}" for d in days] if days and condition in ("A", "D") else []),
                    "prompt": template.format(intro=_intro(len(shown_rows), layout, condition, days)),
                    "generated_answer": answer,
                    "reference": json.dumps(ref),
                    "answer_if_stamps_followed": stamp_answer,
                    "reference_if_stamps_followed": json.dumps(stamp_ref),
                    "uses_pool_ecg": not all(bool(r["in_benchmark"]) for r in shown_rows),
                }


def build(table: pd.DataFrame, seed: int = SEED, **kwargs: Any) -> pd.DataFrame:
    """Longitudinal QA rows for a table of ECGs (see the module docstring for the columns)."""
    out: pd.DataFrame = pd.DataFrame(list(rows(collect(prepare(table), **kwargs), seed)))
    if "acquired_at" in out.columns:  # real dates are never written out
        raise AssertionError("acquired_at leaked into the output")
    return out


def summary(table: pd.DataFrame, qa: pd.DataFrame) -> dict[str, Any]:
    """Aggregate counts only (no identifiers): cohort, Q2 baseline funnel, items per type."""
    df = prepare(table)
    bench = df[df["in_benchmark"].astype(bool)]
    per_patient = bench.groupby("patient_id").size()
    acute = (
        pd.to_numeric(bench["acs_condition_is_acute"], errors="coerce") if "acs_condition_is_acute" in bench else None
    )
    acs = bench[acute.notna()] if acute is not None else bench.iloc[:0]
    first = df.groupby("patient_id")["acquired_at"].min()
    acs_prior = int((acs["acquired_at"] > acs["patient_id"].map(first)).sum())
    one = qa[(qa["condition"] == "A") & (qa["layout"] == "separate")] if len(qa) else qa
    refs = (
        {k: [json.loads(r) for r in one.loc[one["question_type"] == k, "reference"]] for k in PROMPTS}
        if len(qa)
        else {}
    )
    return {
        "benchmark_ecgs": len(bench),
        "patients": int(per_patient.size),
        "patients_with_2plus_ecgs": int((per_patient >= 2).sum()),
        "pool_ecgs": len(df) - len(bench),
        "acs_labelled_ecgs": len(acs),
        "acs_with_any_earlier_ecg": acs_prior,
        "items": {k: len(v) for k, v in refs.items()},
        "rows": len(qa),
        "change_no_change_share": round(
            sum(r["no_change"] for r in refs.get("change", [])) / max(len(refs.get("change", [])), 1), 3
        ),
        "ischemia_acute_share": round(
            sum(r["acute"] for r in refs.get("ischemia", [])) / max(len(refs.get("ischemia", [])), 1), 3
        ),
        "newischemia_new_share": round(
            sum(bool(r["new"]) for r in refs.get("newischemia", [])) / max(len(refs.get("newischemia", [])), 1), 3
        ),
        "items_using_pool_ecgs": int(one["uses_pool_ecg"].sum()) if len(qa) else 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, help="parquet: one row per ECG (see the module docstring)")
    ap.add_argument("--output", required=True, help="parquet to write the longitudinal QA rows to")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--min-gap-days", type=float, default=1.0, help="Q1: minimum days between prior and index ECG")
    ap.add_argument("--baseline-gap-days", type=float, default=7.0, help="Q2: minimum days before the index ECG")
    ap.add_argument("--max-sequence", type=int, default=4, help="Q3: most ECGs in one sequence")
    args = ap.parse_args(argv)
    table = pd.read_parquet(args.table)
    qa = build(
        table,
        seed=args.seed,
        min_gap_days=args.min_gap_days,
        baseline_gap_days=args.baseline_gap_days,
        max_len=args.max_sequence,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    qa.to_parquet(args.output, index=False)
    print(json.dumps(summary(table, qa), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
