"""Load a DeepECG-Bench release and pin its ground truth by hash."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

GROUND_TRUTH_FILES = ("metadata.csv", "labels.csv", "qa_pairs.parquet", "label_vocabulary.json")


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _to_binary(series: pd.Series) -> pd.Series:
    """True/False/1/0 (any dtype) -> 1.0/0.0; missing stays NaN."""
    mapped = series.map(lambda v: {"true": 1.0, "false": 0.0}.get(str(v).strip().lower(), v))
    return pd.to_numeric(mapped, errors="coerce")


@dataclass(frozen=True)
class Release:
    root: Path
    metadata: pd.DataFrame  # index ecg_id
    labels: pd.DataFrame  # index ecg_id; outcome labels as float 1/0/NaN
    qa: pd.DataFrame  # index qa_id
    classes: list  # the 77 class names, in vocabulary order
    categories: dict  # category -> class names
    gt_hash: str  # hash of the ground-truth files' checksums

    def patient_ids(self, ecg_ids) -> np.ndarray:
        return self.metadata.loc[list(ecg_ids), "patient_id"].to_numpy()

    def subset(self, ecg_ids=None, qa_ids=None) -> "Release":
        """The release restricted to some ECGs and/or QA pairs (subgroup and sensitivity analyses).
        Score a subset with the full release's bootstrap so that its draws stay paired with the main analysis."""
        meta, labels, qa = self.metadata, self.labels, self.qa
        if ecg_ids is not None:
            keep = meta.index.isin(pd.Index(ecg_ids))
            meta, labels, qa = (
                meta[keep],
                labels[labels.index.isin(meta.index[keep])],
                qa[qa.ecg_id.isin(meta.index[keep])],
            )
        if qa_ids is not None:
            qa = qa[qa.index.isin(pd.Index(qa_ids))]
        return replace(self, metadata=meta, labels=labels, qa=qa)


def load_release(root, verify: bool = True) -> Release:
    """Read the release. With verify=True every ground-truth file must match SHA256SUMS.txt."""
    root = Path(root)
    sums = dict(line.split()[::-1] for line in (root / "SHA256SUMS.txt").read_text().splitlines() if line.strip())
    if verify:
        bad = [f for f in GROUND_TRUTH_FILES if sha256(root / f) != sums.get(f)]
        if bad:
            raise ValueError(f"files differ from SHA256SUMS.txt: {bad}")
    gt_hash = hashlib.sha256("".join(f"{f}:{sums[f]}\n" for f in GROUND_TRUTH_FILES).encode()).hexdigest()

    vocab = json.loads((root / "label_vocabulary.json").read_text())
    metadata = pd.read_csv(root / "metadata.csv").set_index("ecg_id")
    labels = pd.read_csv(root / "labels.csv").set_index("ecg_id")
    for col in ("echonext_shd_binary", "acs_condition_is_acute", "afib_label_2y", "afib_label_5y", "GT_Afib"):
        labels[col] = _to_binary(labels[col])
    qa = pd.read_parquet(root / "qa_pairs.parquet").set_index("qa_id")
    return Release(root, metadata, labels, qa, list(vocab["classes"]), dict(vocab["categories"]), gt_hash)
