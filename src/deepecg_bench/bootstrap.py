"""Patient-level cluster bootstrap shared by every model and task.

One matrix of draw counts (replicates x patients) is made from the seed. A task's items take the count of their
patient as weight, so all models and tasks are resampled the same way and paired differences are exact.
"""

from __future__ import annotations

import numpy as np


class ClusterBootstrap:
    def __init__(self, patient_ids, replicates: int, seed: int):
        self.patients = np.unique(np.asarray(patient_ids))
        self._index = {p: i for i, p in enumerate(self.patients)}
        n = len(self.patients)
        rng = np.random.default_rng(seed)
        self.counts = rng.multinomial(n, np.full(n, 1.0 / n), size=replicates).astype(np.float64)

    def weights(self, item_patients) -> np.ndarray:
        """(replicates, n_items) weights for items belonging to `item_patients`."""
        return self.counts[:, [self._index[p] for p in item_patients]]


def interval(estimate: float, replicates: np.ndarray, ci: float = 0.95) -> dict:
    """Point estimate with a percentile interval; undefined replicates are dropped and counted."""
    values = np.asarray(replicates, dtype=np.float64)
    ok = values[~np.isnan(values)]
    lo, hi = (np.nan, np.nan) if ok.size == 0 else np.quantile(ok, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"estimate": estimate, "ci_low": float(lo), "ci_high": float(hi), "valid_replicates": int(ok.size)}


def paired_difference(est_a: float, rep_a: np.ndarray, est_b: float, rep_b: np.ndarray, ci: float = 0.95) -> dict:
    """A minus B with a percentile interval and a two-sided bootstrap p-value."""
    diff = np.asarray(rep_a) - np.asarray(rep_b)
    ok = diff[~np.isnan(diff)]
    out = interval(est_a - est_b, ok, ci)
    out["p_value"] = float(min(1.0, 2 * min((ok <= 0).mean(), (ok >= 0).mean()))) if ok.size else np.nan
    return out


def holm(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error), in the input order."""
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out
