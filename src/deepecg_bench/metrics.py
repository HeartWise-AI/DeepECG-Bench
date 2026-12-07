"""Metrics with case weights, computed for all bootstrap replicates at once.

Each function takes `W` of shape (n,) for the point estimate or (B, n) for B bootstrap replicates (weights are how
often each item's patient was drawn) and returns a float or an array of B values. NaN means undefined (e.g. a
replicate without positives).
"""
from __future__ import annotations

import numpy as np


def _as_2d(W):
    W = np.asarray(W, dtype=np.float64)
    return (W[None, :], True) if W.ndim == 1 else (W, False)


def _finish(values, single):
    return float(values[0]) if single else values


def _tie_groups(scores):
    """Order by score and the start index of each run of tied scores."""
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    return order, starts


MAX_CELLS = 20_000_000   # replicate x item cells per block in the sort-based metrics (about 160 MB of float64)


def _row_blocks(W):
    """Blocks of replicate rows, so that memory stays bounded for large releases; results are unchanged."""
    step = max(1, MAX_CELLS // max(1, W.shape[1]))
    return [W[i:i + step] for i in range(0, W.shape[0], step)]


def auroc(y, scores, W):
    """Weighted area under the ROC curve (ties count one half)."""
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    W, single = _as_2d(W)
    order, starts = _tie_groups(scores)
    ys = y[order]
    out = []
    for Wb in _row_blocks(W):
        Ws = Wb[:, order]
        pos = np.add.reduceat(Ws * ys, starts, axis=1)
        neg = np.add.reduceat(Ws * ~ys, starts, axis=1)
        neg_below = np.cumsum(neg, axis=1) - neg
        num = np.sum(pos * (neg_below + 0.5 * neg), axis=1)
        den = pos.sum(axis=1) * neg.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(den > 0, num / den, np.nan))
    return _finish(np.concatenate(out), single)


def average_precision(y, scores, W):
    """Weighted average precision (area under the precision-recall curve, step-wise as in scikit-learn)."""
    y = np.asarray(y, dtype=bool)
    scores = -np.asarray(scores, dtype=np.float64)          # descending
    W, single = _as_2d(W)
    order, starts = _tie_groups(scores)
    ys = y[order]
    out = []
    for Wb in _row_blocks(W):
        Ws = Wb[:, order]
        tp = np.add.reduceat(Ws * ys, starts, axis=1)
        fp = np.add.reduceat(Ws * ~ys, starts, axis=1)
        ctp, cfp = np.cumsum(tp, axis=1), np.cumsum(fp, axis=1)
        total = ctp[:, -1:]
        with np.errstate(invalid="ignore", divide="ignore"):
            precision = np.where(ctp + cfp > 0, ctp / (ctp + cfp), 0.0)
            ap = np.sum(tp / total * precision, axis=1)
            out.append(np.where(total[:, 0] > 0, ap, np.nan))
    return _finish(np.concatenate(out), single)


def mean(x, W):
    x = np.asarray(x, dtype=np.float64)
    W, single = _as_2d(W)
    total = W.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _finish(np.where(total > 0, W @ x / total, np.nan), single)


def micro_f1(tp, fp, fn, W):
    W, single = _as_2d(W)
    t, f_p, f_n = (W @ np.asarray(v, dtype=np.float64) for v in (tp, fp, fn))
    den = 2 * t + f_p + f_n
    with np.errstate(invalid="ignore", divide="ignore"):
        return _finish(np.where(den > 0, 2 * t / den, np.nan), single)


def macro_f1(tp, fp, fn, W):
    """Mean over classes of per-class F1; tp/fp/fn are (items, classes) counts."""
    W, single = _as_2d(W)
    t, f_p, f_n = (W @ np.asarray(v, dtype=np.float64) for v in (tp, fp, fn))
    den = 2 * t + f_p + f_n
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(den > 0, 2 * t / den, np.nan)
        return _finish(np.nanmean(f1, axis=1), single)


def sensitivity_specificity(y, pred, W):
    """Sensitivity and specificity of a binary prediction."""
    y = np.asarray(y, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    return mean(pred[y], _cols(W, y)), mean(~pred[~y], _cols(W, ~y))


def _cols(W, mask):
    W = np.asarray(W)
    return W[..., mask]
