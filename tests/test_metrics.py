import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from deepecg_bench import metrics as M
from deepecg_bench.bootstrap import ClusterBootstrap, paired_difference


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    y = rng.random(400) < 0.3
    scores = np.round(rng.random(400) + 0.5 * y, 1)          # rounding creates ties
    w = rng.integers(0, 4, 400).astype(float)
    return y, scores, w


def test_auroc_matches_sklearn_with_ties_and_weights(data):
    y, s, w = data
    assert M.auroc(y, s, np.ones(len(y))) == pytest.approx(roc_auc_score(y, s))
    assert M.auroc(y, s, w) == pytest.approx(roc_auc_score(y, s, sample_weight=w))


def test_average_precision_matches_sklearn(data):
    y, s, w = data
    assert M.average_precision(y, s, np.ones(len(y))) == pytest.approx(average_precision_score(y, s))
    assert M.average_precision(y, s, w) == pytest.approx(average_precision_score(y, s, sample_weight=w))


def test_replicate_matrix_gives_one_value_per_row(data):
    y, s, w = data
    W = np.vstack([np.ones(len(y)), w])
    out = M.auroc(y, s, W)
    assert out.shape == (2,) and out[1] == pytest.approx(roc_auc_score(y, s, sample_weight=w))


def test_row_blocks_give_identical_results(data, monkeypatch):
    """Large releases are processed in blocks of replicate rows; the values must not change."""
    y, s, w = data
    rng = np.random.default_rng(2)
    W = rng.integers(0, 4, (37, len(y))).astype(float)
    full_auc, full_ap = M.auroc(y, s, W), M.average_precision(y, s, W)
    monkeypatch.setattr(M, "MAX_CELLS", 3 * len(y))          # 3 replicate rows per block
    assert np.array_equal(M.auroc(y, s, W), full_auc)
    assert np.array_equal(M.average_precision(y, s, W), full_ap)


def test_single_class_is_undefined():
    assert np.isnan(M.auroc(np.zeros(5, bool), np.arange(5.0), np.ones(5)))


def test_micro_f1_and_mean():
    assert M.micro_f1([1, 1], [0, 1], [1, 0], np.ones(2)) == pytest.approx(4 / 6)
    assert M.mean([1.0, 0.0], np.array([3.0, 1.0])) == pytest.approx(0.75)


def test_cluster_bootstrap_is_seeded_and_patient_level():
    patients = np.array(["a", "a", "b", "c"])
    b1, b2 = ClusterBootstrap(patients, 50, 7), ClusterBootstrap(patients, 50, 7)
    W = b1.weights(patients)
    assert np.array_equal(W, b2.weights(patients))
    assert np.array_equal(W[:, 0], W[:, 1])                  # ECGs of one patient move together
    assert np.all(W.sum(axis=1)[:, None] >= 0) and np.allclose(b1.counts.sum(axis=1), 3)


def test_paired_difference_of_identical_models_is_zero():
    reps = np.linspace(0.6, 0.8, 100)
    out = paired_difference(0.7, reps, 0.7, reps)
    assert out["estimate"] == 0 and out["ci_low"] == 0 and out["ci_high"] == 0


def test_macro_f1_matches_per_class_mean():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(3)
    y = rng.random((200, 4)) < 0.3
    p = rng.random((200, 4)) < 0.3
    tp, fp, fn = (p & y).astype(float), (p & ~y).astype(float), (~p & y).astype(float)
    got = M.macro_f1(tp, fp, fn, np.ones(200))
    assert np.isclose(got, f1_score(y, p, average="macro"))
    W = np.vstack([np.ones(200), np.r_[np.ones(100), np.zeros(100)]])
    reps = M.macro_f1(tp, fp, fn, W)
    assert np.isclose(reps[1], f1_score(y[:100], p[:100], average="macro"))


def test_holm_matches_hand_computation():
    from deepecg_bench.bootstrap import holm
    got = holm([0.01, 0.04, 0.03, 0.20])
    # sorted 0.01, 0.03, 0.04, 0.20 -> 0.04, 0.09, 0.09 (monotone), 0.20
    assert np.allclose(got, [0.04, 0.09, 0.09, 0.20])
