"""The scoring code must reproduce the committed golden outputs (synthetic release, no patient data).

The bootstrap draws must be identical on every platform and package version. Values may differ only by floating-point
rounding (1e-12): sums of floats depend on the CPU's vector instructions, so a different machine can change the last
digit (seen: 4e-15 on GitHub runners with the published versions). Identity with the published results is checked on
the restricted-access release, not here.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from deepecg_bench.selftest import selftest
from golden_cases import CASES, GOLDEN, load_synthetic, outputs

ATOL = 1e-12
#: SHA-256 of the bootstrap draw matrix on the synthetic release (200 replicates); must not depend on versions.
DRAWS_SHA256 = "c5863a450f11"


@pytest.fixture(scope="module")
def synthetic():
    return load_synthetic()


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_scoring_matches_golden(case, synthetic):
    release, tasks = synthetic
    got = outputs(case.run(release, tasks))
    folder = GOLDEN / case.name
    expected_files = {p.stem for p in folder.iterdir() if p.suffix in {".csv", ".npz"}}
    assert set(got) == expected_files
    for key, value in got.items():
        if isinstance(value, dict):
            ref = np.load(folder / f"{key}.npz")
            assert set(ref.files) == set(value)
            for k in ref.files:
                np.testing.assert_allclose(
                    value[k], ref[k], rtol=0, atol=ATOL, equal_nan=True, err_msg=f"{case.name}/{key}/{k}"
                )
        else:
            ref_df = pd.read_csv(folder / f"{key}.csv")
            got_df = pd.read_csv(pd.io.common.StringIO(value.to_csv(index=False)))
            pd.testing.assert_frame_equal(
                got_df, ref_df, check_exact=False, rtol=0, atol=ATOL, obj=f"{case.name}/{key}"
            )


def test_bootstrap_draws_do_not_depend_on_versions(synthetic):
    from deepecg_bench.bootstrap import ClusterBootstrap

    release, tasks = synthetic
    boot = ClusterBootstrap(release.metadata.patient_id, 200, tasks["seed"])
    assert hashlib.sha256(boot.counts.tobytes()).hexdigest()[:12] == DRAWS_SHA256


def test_selftest_passes_on_synthetic_release(synthetic):
    """Ground truth scores perfectly. The shuffled-label check uses a +-0.05 band sized for 25,000 ECGs; with 300
    synthetic ECGs chance AUROC varies more, so it is checked with a wider band."""
    release, tasks = synthetic
    failures = selftest(release, tasks, replicates=20)
    assert [f for f in failures if not f.startswith("shuffled")] == []
    for f in failures:
        if f.startswith("shuffled"):
            assert abs(float(f.split(" = ")[1].split()[0]) - 0.5) < 0.15, f


def test_synthetic_release_covers_every_question_type(synthetic):
    release, _ = synthetic
    assert release.qa.prompt_category.nunique() == 14
