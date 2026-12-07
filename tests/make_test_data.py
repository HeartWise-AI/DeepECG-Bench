"""Write the committed test data: synthetic release, canned submissions and golden scoring outputs.

Run once (and again only on purpose, with a CHANGELOG entry):

    python tests/make_test_data.py --vocabulary path/to/label_vocabulary.json

The golden outputs must come from the scoring code that produced the published results.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from deepecg_bench.spec import build_spec
from golden_cases import (
    CASES,
    RELEASE,
    SUBMISSIONS,
    load_synthetic,
    make_answers,
    make_predictions,
    outputs,
    write_golden,
)
from synthetic import build

SPEC = RELEASE.parent / "spec.json"


def write_spec() -> None:
    """Spec of the synthetic release, with a small named question set (all questions of the first 60 ECGs)."""
    release, _ = load_synthetic()
    first = sorted(release.metadata.index)[:60]
    subset = release.qa.index[release.qa.ecg_id.isin(first)]
    SPEC.write_text(build_spec(RELEASE, {"generative_1k": subset}).to_json())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocabulary", type=Path, help="the release's label_vocabulary.json (needed unless --golden-only)")
    ap.add_argument(
        "--golden-only", action="store_true", help="rewrite only the golden outputs (after a declared change)"
    )
    a = ap.parse_args()
    if a.golden_only:
        write_spec()
        release, tasks = load_synthetic()
        for case in CASES:
            write_golden(case.name, outputs(case.run(release, tasks)))
            print(f"golden: {case.name}")
        return
    if RELEASE.exists():
        shutil.rmtree(RELEASE)
    build(RELEASE, a.vocabulary)
    write_spec()
    release, tasks = load_synthetic()
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    make_predictions(release, rng, lvef_pct=False).to_parquet(SUBMISSIONS / "predictions_full.parquet", index=False)
    make_predictions(release, rng, lvef_pct=True).to_parquet(SUBMISSIONS / "predictions_lvef_pct.parquet", index=False)
    make_answers(release, rng).to_parquet(SUBMISSIONS / "answers_mixed.parquet", index=False)
    for case in CASES:
        write_golden(case.name, outputs(case.run(release, tasks)))
        print(f"golden: {case.name}")
    print(f"synthetic release: {len(release.metadata)} ECGs, {len(release.qa)} questions")


if __name__ == "__main__":
    main()
