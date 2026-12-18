"""Compare a reproduced folder (reproduce/reproduce.py) with the published numbers in reproduce/expected.

With the published package versions (numpy 1.26.4, pandas 2.3.3, scikit-learn 1.7.2, nltk 3.10.0, rouge-score 0.1.2)
and the BLAS thread count of the published runs (128 threads), every number is identical. The bootstrap's matrix
products sum in another order with another thread count or other package versions, which moves confidence bounds by
about 1e-15; ``--atol 1e-14`` shows whether the differences are only that. Numbers are read exactly
(``float_precision="round_trip"``; pandas' default CSV parser can change the last bit).

    python reproduce/check.py --out reproduced [--atol 1e-12]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED = Path(__file__).with_name("expected")
CHECKS = {
    # file in expected/: (reproduced files, key columns, columns compared)
    "results_summary.csv": (
        "results/*/summary.csv",
        ["model", "track", "task", "metric"],
        ["gt_hash", "tasks_hash", "n", "estimate", "ci_low", "ci_high", "valid_replicates", "classes"],
    ),
    "judge_summary.csv": (
        "judge/*/judge_summary.csv",
        ["model", "category"],
        ["n", "weight", "mean_score", "ci_low", "ci_high", "not_stated_rate", "findings_fallback_rate"],
    ),
    "lexical_summary.csv": (
        "lexical/*/lexical_summary.csv",
        ["model", "category"],
        ["questions"]
        + [f"{m}{s}" for m in ("rouge1", "rouge2", "rougeL", "bleu4", "meteor") for s in ("", "_lo", "_hi")],
    ),
    "longitudinal_summary.csv": (
        "longitudinal/*/judge_summary.csv",
        ["model", "question_type", "metric", "condition", "layout"],
        ["n", "estimate", "ci_low", "ci_high", "valid_replicates", "parsed"],
    ),
    "longitudinal_contrasts.csv": (
        "longitudinal/*/judge_contrasts.csv",
        ["model", "question_type", "metric", "contrast", "layout"],
        ["estimate", "ci_low", "ci_high", "valid_replicates", "p_value"],
    ),
    "longitudinal_sequence_by_n.csv": (
        "longitudinal/*/judge_sequence_by_n.csv",
        ["model", "condition", "layout", "ecgs", "metric"],
        ["n", "estimate", "ci_low", "ci_high", "valid_replicates"],
    ),
    "longitudinal_sequence_by_n_contrasts.csv": (
        "longitudinal/*/judge_sequence_by_n_contrasts.csv",
        ["model", "layout", "ecgs", "metric", "contrast"],
        ["estimate", "ci_low", "ci_high", "valid_replicates"],
    ),
}


def compare(name: str, out: Path, atol: float) -> bool:
    pattern, keys, cols = CHECKS[name]
    expected = pd.read_csv(EXPECTED / name, float_precision="round_trip")
    files = sorted(out.glob(pattern))
    if not files:
        print(f"[{name}] nothing reproduced yet ({pattern})")
        return True
    got = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in files], ignore_index=True)
    expected = expected[expected.model.isin(set(got.model))]
    merged = expected.merge(got, on=keys, how="outer", suffixes=("_expected", "_got"), indicator=True)
    missing = merged[merged._merge != "both"]
    bad = []
    for c in cols:
        a, b = merged[f"{c}_expected"], merged[f"{c}_got"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            x, y = a.to_numpy(float), b.to_numpy(float)
            differ = ~((x == y) | (np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= atol))
        else:
            differ = (a.astype(str) != b.astype(str)).to_numpy()
        if differ.any():
            bad.append(f"{c} ({int(differ.sum())} rows)")
    ok = missing.empty and not bad
    print(f"[{name}] {got.model.nunique()} models, {len(got):,} rows: "
          + ("identical" if ok and atol == 0 else "equal within atol" if ok else
             f"DIFFERENT: {', '.join(bad) or ''} {len(missing)} unmatched rows"))  # fmt: skip
    return ok


def compare_subset(out: Path) -> bool:
    """The longitudinal subset drawn again, row for row against the published list."""
    got = out / "longitudinal" / "subset.csv"
    if not got.is_file():
        print("[longitudinal_subset.csv] nothing reproduced yet (longitudinal/subset.csv)")
        return True
    ok = pd.read_csv(got).equals(pd.read_csv(EXPECTED / "longitudinal_subset.csv"))
    print(f"[longitudinal_subset.csv] {'identical' if ok else 'DIFFERENT'}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--atol", type=float, default=0.0)
    a = ap.parse_args()
    results = [compare(name, a.out, a.atol) for name in CHECKS]  # every file is compared and reported
    results.append(compare_subset(a.out))
    ok = all(results)
    print("ALL REPRODUCED" if ok else "SOME NUMBERS DIFFER")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
