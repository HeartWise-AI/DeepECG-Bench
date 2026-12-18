"""Reproduce the published baseline results from the baseline outputs (no model runs, no API calls).

Needs two folders:
  --data     the DeepECG-Bench dataset (PhysioNet package): ECGs, labels, questions;
  --outputs  the baseline outputs: the inference package of the authors (internal, not part of the PhysioNet release),
             with models.csv, classifiers/<model>/predictions.parquet, generative/<model>/answers.parquet, subsets/ and
             judge_cache/.
It runs the commands of this repository, exactly as a user runs them:

  classifiers  deepecg-bench evaluate --predictions classifiers/<model>/predictions.parquet -> OUT/results/<model>
  deepecg_tok  deepecg-bench evaluate --answers generative/deepecg_tok/answers.parquet --labeler
                                                                             -> OUT/results/deepecg_tok
  judge        deepecg-bench judge score (generative subset, offline from judge_cache/)        -> OUT/judge/<model>
  lexical      deepecg-bench lexical (generative subset)                                       -> OUT/lexical/<model>
  table        deepecg-bench table over OUT/results                                           -> OUT/main_table.md
  longitudinal deepecg-bench longitudinal subset (the 660-item subset drawn again)   -> OUT/longitudinal/subset.csv
               deepecg-bench longitudinal judge score per run of longitudinal/models.csv, offline from
               longitudinal/judge_cache/ (questions from the dataset)                 -> OUT/longitudinal/<run>

Then `python reproduce/check.py --out OUT` compares every number with the published ones (reproduce/expected).

    pip install -e ".[run,labeler,judge,lexical]"
    python -m nltk.downloader punkt punkt_tab wordnet omw-1.4
    python reproduce/reproduce.py --data /path/to/deepecg-bench --outputs /path/to/deepecg-bench-inference \
        --out reproduced [--steps classifiers,judge] [--jobs 8]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from deepecg_bench.cli import main as cli

STEPS = ("classifiers", "deepecg_tok", "judge", "lexical", "table", "longitudinal")
LABELER = "heartwise/Bert_diagnosis2classification_En_Fr"
OUTPUT_FILE = {"classifier": "predictions.parquet", "generator": "answers.parquet"}


def commands(
    data: Path, outputs: Path, out: Path, steps: list[str], labeler: str, resent: bool, workers: int
) -> list[list[str]]:
    """The command lines of the scoring steps (the table step runs after them)."""
    models = pd.read_csv(outputs / "models.csv")
    subset = str(outputs / "subsets" / "generative_ecgs.csv")
    release = ["--release", str(data)]
    cmds: list[list[str]] = []
    for m, kind, folder in zip(models.model, models.type, models.folder, strict=True):
        path = str(outputs / folder / OUTPUT_FILE[kind])
        if kind == "generator" and m == "deepecg_tok" and "deepecg_tok" in steps:
            cmds.append(["evaluate", *release, "--name", m, "--answers", path, "--labeler", labeler,
                         "--out", str(out / "results" / m)])  # fmt: skip
        if kind == "classifier" and "classifiers" in steps:
            cmds.append(["evaluate", *release, "--name", m, "--predictions", path, "--out", str(out / "results" / m)])
        if kind == "generator" and "judge" in steps:
            cmds.append(["judge", "score", "--answers", path, *release, "--cache", str(outputs / "judge_cache"),
                         "--subset", subset, "--name", m, "--out", str(out / "judge" / m)]
                        + (["--resent"] if resent else []))  # fmt: skip
        if kind == "generator" and "lexical" in steps:
            cmds.append(["lexical", "--answers", path, *release, "--subset", subset, "--name", m,
                         "--out", str(out / "lexical" / m), "--workers", str(workers)])  # fmt: skip
    if "longitudinal" in steps and (outputs / "longitudinal" / "models.csv").is_file():
        cmds += longitudinal_commands(data, outputs, out)
    return cmds


def longitudinal_commands(data: Path, outputs: Path, out: Path) -> list[list[str]]:
    """The subset draw, then the judge score of every longitudinal run (offline from the judge cache)."""
    lo = outputs / "longitudinal"
    questions = str(data / "longitudinal" / "longitudinal_questions.parquet")
    cmds = [["longitudinal", "subset", "--data", str(data), "--out", str(out / "longitudinal" / "subset.csv")]]
    for run in pd.read_csv(lo / "models.csv")["run"]:
        cmds.append(["longitudinal", "judge", "score", "--questions", questions,
                     "--answers", str(lo / "answers" / f"{run}.parquet"), "--cache", str(lo / "judge_cache"),
                     "--name", run, "--out", str(out / "longitudinal" / run)])  # fmt: skip
    return cmds


def _run_one(argv: list[str]) -> str:
    name = argv[argv.index("--name") + 1] if "--name" in argv else argv[1]
    print(f"== {argv[0]} {name}", flush=True)
    cli(argv)
    return name


def run(
    data: Path,
    outputs: Path,
    out: Path,
    steps: list[str],
    labeler: str,
    resent: bool,
    workers: int,
    jobs: int = 1,
) -> None:
    cmds = commands(data, outputs, out, steps, labeler, resent, workers)
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(jobs) as pool:
            list(pool.map(_run_one, cmds))
    else:
        for argv in cmds:
            _run_one(argv)
    if "table" in steps:
        folders = sorted(str(p) for p in (out / "results").iterdir() if (p / "summary.csv").exists())
        cli(["table", "--results", *folders, "--out", str(out / "main_table.md")])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="the DeepECG-Bench dataset folder (PhysioNet package)")
    ap.add_argument("--outputs", required=True, type=Path, help="the baseline outputs folder (inference package)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma-separated subset of {', '.join(STEPS)}")
    ap.add_argument("--labeler", default=LABELER, help="report labeler (Hugging Face id or local folder)")
    ap.add_argument("--resent", action="store_true", help="judge: use the resent extractions of fallback texts")
    ap.add_argument("--workers", type=int, default=8, help="processes inside one lexical step")
    ap.add_argument("--jobs", type=int, default=1, help="scoring steps run at the same time")
    a = ap.parse_args()
    steps = a.steps.split(",")
    unknown = set(steps) - set(STEPS)
    if unknown:
        ap.error(f"unknown steps {sorted(unknown)}")
    run(a.data, a.outputs, a.out, steps, a.labeler, a.resent, a.workers, a.jobs)


if __name__ == "__main__":
    main()
