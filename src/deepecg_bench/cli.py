"""Command line of DeepECG-Bench.

Each command only parses arguments and calls one library function; the logic lives in the modules.

    deepecg-bench evaluate --release DIR --name MODEL [--answers A.parquet] [--predictions P.parquet] --out DIR
    deepecg-bench floors   --release DIR --out DIR
    deepecg-bench selftest --release DIR
    deepecg-bench table    --results DIR [DIR ...] [--out table.md]
    deepecg-bench compare  --a DIR --b DIR
    deepecg-bench validate [--predictions P] [--answers A] [--release DIR] [--set full|generative_1k]
    deepecg-bench spec     --release DIR --out spec.json [--question-set NAME=FILE]
    deepecg-bench qa regenerate --release DIR
    deepecg-bench qa build (--release DIR | --input TABLE) --out pairs.parquet [--seed N]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from . import __version__, report
from .evaluate import evaluate
from .floors import majority_answers, tabular_predictions
from .provenance import environment, file_record
from .release import load_release
from .selftest import selftest
from .tasks import load_tasks

__all__ = ["main", "selftest"]


def _read(path: str | None) -> pd.DataFrame | None:
    if path is None:
        return None
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def cmd_evaluate(args: argparse.Namespace) -> None:
    release, tasks = load_release(args.release), load_tasks(args.tasks)
    labeler = None
    if args.labeler and args.answers:
        from .labeler import BertLabeler

        labeler = BertLabeler(args.labeler, release.classes)
    ev = evaluate(
        release, tasks, _read(args.answers), _read(args.predictions), args.name, args.replicates, labeler=labeler
    )
    inputs = {"answers": file_record(args.answers), "predictions": file_record(args.predictions)}
    report.write(ev, args.out, release, tasks, {**inputs, "environment": environment()})
    print(report.markdown(ev.summary))


def cmd_floors(args: argparse.Namespace) -> None:
    release, tasks = load_release(args.release), load_tasks(args.tasks)
    for name, answers, predictions in (
        ("majority_answer", majority_answers(release, seed=tasks["seed"]), None),
        ("tabular", None, tabular_predictions(release, tasks, seed=tasks["seed"])),
    ):
        ev = evaluate(release, tasks, answers, predictions, name, args.replicates)
        report.write(ev, f"{args.out}/{name}", release, tasks, {"floor": name, "environment": environment()})
        submission = answers if answers is not None else predictions
        assert submission is not None
        submission.to_parquet(f"{args.out}/{name}/submission.parquet")
        print(f"\n## {name}\n{report.markdown(ev.summary)}")


def cmd_selftest(args: argparse.Namespace) -> None:
    failures = selftest(load_release(args.release), load_tasks(args.tasks), args.replicates)
    print("\n".join(failures) if failures else "selftest passed")
    sys.exit(1 if failures else 0)


def cmd_table(args: argparse.Namespace) -> None:
    from .table import load_results, main_table, to_markdown

    md = to_markdown(main_table(load_results(args.results)), args.footnotes)
    if args.out:
        Path(args.out).write_text(md + "\n")
    print(md)


def cmd_compare(args: argparse.Namespace) -> None:
    from .table import compare

    out = compare(args.a, args.b)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def cmd_validate(args: argparse.Namespace) -> None:
    from .spec import load_spec
    from .validate import has_errors, validate_answers, validate_predictions

    spec = load_spec(args.spec)
    release = load_release(args.release) if args.release else None
    problems = []
    predictions, answers = _read(args.predictions), _read(args.answers)
    if predictions is not None:
        problems += validate_predictions(predictions, spec, release)
    if answers is not None:
        problems += validate_answers(answers, spec, release, args.set)
    print("\n".join(map(str, problems)) if problems else "no problems found")
    sys.exit(1 if has_errors(problems) else 0)


def cmd_spec(args: argparse.Namespace) -> None:
    from .spec import build_spec

    sets: dict[str, list[str]] = {}
    for item in args.question_set or []:
        name, path = item.split("=", 1)
        table = _read(path)
        assert table is not None
        sets[name] = table["qa_id"].astype(str).tolist()
    Path(args.out).write_text(build_spec(args.release, sets, args.tasks).to_json())
    print(f"spec written to {args.out}")


def cmd_qa_regenerate(args: argparse.Namespace) -> None:
    from .qagen.release_io import generator_input, regenerate

    result = regenerate(generator_input(args.release), pd.read_parquet(Path(args.release) / "qa_pairs.parquet"))
    by_category = result.groupby("prompt_category").match.agg(identical="sum", questions="count")
    print(by_category.to_string())
    different = int((~result.match).sum())
    print(f"{len(result) - different:,} of {len(result):,} answers identical")
    if args.out:
        result[~result.match].to_csv(args.out, index=False)
    sys.exit(1 if different else 0)


def cmd_qa_build(args: argparse.Namespace) -> None:
    from .qagen.release_io import build_pairs, generator_input

    table = generator_input(args.release) if args.release else _read(args.input)
    assert table is not None
    pairs = pd.DataFrame(
        build_pairs(table, args.seed), columns=["ecg_id", "prompt", "prompt_category", "generated_answer"]
    )
    pairs.insert(0, "qa_id", [f"QA_{i:07d}" for i in range(1, len(pairs) + 1)])
    pairs.to_parquet(args.out, index=False)
    print(f"{len(pairs):,} question-answer pairs for {pairs.ecg_id.nunique():,} ECGs -> {args.out}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="deepecg-bench", description="Score, run and reproduce models on DeepECG-Bench.")
    ap.add_argument("--version", action="version", version=f"deepecg-bench {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("evaluate", help="score one model's answers and/or predictions")
    e.add_argument("--release", required=True)
    e.add_argument("--name", required=True)
    e.add_argument("--answers")
    e.add_argument("--predictions")
    e.add_argument("--out", required=True)
    e.add_argument("--replicates", type=int)
    e.add_argument("--labeler", help="directory of heartwise/Bert_diagnosis2classification_En_Fr (interpretation F1)")
    e.add_argument("--tasks", help="task file (default: the packaged one)")
    e.set_defaults(func=cmd_evaluate)

    f = sub.add_parser("floors", help="score the majority-answer and tabular floors")
    f.add_argument("--release", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--replicates", type=int)
    f.add_argument("--tasks")
    f.set_defaults(func=cmd_floors)

    t = sub.add_parser("selftest", help="check the scoring code on a release")
    t.add_argument("--release", required=True)
    t.add_argument("--replicates", type=int, default=50)
    t.add_argument("--tasks")
    t.set_defaults(func=cmd_selftest)

    tb = sub.add_parser("table", help="models x tasks table from result folders")
    tb.add_argument("--results", nargs="+", required=True)
    tb.add_argument("--out")
    tb.add_argument("--footnotes", nargs="*", default=[], help="extra lines under the table")
    tb.set_defaults(func=cmd_table)

    cp = sub.add_parser("compare", help="paired bootstrap differences between two result folders")
    cp.add_argument("--a", required=True)
    cp.add_argument("--b", required=True)
    cp.set_defaults(func=cmd_compare)

    v = sub.add_parser("validate", help="check a submission (no labels needed unless --release is given)")
    v.add_argument("--predictions")
    v.add_argument("--answers")
    v.add_argument("--release", help="a released folder: check exactly what scoring requires")
    v.add_argument("--set", default="full", help="question set the answers are meant for (full, generative_1k)")
    v.add_argument("--spec", help="spec file (default: the packaged one)")
    v.set_defaults(func=cmd_validate)

    sp = sub.add_parser("spec", help="write the label-free spec of a release folder")
    sp.add_argument("--release", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--question-set", action="append", help="NAME=FILE with a qa_id column (repeatable)")
    sp.add_argument("--tasks")
    sp.set_defaults(func=cmd_spec)

    qa = sub.add_parser("qa", help="question-answer generation").add_subparsers(dest="qa_cmd", required=True)
    rg = qa.add_parser("regenerate", help="answer the released questions again and compare")
    rg.add_argument("--release", required=True)
    rg.add_argument("--out", help="write the differing answers here (CSV)")
    rg.set_defaults(func=cmd_qa_regenerate)
    bd = qa.add_parser("build", help="build question-answer pairs for every ECG of a table")
    src = bd.add_mutually_exclusive_group(required=True)
    src.add_argument("--release", help="a released folder (questions seeded on ecg_id)")
    src.add_argument("--input", help="a table in the generator's column format (CSV or parquet)")
    bd.add_argument("--out", required=True)
    bd.add_argument("--seed", type=int, default=20261103)
    bd.set_defaults(func=cmd_qa_build)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
