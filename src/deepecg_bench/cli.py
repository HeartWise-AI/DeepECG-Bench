"""Command line of DeepECG-Bench.

Each command only parses arguments and calls one library function; the logic lives in the modules.

    deepecg-bench evaluate --release DIR --name MODEL [--answers A.parquet] [--predictions P.parquet] --out DIR
    deepecg-bench floors   --release DIR --out DIR
    deepecg-bench selftest --release DIR
    deepecg-bench table    --results DIR [DIR ...] [--out table.md]
    deepecg-bench compare  --a DIR --b DIR
    deepecg-bench run      --model package.module:Class --data DIR --out DIR [--shard k/n] [--ids FILE]
    deepecg-bench collect  --out DIR --data DIR [--heads heads.csv]
    deepecg-bench render   --data DIR --out DIR/pages [--workers N]
    deepecg-bench validate [--predictions P] [--answers A] [--release DIR] [--set full|generative_1k]
    deepecg-bench spec     --release DIR --out spec.json [--question-set NAME=FILE]
    deepecg-bench qa regenerate --release DIR
    deepecg-bench qa build (--release DIR | --input TABLE) --out pairs.parquet [--seed N]
    deepecg-bench judge score --answers A --release DIR --cache DIR [DIR ...] --out DIR [--subset ECGS] [--resent]
    deepecg-bench judge fill  --answers A --release DIR --cache DIR [DIR ...] --out DIR [--subset ECGS] (API key)
    deepecg-bench lexical --answers A --release DIR --out DIR [--subset ECGS] [--name NAME]
"""

from __future__ import annotations

import argparse
import json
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
    """A parquet or CSV table (CSV may be gzipped). CSV numbers are read exactly as written (round trip)."""
    if path is None:
        return None
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, float_precision="round_trip")


def _read_answers(path: str | None) -> pd.DataFrame | None:
    """An answers table: every column as text, no NA parsing (an answer "NA" stays "NA")."""
    if path is None or path.endswith(".parquet"):
        return _read(path)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def cmd_evaluate(args: argparse.Namespace) -> None:
    release, tasks = load_release(args.release), load_tasks(args.tasks)
    labeler = None
    if args.labeler and args.answers:
        from .labeler import BertLabeler

        labeler = BertLabeler(args.labeler, release.classes)
    ev = evaluate(
        release,
        tasks,
        _read_answers(args.answers),
        _read(args.predictions),
        args.name,
        args.replicates,
        labeler=labeler,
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
    predictions, answers = _read(args.predictions), _read_answers(args.answers)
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


def _id_list(path: str | None, column: str) -> list[str] | None:
    table = _read(path)
    return None if table is None else table[column].astype(str).tolist()


def cmd_run(args: argparse.Namespace) -> None:
    from .inputs import WFDBSource
    from .models import Classifier, load_model
    from .run import run_classifier, run_generator

    kwargs = dict(kv.split("=", 1) for kv in args.model_arg or [])
    model = load_model(args.model, **kwargs)
    source = WFDBSource(args.data, pages=args.pages)
    k, n = (int(x) for x in args.shard.split("/"))
    if isinstance(model, Classifier):
        done = run_classifier(model, source, args.out, ecg_ids=_id_list(args.ids, "ecg_id"), shard=(k, n))
    else:
        done = run_generator(model, source, args.out, qa_ids=_id_list(args.ids, "qa_id"), shard=(k, n))
    print(f"{done:,} items scored in this call -> {args.out} (shard {k}/{n})")


def cmd_collect(args: argparse.Namespace) -> None:
    from .inputs import WFDBSource
    from .run import RunStore, map_heads

    out = Path(args.out)
    first = next((out / "chunks").glob("chunk_*.parquet"), None)
    if first is None:
        raise SystemExit(f"no output chunks in {out / 'chunks'}")
    source = WFDBSource(args.data)
    if "qa_id" in pd.read_parquet(first).columns:
        expected = _id_list(args.ids, "qa_id") or [q.qa_id for q in source.questions()]
        rows = RunStore(out, "qa_id").collect(expected)
        rows[["qa_id", "answer_text"]].to_parquet(out / "answers.parquet", index=False)
        rows[["qa_id", "answer_raw", "extra"]].to_parquet(out / "answers_raw.parquet", index=False)
        print(f"{len(rows):,} answers -> {out / 'answers.parquet'}")
        return
    expected = _id_list(args.ids, "ecg_id") or list(source.ecg_ids())
    native = RunStore(out, "ecg_id").collect(expected)
    native.to_parquet(out / "native.parquet", index=False)
    outputs = [c for c in native.columns if c not in {"ecg_id", "error"}]
    head_map = _read(args.heads)
    if head_map is None:  # outputs are named as benchmark heads
        head_map = pd.DataFrame({"head": outputs, "outputs": outputs, "transform": "identity", "match": "exact"})
    predictions = map_heads(native, head_map)
    predictions.to_parquet(out / "predictions.parquet", index=False)
    print(f"{predictions['head'].nunique()} heads x {native.shape[0]:,} ECGs -> {out / 'predictions.parquet'}")


def cmd_render(args: argparse.Namespace) -> None:
    from .render import render_dataset

    n = render_dataset(args.data, args.out, _id_list(args.ids, "ecg_id"), args.workers)
    print(f"{n:,} ECG pages in {args.out}")


def _answers(path: str) -> pd.Series:
    """qa_id -> answer text; every text is kept as written (no NA parsing)."""
    table = _read_answers(path)
    assert table is not None
    answers: pd.Series = table.set_index("qa_id").answer_text.astype(str)
    return answers


def cmd_judge_score(args: argparse.Namespace) -> None:
    from .judge import JudgeCache, score_answers

    per, summary = score_answers(
        _answers(args.answers), args.release, JudgeCache.load(*args.cache), _id_list(args.subset, "ecg_id"),
        args.name, args.resent,
    )  # fmt: skip
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per.to_parquet(out / "judge_items.parquet", index=False)
    summary.to_csv(out / "judge_summary.csv", index=False)
    manifest = {
        "name": args.name,
        "answers": file_record(args.answers),
        "subset": file_record(args.subset),
        "cache": [Path(c).name for c in args.cache],
        "resent_extractions": args.resent,
        "judge_code": "HeartWise-AI/ECG_LLM_Judge@eeca37c (vendored)",
        "environment": environment(),
    }
    (out / "judge_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(summary[["category", "n", "mean_score", "ci_low", "ci_high"]].round(4).to_string(index=False))


def cmd_judge_fill(args: argparse.Namespace) -> None:
    from .judge import JudgeCache, fill
    from .judge.engine import FireworksProvider

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    provider = FireworksProvider(args.judge_model)
    cache = JudgeCache.load(*args.cache, out)
    texts, reads, errors = fill(
        _answers(args.answers), args.release, cache, out, provider, _id_list(args.subset, "ecg_id"), args.workers
    )
    print(f"{texts:,} texts extracted, {reads:,} readings made ({errors:,} with an error) by {provider.model} -> {out}")


def cmd_lexical(args: argparse.Namespace) -> None:
    from .lexical import ALL, METRICS, score_answers, summarise

    per = score_answers(_answers(args.answers), args.release, _id_list(args.subset, "ecg_id"), args.workers)
    summary = summarise(per, args.release, args.name)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per.to_parquet(out / "lexical_items.parquet", index=False)
    summary.to_csv(out / "lexical_summary.csv", index=False)
    manifest = {"name": args.name, "answers": file_record(args.answers), "subset": file_record(args.subset),
                "environment": environment()}  # fmt: skip
    (out / "lexical_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(summary[summary.category == ALL][["questions", *METRICS]].round(4).to_string(index=False))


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

    r = sub.add_parser("run", help="run a model over the dataset (resumable; shard with --shard k/n)")
    r.add_argument("--model", required=True, help="package.module:Class implementing Classifier or Generator")
    r.add_argument("--model-arg", action="append", help="KEY=VALUE passed to the model class (repeatable)")
    r.add_argument("--data", required=True, help="dataset folder in the PhysioNet layout")
    r.add_argument("--pages", help="folder of ECG page images (default: <data>/pages)")
    r.add_argument("--out", required=True)
    r.add_argument("--shard", default="0/1", help="k/n: this process takes identifiers k, k+n, k+2n, ...")
    r.add_argument("--ids", help="table with an ecg_id (classifier) or qa_id (generator) column: run on these only")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("collect", help="build the submission file from a run's output chunks")
    c.add_argument("--out", required=True, help="the --out folder of the run")
    c.add_argument("--data", required=True)
    c.add_argument("--ids", help="the --ids table of the run, if one was used")
    c.add_argument("--heads", help="heads.csv mapping native outputs to benchmark heads (classifiers)")
    c.set_defaults(func=cmd_collect)

    rd = sub.add_parser("render", help="draw ECG page images from the WFDB records (needs the [render] extra)")
    rd.add_argument("--data", required=True)
    rd.add_argument("--out", required=True, help="output folder (use <data>/pages to make run --data find them)")
    rd.add_argument("--ids", help="table with an ecg_id column: draw these only")
    rd.add_argument("--workers", type=int, default=1)
    rd.set_defaults(func=cmd_render)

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

    jd = sub.add_parser("judge", help="judge-based scoring of answers (needs the [judge] extra)")
    jsub = jd.add_subparsers(dest="judge_cmd", required=True)
    for name, func, text in (
        ("score", cmd_judge_score, "score answers offline from judge cache folders"),
        ("fill", cmd_judge_fill, "call the judge's model for what the cache lacks (FIREWORKS_API_KEY)"),
    ):
        j = jsub.add_parser(name, help=text)
        j.add_argument("--answers", required=True, help="qa_id, answer_text (parquet or CSV)")
        j.add_argument("--release", required=True)
        j.add_argument("--cache", nargs="+", default=[], help="judge cache folders, e.g. <data>/results/judge")
        j.add_argument("--subset", help="table with an ecg_id column: judge the questions of these ECGs only")
        j.add_argument("--out", required=True, help="score: result folder; fill: folder for the new cache files")
        if name == "score":
            j.add_argument("--name", default="model")
            j.add_argument("--resent", action="store_true", help="use the resent extractions of fallback texts")
        else:
            j.add_argument("--workers", type=int, default=8)
            j.add_argument("--judge-model", help="default: JUDGE_MODEL, else the model of the published results")
        j.set_defaults(func=func)

    lx = sub.add_parser("lexical", help="ROUGE, BLEU-4 and METEOR of answers (needs the [lexical] extra and NLTK data)")
    lx.add_argument("--answers", required=True, help="qa_id, answer_text (parquet or CSV)")
    lx.add_argument("--release", required=True)
    lx.add_argument("--subset", help="table with an ecg_id column: these ECGs' questions only")
    lx.add_argument("--out", required=True)
    lx.add_argument("--name", default="model")
    lx.add_argument("--workers", type=int, default=8)
    lx.set_defaults(func=cmd_lexical)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
