"""Command line of DeepECG-Bench.

Each command only parses arguments and calls one library function; the logic lives in the modules.

    deepecg-bench evaluate --release DIR --name MODEL [--answers A.parquet] [--predictions P.parquet] --out DIR
    deepecg-bench floors   --release DIR --out DIR
    deepecg-bench selftest --release DIR
    deepecg-bench table    --results DIR [DIR ...] [--out table.md]
    deepecg-bench compare  --a DIR --b DIR
    deepecg-bench run      --model package.module:Class --data DIR --out DIR [--shard k/n] [--ids FILE | --set NAME]
    deepecg-bench collect  --out DIR --data DIR [--heads heads.csv] [--ids FILE | --set NAME]
    deepecg-bench render   --data DIR --out DIR/pages [--workers N] [--ids FILE | --set NAME]
    deepecg-bench validate [--predictions P] [--answers A] [--release DIR] [--set full|generative_1k]
    deepecg-bench spec     --release DIR --out spec.json [--question-set NAME=FILE]
    deepecg-bench qa regenerate --release DIR
    deepecg-bench qa build (--release DIR | --input TABLE) --out pairs.parquet [--seed N]
    deepecg-bench judge score --answers A --release DIR --cache DIR [DIR ...] --out DIR [--subset ECGS] [--resent]
    deepecg-bench judge fill  --answers A --release DIR --cache DIR [DIR ...] --out DIR [--subset ECGS] (API key)
    deepecg-bench lexical --answers A --release DIR --out DIR [--subset ECGS] [--name NAME]

For coding agents (and people): every command below, and validate / run / collect / evaluate, prints one JSON object
with --json; the exit code is 1 when a check fails.

    deepecg-bench doctor   [--data DIR] [--full]
    deepecg-bench new-model --kind classifier|generator --name NAME [--dir DIR]
    deepecg-bench heads
    deepecg-bench dry-run  --model package.module:Class [--heads heads.csv] [--questions-per-type N] [--keep DIR]
    deepecg-bench card     --results DIR [--run DIR] [--judge DIR] [--lexical DIR] --out DIR
    deepecg-bench skill install (--agent claude|copilot|gemini|agents [--user] | --to DIR)
    deepecg-bench skill path

Longitudinal questions (several ECGs of one patient; proposed add-on):

    deepecg-bench longitudinal pages --questions Q.parquet --data DIR --out IMAGES --run-file RUN.parquet [--ids FILE]
    deepecg-bench run --model M --data DIR --questions RUN.parquet --images IMAGES --out DIR
    deepecg-bench longitudinal score --questions Q.parquet (--answers A | --floor) --name NAME --out DIR
    deepecg-bench longitudinal judge estimate|fill|score --questions Q.parquet --answers A --cache DIR [--name --out]
    deepecg-bench longitudinal subset --data DIR --out SUBSET.csv   (the article's 660-item subset, drawn again)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from . import __version__, report
from .evaluate import evaluate
from .floors import majority_answers, tabular_predictions
from .provenance import environment, file_record
from .release import load_release
from .selftest import selftest
from .tasks import load_tasks

if TYPE_CHECKING:
    from .inputs import InputSource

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


def _emit(args: argparse.Namespace, report: Any) -> None:
    """Print an agent-facing report (text, or JSON with --json); exit with 1 when a check failed."""
    from .checks import EXIT_FAILED

    print(report.to_json() if args.json else report.to_text())
    if not report.ok:
        sys.exit(EXIT_FAILED)


def _json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=1, default=str))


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
    if args.json:
        rows = ev.summary.to_dict(orient="records")
        _json({"command": "evaluate", "ok": True, "model": args.name, "out": args.out, "summary": rows})
        return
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
    if args.json:
        listed = [{"level": p.level, "where": p.where, "message": p.message} for p in problems]
        _json({"command": "validate", "ok": not has_errors(problems), "problems": listed})
    else:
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


def _subset_record(value: str | None) -> dict[str, str] | None:
    """The manifest record of ``--subset``: a subset name with the SHA-256 of its packaged list, or the file's record."""
    from .subsets import LISTS, subset_names

    if value in subset_names():
        return {"subset": value, **(file_record(LISTS / f"{value}.csv") or {})}
    return file_record(value)


def _ecgs(value: str | None) -> list[str] | None:
    """``--subset``: a subset name (for example generative_1k) or a table with an ecg_id column."""
    from .subsets import ecg_list

    return ecg_list(value)


def _subset_ecgs(name: str | None) -> list[str] | None:
    """The ECGs of a named subset (``--set``), or None."""
    if name is None:
        return None
    from .subsets import load_subset

    return load_subset(name)["ecg_id"].tolist()


def _subset_questions(source: InputSource, ecgs: list[str] | None) -> list[str] | None:
    """The question ids of the dataset's questions about ``ecgs`` (None: no subset)."""
    if ecgs is None:
        return None
    wanted = set(ecgs)
    return [q.qa_id for q in source.questions() if q.ecg_id in wanted]


def cmd_run(args: argparse.Namespace) -> None:
    from .inputs import WFDBSource
    from .models import Classifier, load_model
    from .run import run_classifier, run_generator

    kwargs = dict(kv.split("=", 1) for kv in args.model_arg or [])
    model = load_model(args.model, **kwargs)
    source = WFDBSource(args.data, pages=args.pages, questions=args.questions, images=args.images)
    k, n = (int(x) for x in args.shard.split("/"))
    subset = _subset_ecgs(args.set)
    if isinstance(model, Classifier):
        ecg_ids = subset if subset is not None else _id_list(args.ids, "ecg_id")
        done = run_classifier(model, source, args.out, ecg_ids=ecg_ids, shard=(k, n))
    else:
        qa_ids = _subset_questions(source, subset) if subset is not None else _id_list(args.ids, "qa_id")
        done = run_generator(model, source, args.out, qa_ids=qa_ids, shard=(k, n))
    if args.json:
        _json({"command": "run", "ok": True, "items_this_call": done, "out": args.out, "shard": f"{k}/{n}"})
        return
    print(f"{done:,} items scored in this call -> {args.out} (shard {k}/{n})")


def cmd_collect(args: argparse.Namespace) -> None:
    from .inputs import WFDBSource
    from .run import RunStore, map_heads

    out = Path(args.out)
    first = next((out / "chunks").glob("chunk_*.parquet"), None)
    if first is None:
        raise SystemExit(f"no output chunks in {out / 'chunks'}")
    source = WFDBSource(args.data, questions=args.questions)
    subset = _subset_ecgs(args.set)
    if "qa_id" in pd.read_parquet(first).columns:
        expected = (
            _subset_questions(source, subset) or _id_list(args.ids, "qa_id") or [q.qa_id for q in source.questions()]
        )
        rows = RunStore(out, "qa_id").collect(expected)
        rows[["qa_id", "answer_text"]].to_parquet(out / "answers.parquet", index=False)
        rows[["qa_id", "answer_raw", "extra"]].to_parquet(out / "answers_raw.parquet", index=False)
        if args.json:
            _json({"command": "collect", "ok": True, "answers": len(rows), "file": str(out / "answers.parquet")})
            return
        print(f"{len(rows):,} answers -> {out / 'answers.parquet'}")
        return
    expected = subset or _id_list(args.ids, "ecg_id") or list(source.ecg_ids())
    native = RunStore(out, "ecg_id").collect(expected)
    native.to_parquet(out / "native.parquet", index=False)
    outputs = [c for c in native.columns if c not in {"ecg_id", "error"}]
    head_map = _read(args.heads)
    if head_map is None:  # outputs are named as benchmark heads
        head_map = pd.DataFrame({"head": outputs, "outputs": outputs, "transform": "identity", "match": "exact"})
    predictions = map_heads(native, head_map)
    predictions.to_parquet(out / "predictions.parquet", index=False)
    if args.json:
        heads, ecgs, file = predictions["head"].nunique(), native.shape[0], str(out / "predictions.parquet")
        _json({"command": "collect", "ok": True, "heads": heads, "ecgs": ecgs, "file": file})
        return
    print(f"{predictions['head'].nunique()} heads x {native.shape[0]:,} ECGs -> {out / 'predictions.parquet'}")


def cmd_render(args: argparse.Namespace) -> None:
    from .render import render_dataset

    ecg_ids = _subset_ecgs(args.set) or _id_list(args.ids, "ecg_id")
    n = render_dataset(args.data, args.out, ecg_ids, args.workers)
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
        _answers(args.answers), args.release, JudgeCache.load(*args.cache), _ecgs(args.subset),
        args.name, args.resent,
    )  # fmt: skip
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per.to_parquet(out / "judge_items.parquet", index=False)
    summary.to_csv(out / "judge_summary.csv", index=False)
    manifest = {
        "name": args.name,
        "answers": file_record(args.answers),
        "subset": _subset_record(args.subset),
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
        _answers(args.answers), args.release, cache, out, provider, _ecgs(args.subset), args.workers
    )
    print(f"{texts:,} texts extracted, {reads:,} readings made ({errors:,} with an error) by {provider.model} -> {out}")


def cmd_lexical(args: argparse.Namespace) -> None:
    from .lexical import ALL, METRICS, score_answers, summarise

    per = score_answers(_answers(args.answers), args.release, _ecgs(args.subset), args.workers)
    summary = summarise(per, args.release, args.name)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per.to_parquet(out / "lexical_items.parquet", index=False)
    summary.to_csv(out / "lexical_summary.csv", index=False)
    manifest = {"name": args.name, "answers": file_record(args.answers), "subset": _subset_record(args.subset),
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


def cmd_doctor(args: argparse.Namespace) -> None:
    from .doctor import doctor

    _emit(args, doctor(args.data, args.full))


def cmd_dry_run(args: argparse.Namespace) -> None:
    from .dryrun import dry_run

    kwargs = dict(kv.split("=", 1) for kv in args.model_arg or [])
    _emit(args, dry_run(args.model, kwargs, args.heads, args.questions_per_type, args.keep))


def cmd_new_model(args: argparse.Namespace) -> None:
    from .scaffold import new_model

    _emit(args, new_model(args.kind, args.name, args.dir, args.force))


def cmd_heads(args: argparse.Namespace) -> None:
    from .scaffold import heads, heads_text

    report = heads()
    print(report.to_json() if args.json else heads_text(report))


def cmd_card(args: argparse.Namespace) -> None:
    from .card import make_card

    _emit(args, make_card(args.results, args.out, args.run, args.judge, args.lexical, args.force))


def cmd_skill_install(args: argparse.Namespace) -> None:
    from .scaffold import install_skill

    _emit(args, install_skill(args.agent, args.user, args.to, args.force))


def cmd_skill_path(args: argparse.Namespace) -> None:
    from .scaffold import skill_source

    print(skill_source() / "SKILL.md")


def cmd_longitudinal_pages(args: argparse.Namespace) -> None:
    from .longitudinal_pages import write_images

    questions = pd.read_parquet(args.questions)
    if args.ids:
        keep = set(pd.read_csv(args.ids, dtype=str)["qa_id"])
        questions = questions[questions["qa_id"].isin(keep)]
    run_file = write_images(questions, args.data, args.out)
    Path(args.run_file).parent.mkdir(parents=True, exist_ok=True)
    run_file.to_parquet(args.run_file, index=False)
    images = run_file["images"].map(json.loads).explode().nunique()
    payload = {
        "command": "longitudinal pages",
        "ok": True,
        "questions": len(run_file),
        "distinct_images": int(images),
        "run_file": args.run_file,
        "images": args.out,
    }
    if args.json:
        _json(payload)
    else:
        print(f"{len(run_file):,} questions, {images:,} distinct images in {args.out}; run file {args.run_file}")


def _judge_answers(path: str) -> pd.DataFrame:
    """qa_id, answer_text and, if present, question (the exact text the model received); texts kept as written."""
    table = _read_answers(path)
    assert table is not None
    cols = ["qa_id", "answer_text"] + (["question"] if "question" in table.columns else [])
    out: pd.DataFrame = table[cols].astype({"answer_text": str})  # typed: newer pandas-stubs give Any
    return out


def _say(payload: dict[str, Any], as_json: bool, text: str) -> None:
    if as_json:
        _json({"ok": True, **payload})
    else:
        print(text)


def cmd_longitudinal_subset(args: argparse.Namespace) -> None:
    from .longitudinal_subset import draw_subset

    data = Path(args.data)
    questions = pd.read_parquet(args.questions or data / "longitudinal" / "longitudinal_questions.parquet")
    metadata = pd.read_csv(data / "metadata.csv", usecols=["ecg_id", "ecg_type"])
    subset = draw_subset(questions, metadata)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(args.out, index=False)
    released = data / "longitudinal" / "longitudinal_subset.csv"
    same = bool(released.is_file() and pd.read_csv(released).equals(pd.read_csv(args.out)))
    counts = {str(k): int(v) for k, v in subset["question_type"].value_counts().items()}
    _say(
        {
            "command": "longitudinal subset",
            "items": len(subset),
            "by_type": counts,
            "out": args.out,
            "equals_released_subset": same,
        },
        args.json,
        f"{len(subset)} items {counts} -> {args.out}; equal to the released longitudinal_subset.csv: {same}",
    )


def cmd_longitudinal_judge(args: argparse.Namespace) -> None:
    from .judge.cache import JudgeCache
    from .judge.longitudinal import fill, readers_needed, score, sequence_by_n, summarise

    questions = pd.read_parquet(args.questions)
    answers = _judge_answers(args.answers)
    if args.action == "fill":
        Path(args.cache[-1]).mkdir(parents=True, exist_ok=True)
    cache = JudgeCache.load(*args.cache)
    if args.action == "estimate":
        need = readers_needed(questions, answers)
        _say(
            {"command": "longitudinal judge estimate", "distinct_readings": {k: int(v) for k, v in need.items()}},
            args.json,
            f"distinct readings needed: {dict(need)}",
        )
        return
    if args.action == "fill":
        from .judge.engine import FireworksProvider

        made, texts, errors = fill(questions, answers, cache, args.cache[-1], FireworksProvider(), args.workers)
        _say(
            {"command": "longitudinal judge fill", "readings": made, "texts": texts, "errors": errors},
            args.json,
            f"readings made {made:,}, texts extracted {texts:,}, calls with an error {errors:,}",
        )
        return
    if not args.out or not args.name:
        raise SystemExit("score needs --out and --name")
    items = score(questions, answers, cache)
    summary, diffs = summarise(items, args.name, args.replicates)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items.drop(columns=["patient_id"]).to_parquet(out / "judge_items.parquet", index=False)
    summary.to_csv(out / "judge_summary.csv", index=False)
    diffs.to_csv(out / "judge_contrasts.csv", index=False)
    seq, seq_diffs = sequence_by_n(items, questions, args.name, args.replicates)
    if len(seq):
        seq.to_csv(out / "judge_sequence_by_n.csv", index=False)
        seq_diffs.to_csv(out / "judge_sequence_by_n_contrasts.csv", index=False)
    manifest = {
        "name": args.name,
        "questions": file_record(args.questions),
        "answers": file_record(args.answers),
        "cache": [str(c) for c in args.cache],
        "items": len(items),
        "invalid_readings": int(items.invalid.sum()),
    }
    (out / "judge_manifest.json").write_text(json.dumps(manifest, indent=2))
    _say(
        {"command": "longitudinal judge score", **manifest, "out": str(out)},
        args.json,
        f"scored {len(items):,} answers -> {out}",
    )


def cmd_longitudinal_score(args: argparse.Namespace) -> None:
    from .longitudinal_score import floor_answers, score_items, summarise

    questions = pd.read_parquet(args.questions)
    if args.floor:
        answers = floor_answers(questions)
    else:
        answers = _answers(args.answers)
        questions = questions[questions["qa_id"].isin(set(answers.index))]
    items = score_items(questions, answers)
    summary, diffs = summarise(items, args.name, args.replicates)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items.drop(columns=["patient_id"]).to_parquet(out / "longitudinal_items.parquet", index=False)
    summary.to_csv(out / "longitudinal_summary.csv", index=False)
    diffs.to_csv(out / "longitudinal_contrasts.csv", index=False)
    manifest = {
        "name": args.name,
        "questions": file_record(args.questions),
        "answers": None if args.floor else file_record(args.answers),
        "environment": environment(),
    }
    (out / "longitudinal_manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.json:
        _json(
            {
                "command": "longitudinal score",
                "ok": True,
                "name": args.name,
                "items": len(items),
                "summary": summary.to_dict(orient="records"),
            }
        )
        return
    cols = ["question_type", "metric", "condition", "layout", "n", "estimate", "ci_low", "ci_high", "parsed"]
    print(summary[cols].round(3).to_string(index=False))


def _add_json(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="print one JSON object (for coding agents)")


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
    _add_json(e)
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
    r.add_argument("--questions", help="another questions file, e.g. the run file of `longitudinal pages`")
    r.add_argument("--images", help="folder of the questions' prepared images (the --out of `longitudinal pages`)")
    r.add_argument("--out", required=True)
    r.add_argument("--shard", default="0/1", help="k/n: this process takes identifiers k, k+n, k+2n, ...")
    r.add_argument("--ids", help="table with an ecg_id (classifier) or qa_id (generator) column: run on these only")
    r.add_argument(
        "--set", help="named ECG subset: run on these ECGs (generators: on all their questions); e.g. generative_1k"
    )
    _add_json(r)
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("collect", help="build the submission file from a run's output chunks")
    c.add_argument("--out", required=True, help="the --out folder of the run")
    c.add_argument("--data", required=True)
    c.add_argument("--ids", help="the --ids table of the run, if one was used")
    c.add_argument("--set", help="the --set of the run, if one was used")
    c.add_argument("--questions", help="the --questions file of the run, if one was used")
    c.add_argument("--heads", help="heads.csv mapping native outputs to benchmark heads (classifiers)")
    _add_json(c)
    c.set_defaults(func=cmd_collect)

    rd = sub.add_parser("render", help="draw ECG page images from the WFDB records (needs the [render] extra)")
    rd.add_argument("--data", required=True)
    rd.add_argument("--out", required=True, help="output folder (use <data>/pages to make run --data find them)")
    rd.add_argument("--ids", help="table with an ecg_id column: draw these only")
    rd.add_argument("--set", help="named ECG subset: draw its pages only (e.g. generative_1k)")
    rd.add_argument("--workers", type=int, default=1)
    rd.set_defaults(func=cmd_render)

    v = sub.add_parser("validate", help="check a submission (no labels needed unless --release is given)")
    v.add_argument("--predictions")
    v.add_argument("--answers")
    v.add_argument("--release", help="a released folder: check exactly what scoring requires")
    v.add_argument("--set", default="full", help="question set the answers are meant for (full, generative_1k)")
    v.add_argument("--spec", help="spec file (default: the packaged one)")
    _add_json(v)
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
        j.add_argument("--cache", nargs="+", default=[], help="judge cache folders")
        j.add_argument(
            "--subset",
            help="subset name (e.g. generative_1k) or table with an ecg_id column: these ECGs' questions only",
        )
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
    lx.add_argument(
        "--subset", help="subset name (e.g. generative_1k) or table with an ecg_id column: these ECGs' questions only"
    )
    lx.add_argument("--out", required=True)
    lx.add_argument("--name", default="model")
    lx.add_argument("--workers", type=int, default=8)
    lx.set_defaults(func=cmd_lexical)

    dc = sub.add_parser("doctor", help="check the installation and a dataset folder, and say what to do next")
    dc.add_argument("--data", help="the DeepECG-Bench folder (PhysioNet layout)")
    dc.add_argument("--full", action="store_true", help="verify every file against SHA256SUMS.txt (reads 1.6 GB)")
    _add_json(dc)
    dc.set_defaults(func=cmd_doctor)

    dr = sub.add_parser("dry-run", help="try a model wrapper on synthetic data (no restricted data needed)")
    dr.add_argument("--model", required=True, help="package.module:Class implementing Classifier or Generator")
    dr.add_argument("--model-arg", action="append", help="KEY=VALUE passed to the model class (repeatable)")
    dr.add_argument("--heads", help="heads.csv mapping the classifier's outputs to benchmark heads")
    dr.add_argument("--questions-per-type", type=int, default=1, help="generators: questions asked per question type")
    dr.add_argument("--keep", help="keep the synthetic folder and the run here (no patient data)")
    _add_json(dr)
    dr.set_defaults(func=cmd_dry_run)

    nm = sub.add_parser("new-model", help="write a model wrapper to fill in (NAME.py)")
    nm.add_argument("--kind", required=True, choices=["classifier", "generator"])
    nm.add_argument("--name", required=True, help="model name; also the module name (lower case, digits, _)")
    nm.add_argument("--dir", default=".", help="folder for NAME.py (default: the current folder)")
    nm.add_argument("--force", action="store_true", help="replace an existing NAME.py")
    _add_json(nm)
    nm.set_defaults(func=cmd_new_model)

    hd = sub.add_parser("heads", help="list the prediction heads a classifier can submit")
    _add_json(hd)
    hd.set_defaults(func=cmd_heads)

    cd = sub.add_parser("card", help="write the leaderboard folder of a scored model (aggregates only)")
    cd.add_argument("--results", required=True, help="the --out folder of evaluate")
    cd.add_argument("--run", action="append", help="the --out folder of run (repeatable): adds the model card")
    cd.add_argument("--judge", help="the --out folder of judge score")
    cd.add_argument("--lexical", help="the --out folder of lexical")
    cd.add_argument("--out", required=True, help="the leaderboard folder to write")
    cd.add_argument("--force", action="store_true", help="replace the files of an existing entry")
    _add_json(cd)
    cd.set_defaults(func=cmd_card)

    sk = sub.add_parser("skill", help="the agent skill (Agent Skills format)").add_subparsers(
        dest="skill_cmd", required=True
    )
    si = sk.add_parser("install", help="copy the skill to the skill folder of a coding agent")
    si.add_argument("--agent", choices=["claude", "copilot", "gemini", "agents"], help="agent whose folder to use")
    si.add_argument("--user", action="store_true", help="the agent's user folder (all projects), not the project's")
    si.add_argument("--to", help="any skill folder (the skill goes to TO/deepecg-bench)")
    si.add_argument("--force", action="store_true", help="replace an installed copy")
    _add_json(si)
    si.set_defaults(func=cmd_skill_install)
    sp = sk.add_parser("path", help="print the path of the packaged SKILL.md")
    sp.set_defaults(func=cmd_skill_path)

    lg = sub.add_parser("longitudinal", help="questions about several ECGs of one patient (proposed add-on)")
    lsub = lg.add_subparsers(dest="longitudinal_cmd", required=True)
    lp = lsub.add_parser("pages", help="stamped images of longitudinal questions, and the run file (needs [render])")
    lp.add_argument(
        "--questions", required=True, help="longitudinal questions (python -m deepecg_bench.qagen.longitudinal)"
    )
    lp.add_argument("--data", required=True, help="the dataset folder (record_list.csv and pages/)")
    lp.add_argument("--out", required=True, help="folder for the images")
    lp.add_argument("--run-file", required=True, help="parquet to write the run file to (only what models may see)")
    lp.add_argument("--ids", help="table with a qa_id column: these questions only")
    _add_json(lp)
    lp.set_defaults(func=cmd_longitudinal_pages)
    ls = lsub.add_parser("score", help="rule-based scoring (quick check; reported results use `longitudinal judge`)")
    ls.add_argument("--questions", required=True, help="the longitudinal questions file (with references)")
    ls.add_argument("--answers", help="qa_id, answer_text (parquet or CSV)")
    ls.add_argument("--floor", action="store_true", help="score the constant answers instead of --answers")
    ls.add_argument("--name", default="model")
    ls.add_argument("--out", required=True)
    ls.add_argument("--replicates", type=int)
    _add_json(ls)
    ls.set_defaults(func=cmd_longitudinal_score)
    lj = lsub.add_parser("judge", help="LLM judge of longitudinal answers (fill needs FIREWORKS_API_KEY)")
    lj.add_argument("action", choices=["estimate", "fill", "score"], help="estimate calls, call the judge, or score")
    lj.add_argument("--questions", required=True, help="the longitudinal questions file (with references)")
    lj.add_argument("--answers", required=True, help="qa_id, answer_text[, question] (parquet or CSV)")
    lj.add_argument("--cache", action="append", required=True, help="judge cache folder(s); fill appends to the last")
    lj.add_argument("--name", help="model name (score)")
    lj.add_argument("--out", help="output folder (score)")
    lj.add_argument("--workers", type=int, default=8)
    lj.add_argument("--replicates", type=int)
    lj.add_argument("--json", action="store_true", help="print one JSON object (for coding agents)")
    lj.set_defaults(func=cmd_longitudinal_judge)
    lsb = lsub.add_parser("subset", help="draw the 660-item evaluation subset again from the released files")
    lsb.add_argument("--data", required=True, help="the dataset folder (metadata.csv and longitudinal/)")
    lsb.add_argument("--questions", help="another questions file (default: the release's longitudinal questions)")
    lsb.add_argument("--out", required=True, help="CSV to write: item_id, question_type, stratum")
    _add_json(lsb)
    lsb.set_defaults(func=cmd_longitudinal_subset)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
