"""deepecg-bench command line.

  deepecg-bench evaluate --release DIR --name MODEL [--answers A.parquet] [--predictions P.parquet]
                         [--labeler BERT_DIR] --out DIR
  deepecg-bench floors   --release DIR --out DIR
  deepecg-bench selftest --release DIR
  deepecg-bench table    --results DIR [DIR ...] [--out table.md]
  deepecg-bench compare  --a DIR --b DIR
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from . import report
from .evaluate import evaluate
from .floors import majority_answers, tabular_predictions
from .release import load_release
from .tasks import load_tasks


def _read(path):
    return None if path is None else (pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path))


def cmd_evaluate(args):
    release, tasks = load_release(args.release), load_tasks(args.tasks)
    labeler = None
    if args.labeler and args.answers:
        from .labeler import BertLabeler
        labeler = BertLabeler(args.labeler, release.classes)
    ev = evaluate(release, tasks, _read(args.answers), _read(args.predictions), args.name, args.replicates,
                  labeler=labeler)
    report.write(ev, args.out, release, tasks, {"answers": args.answers, "predictions": args.predictions})
    print(report.markdown(ev.summary))


def cmd_floors(args):
    release, tasks = load_release(args.release), load_tasks(args.tasks)
    for name, answers, predictions in (("majority_answer", majority_answers(release, seed=tasks["seed"]), None),
                                       ("tabular", None, tabular_predictions(release, tasks, seed=tasks["seed"]))):
        ev = evaluate(release, tasks, answers, predictions, name, args.replicates)
        report.write(ev, f"{args.out}/{name}", release, tasks, {"floor": name})
        (answers if answers is not None else predictions).to_parquet(f"{args.out}/{name}/submission.parquet")
        print(f"\n## {name}\n{report.markdown(ev.summary)}")


def selftest(release, tasks, replicates=50) -> list:
    """The ground truth submitted as a model must score perfectly; shuffled labels must score at chance."""
    failures = []
    answers = release.qa.reset_index()[["qa_id", "generated_answer"]].rename(columns={"generated_answer": "answer_text"})
    preds = [pd.DataFrame({"ecg_id": release.labels.index, "head": f"dx:{c}", "value": release.labels[c].to_numpy()})
             for c in release.classes]
    for spec in tasks["biomarkers"].values():
        y = release.labels[spec["label"]].dropna()
        value = -y if "threshold_le" in spec else y
        preds.append(pd.DataFrame({"ecg_id": y.index, "head": spec["head"], "value": value.to_numpy()}))
    ef = release.labels[tasks["lvef_regression"]["label"]].dropna()
    preds.append(pd.DataFrame({"ecg_id": ef.index, "head": tasks["lvef_regression"]["head"], "value": ef.to_numpy()}))
    ev = evaluate(release, tasks, answers, pd.concat(preds), "ground_truth", replicates)
    s = ev.summary
    expected_one = s[s.metric.isin(["item_score", "parsed", "micro_f1", "auroc", "auprc", "auroc_text",
                                    "macro_auroc", "macro_auprc", "macro_item_score", "full_ok", "gate_ok",
                                    "segment_ok", "completeness_ok", "hr_ok", "class_ok", "sensitivity",
                                    "specificity"])]
    for row in expected_one.itertuples():
        if not np.isclose(row.estimate, 1.0):
            failures.append(f"{row.track}/{row.task}/{row.metric} = {row.estimate:.4f} (expected 1)")
    for row in s[s.metric.isin(["mae", "mae_parsed"])].itertuples():
        if row.estimate > 0.5:
            failures.append(f"{row.track}/{row.task}/{row.metric} = {row.estimate:.3f} (expected ~0)")
    rng = np.random.default_rng(0)
    shuffled = pd.concat(preds)
    shuffled["value"] = shuffled.groupby("head")["value"].transform(lambda v: rng.permutation(v.to_numpy()))
    chance = evaluate(release, tasks, None, shuffled, "shuffled", replicates).summary
    for row in chance[chance.metric.isin(["auroc", "macro_auroc"])].itertuples():
        if abs(row.estimate - 0.5) > 0.05:
            failures.append(f"shuffled {row.task}/{row.metric} = {row.estimate:.3f} (expected ~0.5)")
    again = evaluate(release, tasks, answers.head(2000), None, "ground_truth", replicates).summary
    first = evaluate(release, tasks, answers.head(2000), None, "ground_truth", replicates).summary
    if not again.equals(first):
        failures.append("two runs with the same seed differ")
    return failures


def cmd_selftest(args):
    failures = selftest(load_release(args.release), load_tasks(args.tasks), args.replicates)
    print("\n".join(failures) if failures else "selftest passed")
    sys.exit(1 if failures else 0)


def cmd_table(args):
    from .table import load_results, main_table, to_markdown
    md = to_markdown(main_table(load_results(args.results)), args.footnotes)
    if args.out:
        with open(args.out, "w") as f:
            f.write(md + "\n")
    print(md)


def cmd_compare(args):
    from .table import compare
    out = compare(args.a, args.b)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="deepecg-bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tb = sub.add_parser("table")
    tb.add_argument("--results", nargs="+", required=True)
    tb.add_argument("--out")
    tb.add_argument("--footnotes", nargs="*", default=[], help="extra lines under the table")
    tb.set_defaults(func=cmd_table)
    cp = sub.add_parser("compare")
    cp.add_argument("--a", required=True)
    cp.add_argument("--b", required=True)
    cp.set_defaults(func=cmd_compare)
    e = sub.add_parser("evaluate")
    e.add_argument("--release", required=True)
    e.add_argument("--name", required=True)
    e.add_argument("--answers")
    e.add_argument("--predictions")
    e.add_argument("--out", required=True)
    e.add_argument("--replicates", type=int)
    e.add_argument("--labeler", help="directory of heartwise/Bert_diagnosis2classification_En_Fr (Track E labeler F1)")
    e.add_argument("--tasks", help="task file (default: tasks_v2.yaml)")
    e.set_defaults(func=cmd_evaluate)
    f = sub.add_parser("floors")
    f.add_argument("--release", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--replicates", type=int)
    f.add_argument("--tasks", help="task file (default: tasks_v2.yaml)")
    f.set_defaults(func=cmd_floors)
    t = sub.add_parser("selftest")
    t.add_argument("--release", required=True)
    t.add_argument("--replicates", type=int, default=50)
    t.add_argument("--tasks", help="task file (default: tasks_v2.yaml)")
    t.set_defaults(func=cmd_selftest)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
