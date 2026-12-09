"""Card: the leaderboard folder of a scored model, with aggregates only.

``deepecg-bench card --results results/NAME [--run runs/NAME] [--judge DIR] [--lexical DIR] --out DIR`` writes:

- ``summary.csv``: the metrics of ``evaluate`` (and ``judge_summary.csv`` / ``lexical_summary.csv`` when given);
- ``run_manifest.json``: the manifests of the run and of the scoring (file names and SHA-256 of the submission files,
  package versions, the model card), without paths;
- ``model.yaml``: the model description, with TODO fields for the authors to fill in.

It refuses tables with ``ecg_id``, ``qa_id`` or ``patient_id`` columns and results scored on another ground truth or
task definition than the published benchmark, and warns about absolute paths. Per-ECG and per-question outputs never go
into this folder: they are derived from restricted-access data.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from . import __version__
from .checks import Report
from .spec import load_spec

IDENTIFIERS = frozenset({"ecg_id", "qa_id", "patient_id"})
ALLOWED = frozenset({"model.yaml", "summary.csv", "judge_summary.csv", "lexical_summary.csv", "run_manifest.json"})
ABSOLUTE = re.compile(r"^(?:/|~|[A-Za-z]:[\\/])")
HEADER = """\
# DeepECG-Bench leaderboard entry. Fill in every TODO. Made by `deepecg-bench card`.
# training_data: every dataset used to train, tune or select the model, and any known patient overlap with the
#   Montreal Heart Institute. post_processing: how answers were changed before scoring ("none" if not changed).
# data_handling: "local", or "api: <provider>, zero data retention confirmed". verified: set by the maintainers after
#   they score the per-item outputs again (sent to them privately, never in this folder).
"""


def _absolute_paths(value: Any, where: str = "") -> list[str]:
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in _absolute_paths(v, f"{where}.{k}" if where else str(k))]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in _absolute_paths(v, f"{where}[{i}]")]
    return [where] if isinstance(value, str) and ABSOLUTE.match(value) else []


def _copy_table(report: Report, source: Path, out: Path, name: str) -> bool:
    table = pd.read_csv(source)
    ids = sorted(IDENTIFIERS & set(table.columns))
    if ids:
        report.add(name, "fail", f"{source.name} has identifier column(s) {ids}: only aggregates may be submitted")
        return False
    shutil.copyfile(source, out / name)
    report.add(name, "pass", f"{len(table):,} rows of aggregates from {source.name}")
    return True


def _run_manifests(runs: list[Path]) -> list[dict[str, Any]]:
    return [json.loads(f.read_text()) for run in runs for f in sorted(run.glob("run_*of*.json"))]


def _model_yaml(name: str, kind: str, runs: list[dict[str, Any]], evaluate: dict[str, Any]) -> dict[str, Any]:
    first = runs[0] if runs else {}
    card = dict(first.get("card", {}))
    return {
        "name": name,
        "display_name": "TODO",
        "kind": kind,
        "inputs": first.get("needs", "TODO"),
        "card": card or "TODO",
        "authors": "TODO",
        "contact": "TODO",
        "url": "TODO",
        "training_data": "TODO",
        "post_processing": card.get("post_processing", "none" if kind == "classifier" else "TODO"),
        "data_handling": card.get("data_handling", "TODO"),
        "deepecg_bench": evaluate.get("deepecg_bench", __version__),
        "gt_hash": evaluate.get("gt_hash"),
        "tasks_hash": evaluate.get("tasks_hash"),
        "verified": False,
    }


def make_card(
    results: str | Path,
    out: str | Path,
    runs: list[str | Path] | None = None,
    judge: str | Path | None = None,
    lexical: str | Path | None = None,
    force: bool = False,
) -> Report:
    """Write the leaderboard folder ``out`` from an ``evaluate`` result folder (and run, judge and lexical folders)."""
    report = Report("card")
    res, target = Path(results), Path(out)
    run_dirs = [Path(r) for r in runs or []]
    for needed in (res / "summary.csv", res / "run_manifest.json"):
        if not needed.exists():
            report.add("results", "fail", f"{needed} is missing: give the --out folder of `deepecg-bench evaluate`")
            return report
    evaluate = json.loads((res / "run_manifest.json").read_text())
    spec = load_spec()
    same = evaluate.get("gt_hash") == spec.gt_hash and evaluate.get("tasks_hash") == spec.tasks_hash
    if not same:
        report.add(
            "benchmark",
            "fail",
            "the results were not scored on the published benchmark (gt_hash or "
            "tasks_hash differs): score them with `evaluate` on the DeepECG-Bench folder from PhysioNet",
        )
        return report
    report.add("benchmark", "pass", "scored on the published ground truth and task definitions")
    extra = sorted(p.name for p in target.iterdir() if p.name not in ALLOWED) if target.exists() else []
    if extra:
        report.add("folder", "fail", f"{target} holds other files ({', '.join(extra[:5])}); use an empty folder")
        return report
    if target.exists() and any(target.iterdir()) and not force:
        report.add("folder", "fail", f"{target} is not empty; add --force to replace the entry")
        return report
    target.mkdir(parents=True, exist_ok=True)
    copied = _copy_table(report, res / "summary.csv", target, "summary.csv")
    manifests: dict[str, Any] = {"evaluate": evaluate}
    for label, folder in (("judge", judge), ("lexical", lexical)):
        if folder is None:
            continue
        source = Path(folder)
        copied &= _copy_table(report, source / f"{label}_summary.csv", target, f"{label}_summary.csv")
        manifest = source / f"{label}_manifest.json"
        if manifest.exists():
            manifests[label] = json.loads(manifest.read_text())
    run_manifests = _run_manifests(run_dirs)
    if run_dirs and not run_manifests:
        report.add("run", "warn", "no run_<k>of<n>.json in the --run folder(s): the model card is not included")
    manifests["runs"] = run_manifests
    if not copied:
        shutil.rmtree(target)
        return report
    kind = "+".join(k for k, key in (("classifier", "predictions"), ("generator", "answers")) if evaluate.get(key))
    model = _model_yaml(str(evaluate.get("model", target.name)), kind or "TODO", run_manifests, evaluate)
    (target / "run_manifest.json").write_text(json.dumps(manifests, indent=1, default=str) + "\n")
    (target / "model.yaml").write_text(HEADER + yaml.safe_dump(model, sort_keys=False, allow_unicode=True))
    submitted = {k: evaluate[k]["sha256"] for k in ("predictions", "answers") if isinstance(evaluate.get(k), dict)}
    report.add(
        "submission files",
        "pass" if submitted else "warn",
        f"SHA-256 recorded for {', '.join(submitted)}" if submitted else "no submission file in the manifest",
    )
    paths = _absolute_paths(manifests) + _absolute_paths(model)
    if paths:
        report.add("paths", "warn", f"absolute path(s) in {', '.join(paths[:5])}: remove them before submitting")
    todo = [k for k, v in model.items() if v == "TODO"]
    if todo:
        report.add("model.yaml", "warn", f"fill in: {', '.join(todo)}")
    report.values.update(folder=str(target), files=sorted(p.name for p in target.iterdir()), submitted=submitted)
    report.next = [
        f"fill in the TODO fields of {target / 'model.yaml'} with the model's authors",
        "keep runs/ and results/ private: their per-ECG and per-question files come from restricted data",
    ]
    return report
