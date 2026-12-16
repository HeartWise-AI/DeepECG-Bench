"""Dry run: try a model wrapper on synthetic data before the real run, without the credentialed data.

``deepecg-bench dry-run --model package.module:Class`` builds a small folder in the PhysioNet layout from the package's
synthetic tables (12 ECGs, 67 questions of all 14 question types; random values, no patient data), with ECG-like
synthetic waveforms and, for image models, pages drawn by the benchmark's renderer. It then runs the model through the
same ``run`` / ``collect`` / ``validate`` code as the real benchmark and checks what an agent or a person needs before
the long run:

- the wrapper loads and has the classifier or generator interface;
- it runs on the inputs it declares (``Needs``); its outputs are finite and vary between ECGs (classifiers);
- its outputs map to benchmark heads (classifiers), or the rule-based scorer can read its answers (generators);
- the submission file passes the format checks;
- the time per ECG or per question, and an estimate for the full benchmark.

Scores on synthetic data mean nothing and are not reported.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter

import numpy as np
import numpy.typing as npt
import pandas as pd

from .checks import Report, describe_error
from .inputs import STANDARD_12, WFDBSource
from .models import Classifier, Generator, load_model
from .provenance import sha256
from .qa import score_answer
from .release import GROUND_TRUTH_FILES, load_release
from .run import RunStore, map_heads, run_classifier, run_generator
from .spec import BenchmarkSpec, build_spec, load_spec
from .tasks import load_tasks
from .validate import Problem, validate_answers, validate_predictions

DATA = Path(__file__).with_name("dryrun_data")
RATE = "RestingECG_OriginalRestingECGMeasurements_VentricularRate"
FS, SECONDS = 250, 10
#: Per-lead gains of the synthetic complex (I, II, III, aVR, aVL, aVF, V1-V6). Synthetic, not physiological.
LEAD_GAINS = np.array([0.6, 1.0, 0.4, -0.8, 0.1, 0.7, -0.4, 0.3, 0.8, 1.1, 1.0, 0.8])
#: P, Q, R, S, T as (offset from R in s, width in s, amplitude in mV).
WAVES = ((-0.16, 0.025, 0.15), (-0.03, 0.008, -0.12), (0.0, 0.010, 1.0), (0.03, 0.010, -0.25), (0.26, 0.045, 0.30))
#: Question types shown as examples of a generator's answers, in this order.
EXAMPLE_TYPES = ("classification", "structural_heart_disease", "lvef", "json_interpretation")


def synthetic_ecg(rate_bpm: float, rng: np.random.Generator) -> npt.NDArray[np.float64]:
    """A (2500, 12) waveform in mV: Gaussian P-QRS-T complexes at ``rate_bpm``, lead gains and a little noise."""
    t = np.arange(FS * SECONDS) / FS
    rr = 60.0 / float(np.clip(rate_bpm, 40, 150))
    trace = np.zeros_like(t)
    for r in np.arange(rng.uniform(0.2, 0.2 + rr), SECONDS, rr):
        for offset, width, amplitude in WAVES:
            trace += amplitude * np.exp(-0.5 * ((t - r - offset) / width) ** 2)
    signal = trace[:, None] * LEAD_GAINS[None, :] + rng.normal(0.0, 0.01, (t.size, len(STANDARD_12)))
    return np.asarray(np.round(signal, 3), dtype=np.float64)


def build_dataset(out: str | Path, pages: bool = False, seed: int = 0) -> Path:
    """Write the synthetic folder (PhysioNet layout, WFDB records; pages too when ``pages``). Needs the [run] extra,
    and the [render] extra for pages."""
    import wfdb  # pip install deepecg-bench[run]

    root = Path(out)
    folder = root / "waveforms" / "000"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("metadata.csv", "labels.csv", "label_vocabulary.json"):
        shutil.copyfile(DATA / name, root / name)
    pd.read_csv(DATA / "qa_pairs.csv", dtype=str, keep_default_na=False).to_parquet(
        root / "qa_pairs.parquet", index=False
    )
    meta = pd.read_csv(root / "metadata.csv")
    rates = pd.to_numeric(meta[RATE], errors="coerce").fillna(70.0)
    rng = np.random.default_rng(seed)
    rows = []
    for ecg_id, patient_id, rate in zip(meta.ecg_id.astype(str), meta.patient_id.astype(str), rates, strict=True):
        path = f"waveforms/000/{ecg_id}"
        signal = synthetic_ecg(float(rate), rng)
        wfdb.wrsamp(
            ecg_id,
            fs=FS,
            units=["mV"] * len(STANDARD_12),
            sig_name=list(STANDARD_12),
            p_signal=signal,
            fmt=["16"] * len(STANDARD_12),
            adc_gain=[1000.0] * len(STANDARD_12),
            baseline=[0] * len(STANDARD_12),
            comments=["DeepECG-Bench dry run: synthetic waveform, not patient data"],
            write_dir=str(folder),
        )
        rows.append({"ecg_id": ecg_id, "patient_id": patient_id, "path": path, "adc_gain": 1000.0})
    records = pd.DataFrame(rows)
    records.to_csv(root / "record_list.csv", index=False)
    (root / "RECORDS").write_text("".join(f"{p}\n" for p in records.path))
    (root / "SHA256SUMS.txt").write_text("".join(f"{sha256(root / f)}  {f}\n" for f in GROUND_TRUTH_FILES))
    (root / "README.md").write_text("Synthetic folder of `deepecg-bench dry-run`: random values, no patient data.\n")
    if pages:  # drawn from the WFDB records, as `deepecg-bench render` draws the real pages
        from .render import render_dataset  # pip install deepecg-bench[render]

        render_dataset(root, root / "pages", workers=min(4, os.cpu_count() or 1))
    return root


def _add_problems(report: Report, problems: list[Problem]) -> None:
    errors = [p for p in problems if p.level == "error"]
    warnings = [p for p in problems if p.level == "warning"]
    if errors:
        report.add("submission format", "fail", "; ".join(str(p) for p in errors))
    else:
        report.add("submission format", "pass", "the submission file passes the format checks of `validate`")
    for p in warnings:
        report.add("submission format", "warn", str(p))


def _hours(seconds_per_item: float, items: int) -> float:
    return round(seconds_per_item * items / 3600, 2)


def _classifier(
    report: Report,
    model: Classifier,
    source: WFDBSource,
    data: Path,
    out: Path,
    heads: Path | None,
    spec: BenchmarkSpec,
) -> None:
    ids = source.ecg_ids()
    start = perf_counter()
    try:
        run_classifier(model, source, out, ecg_ids=ids)
    except Exception as exc:
        report.add("run", "fail", describe_error(exc))
        return
    seconds = perf_counter() - start
    report.add("run", "pass", f"{len(ids)} ECGs in {seconds:.1f} s")
    native = RunStore(out, "ecg_id").collect(ids)
    values = native[list(model.outputs)].to_numpy(dtype=np.float64)
    n_bad = int((~np.isfinite(values)).sum())
    if n_bad:
        report.add("outputs", "fail", f"{n_bad} of {values.size} output values are NaN or infinite")
    else:
        report.add("outputs", "pass", f"{len(model.outputs)} outputs x {len(ids)} ECGs, all finite")
    constant = [o for o, sd in zip(model.outputs, np.nanstd(values, axis=0), strict=True) if sd == 0]
    if constant:
        shown = ", ".join(constant[:5]) + (" ..." if len(constant) > 5 else "")
        report.add("outputs", "warn", f"{len(constant)} output(s) give the same value for every ECG: {shown}")
    if heads is None:
        outputs = list(model.outputs)
        head_map = pd.DataFrame({"head": outputs, "outputs": outputs, "transform": "identity", "match": "exact"})
    else:
        head_map = pd.read_csv(heads)
    try:
        predictions = map_heads(native, head_map)
    except (KeyError, ValueError) as exc:
        report.add("heads", "fail", f"{heads}: {exc}")
        return
    names = predictions["head"].astype(str).replace(spec.head_aliases)
    known = sorted(set(names) & spec.heads)
    unknown = sorted(set(names) - spec.heads)
    dx = [h for h in known if h.startswith("dx:")]
    report.values["heads"] = {
        "dx": len(dx),
        "dx_total": len(spec.dx_heads),
        "biomarkers": [h for h in known if h in spec.biomarker_heads],
        "lvef_pct": "lvef_pct" in known,
        "unknown": unknown,
    }
    if not known:
        report.add(
            "heads",
            "fail",
            "no output is a benchmark head, so nothing would be scored; name outputs as heads "
            "or map them with --heads heads.csv (`deepecg-bench heads` lists the names)",
        )
        return
    report.add(
        "heads",
        "pass",
        f"{len(known)} benchmark heads: {len(dx)} of {len(spec.dx_heads)} diagnostic "
        f"classes, endpoints {report.values['heads']['biomarkers'] or 'none'}",
    )
    if unknown:
        shown = ", ".join(unknown[:5]) + (" ..." if len(unknown) > 5 else "")
        report.add("heads", "warn", f"{len(unknown)} name(s) are not benchmark heads and are ignored: {shown}")
    _add_problems(report, validate_predictions(predictions, build_spec(data), load_release(data)))
    per = seconds / len(ids)
    hours = _hours(per, spec.ecgs.count)
    report.add(
        "time",
        "info",
        f"{per:.3f} s per ECG here; about {hours} h for the {spec.ecgs.count:,} ECGs "
        "(a small run: model warm-up included)",
    )
    report.values["timing"] = {
        "items": len(ids),
        "seconds": round(seconds, 2),
        "seconds_per_ecg": round(per, 4),
        "estimate_hours_all_ecgs": _hours(per, spec.ecgs.count),
    }


def _generator(
    report: Report, model: Generator, source: WFDBSource, data: Path, out: Path, per_type: int, spec: BenchmarkSpec
) -> None:
    qa = pd.read_parquet(data / "qa_pairs.parquet")
    chosen = qa.sort_values("qa_id").groupby("prompt_category").head(per_type)
    start = perf_counter()
    try:
        run_generator(model, source, out, qa_ids=list(chosen.qa_id))
    except Exception as exc:
        report.add("run", "fail", describe_error(exc))
        return
    seconds = perf_counter() - start
    report.add("run", "pass", f"{len(chosen)} questions ({chosen.prompt_category.nunique()} types) in {seconds:.1f} s")
    rows = RunStore(out, "qa_id").read().drop_duplicates("qa_id", keep="last")
    failed = rows[rows["error"].notna()]
    if len(failed) == len(rows):
        report.add("answers", "fail", f"every answer has an error, e.g. {failed['error'].iloc[0]!r}")
        return
    if len(failed):
        report.add(
            "answers",
            "warn",
            f"{len(failed)} of {len(rows)} answers have an error (asked again on the next "
            f"run), e.g. {failed['error'].iloc[0]!r}",
        )
    answers = rows[rows["error"].isna()].merge(chosen, on="qa_id")
    empty = int((answers.answer_text.astype(str).str.strip() == "").sum())
    report.add("answers", "warn" if empty else "pass", f"{len(answers) - empty} of {len(answers)} answers have text")
    tasks = load_tasks()
    readable: dict[str, dict[str, int]] = {}
    for row in answers.itertuples():
        category = str(row.prompt_category)
        parsed = score_answer(category, str(row.prompt), str(row.generated_answer), row.answer_text, tasks)["parsed"]
        entry = readable.setdefault(category, {"answers": 0, "readable": 0})
        entry["answers"] += 1
        entry["readable"] += int(bool(parsed))
    report.values["readable"] = readable
    unread = {k: v for k, v in readable.items() if v["readable"] < v["answers"]}
    n_unread = sum(v["answers"] - v["readable"] for v in unread.values())
    if unread:
        report.add(
            "readable",
            "warn",
            f"the rule-based scorer could not read {n_unread} answer(s), in "
            f"{', '.join(sorted(unread))}; such answers count as not stated (wrong) in the closed-question "
            "scores. The LLM judge reads free text separately. See docs/formats.md.",
        )
    else:
        report.add("readable", "pass", f"the rule-based scorer can read every answer ({len(readable)} types)")
    examples = []
    for kind in EXAMPLE_TYPES:
        hit = answers[answers.prompt_category == kind].head(1)
        for row in hit.itertuples():
            examples.append({"type": kind, "question": str(row.prompt)[:300], "answer": str(row.answer_text)[:500]})
    report.values["examples"] = examples
    answered = answers[["qa_id", "answer_text"]]
    _add_problems(report, validate_answers(answered, build_spec(data), load_release(data)))
    per = seconds / len(chosen)
    generative = spec.question_sets.get("generative_1k")
    subset = (
        ""
        if generative is None
        else f", {_hours(per, generative.count)} h for the {generative.count:,} of the generative set"
    )
    report.add(
        "time",
        "info",
        f"{per:.2f} s per question here; about {_hours(per, spec.questions.count)} h for all "
        f"{spec.questions.count:,} questions{subset} (a small run: model warm-up included)",
    )
    report.values["timing"] = {
        "items": len(chosen),
        "seconds": round(seconds, 2),
        "seconds_per_question": round(per, 3),
        "estimate_hours_all_questions": _hours(per, spec.questions.count),
        "estimate_hours_generative_1k": None if generative is None else _hours(per, generative.count),
    }


def _card(report: Report, model: Classifier | Generator, generator: bool) -> None:
    card = dict(model.card)
    todo = sorted(k for k, v in card.items() if "TODO" in str(v))
    if todo:
        report.add("card", "warn", f"fill the card field(s) {', '.join(todo)} before the real run")
    handling = str(card.get("data_handling", ""))
    if not handling:
        if generator:
            report.add(
                "card",
                "warn",
                "say where the ECG data go: card['data_handling'] = 'local', or 'api: "
                "<provider>, zero data retention confirmed' (see the data rules of the skill)",
            )
    elif handling.lower().startswith("api"):
        report.add(
            "card",
            "info",
            f"data_handling = {handling!r}: the real run sends restricted data to a service; "
            "the user must confirm zero data retention, no training and no human review first",
        )


def _next_steps(model: str, name: str, generator: bool, heads: Path | None, spec: BenchmarkSpec) -> list[str]:
    run = f"runs/{name}"
    if generator:
        generative = spec.question_sets.get("generative_1k")
        size = "" if generative is None else f" ({generative.count:,} questions)"
        return [
            f"deepecg-bench run --model {model} --data DATA --out {run} --set generative_1k   "
            f"(the 1,000-ECG generative set of the paper{size}; without --set: all {spec.questions.count:,} questions)",
            f"deepecg-bench collect --out {run} --data DATA --set generative_1k",
            f"deepecg-bench validate --answers {run}/answers.parquet --set generative_1k",
            f"deepecg-bench lexical --answers {run}/answers.parquet --release DATA --subset generative_1k "
            f"--name {name} --out results/{name}_lexical",
            f"deepecg-bench judge fill --answers {run}/answers.parquet --release DATA --subset generative_1k "
            f"--out judge_cache_{name}   (sends text to the judge's API: data rule 2)",
            f"deepecg-bench judge score --answers {run}/answers.parquet --release DATA --subset generative_1k "
            f"--cache judge_cache_{name} --name {name} --out results/{name}_judge",
        ]
    heads_arg = f" --heads {heads}" if heads is not None else ""
    return [
        f"deepecg-bench run --model {model} --data DATA --out {run}",
        f"deepecg-bench collect --out {run} --data DATA{heads_arg}",
        f"deepecg-bench validate --predictions {run}/predictions.parquet --release DATA",
        f"deepecg-bench evaluate --release DATA --name {name} --predictions {run}/predictions.parquet "
        f"--out results/{name}",
    ]


def dry_run(
    model: str,
    model_args: Mapping[str, str] | None = None,
    heads: str | Path | None = None,
    per_type: int = 1,
    keep: str | Path | None = None,
) -> Report:
    """Run ``model`` (``package.module:Class``) on the synthetic folder and check it. ``heads``: a heads.csv for a
    classifier whose outputs are not named as benchmark heads. ``per_type``: questions asked per question type.
    ``keep``: keep the synthetic folder and the run here (it holds no patient data)."""
    report = Report("dry-run")
    heads_path = None if heads is None else Path(heads)
    start = perf_counter()
    try:
        loaded = load_model(model, **dict(model_args or {}))
    except Exception as exc:
        report.add("load", "fail", describe_error(exc))
        report.next = ["fix the error above, then run the dry run again"]
        return report
    if not isinstance(loaded, (Classifier, Generator)):
        report.add(
            "load",
            "fail",
            f"{model} answers only questions about several ECGs; the dry run covers one-ECG classifiers and generators",
        )
        return report
    generator = isinstance(loaded, Generator) and not isinstance(loaded, Classifier)
    kind = "generator" if generator else "classifier"
    needs = loaded.needs
    report.values.update(
        model=loaded.name,
        kind=kind,
        needs={
            "signal": needs.signal,
            "image": needs.image,
            "metadata": list(needs.metadata),
            "leads": list(needs.leads),
        },
    )
    report.add("load", "pass", f"{model} is a {kind} named {loaded.name!r} ({perf_counter() - start:.1f} s to load)")
    _card(report, loaded, generator)
    spec = load_spec()
    work = Path(keep) if keep is not None else Path(tempfile.mkdtemp(prefix="deepecg-bench-dry-run-"))
    try:
        try:
            data = build_dataset(work / "data", pages=needs.image)
        except ImportError as exc:
            extra = "render" if needs.image else "run"
            report.add("dataset", "fail", f"{exc}; install it with: pip install 'deepecg-bench[{extra}]'")
            return report
        source = WFDBSource(data)
        report.add(
            "dataset",
            "pass",
            f"synthetic folder with {len(source.ecg_ids())} ECGs"
            + (" and their pages" if needs.image else "")
            + " (random values, no patient data)",
        )
        if generator:
            assert isinstance(loaded, Generator)
            _generator(report, loaded, source, data, work / "run", per_type, spec)
        else:
            assert isinstance(loaded, Classifier)
            _classifier(report, loaded, source, data, work / "run", heads_path, spec)
    finally:
        if keep is None:
            shutil.rmtree(work, ignore_errors=True)
    report.values["kept"] = None if keep is None else str(keep)
    if report.ok:
        report.next = _next_steps(model, loaded.name, generator, heads_path, spec)
    else:
        report.next = ["fix the failed checks, then run the dry run again"]
    return report
