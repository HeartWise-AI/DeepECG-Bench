"""Score a submission (answers and/or per-ECG predictions) on every task, with patient-level bootstrap CIs.

Tracks
  A  diagnosis      77 classes, probability heads "dx:<class name>"
  B  biomarkers     SHD, LVEF <= 40 % (+ LVEF MAE), acute coronary occlusion, incident AFib 2 y / 5 y;
                    from probability heads, or from the text answers of the matching QA category ("text readout")
  C  closed QA      per-category item scores (see qa.py)
  D  JSON           (key, label) micro-F1, valid JSON, heart rate, ECG class
  E  report         concept micro-F1 of generated vs reference report, heart rate, ECG class; with a labeler,
                    BERT-labeler F1 against the released labels and against the reference answer
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import metrics as M
from . import parsers as P
from .bootstrap import ClusterBootstrap, interval
from .qa import score_answer
from .release import Release

STRUCTURED = {"interpretation": "E", "json_interpretation": "D"}


@dataclass
class Evaluation:
    model: str
    summary: pd.DataFrame
    items: pd.DataFrame = None
    classes: pd.DataFrame = None
    replicates: dict = field(default_factory=dict)


class _Results:
    def __init__(self, model, boot, ci):
        self.model, self.boot, self.ci = model, boot, ci
        self.rows, self.reps = [], {}

    def add(self, track, task, metric, fn, patients, **extra):
        """fn(W) -> metric for weights W (point estimate with W = 1, replicates with bootstrap weights)."""
        patients = np.asarray(patients)
        if patients.size == 0:
            return
        est = fn(np.ones(patients.size))
        reps = fn(self.boot.weights(patients))
        self.add_values(track, task, metric, est, reps, n=int(patients.size), **extra)

    def add_values(self, track, task, metric, est, reps, n, **extra):
        self.reps[(track, task, metric)] = (est, reps)
        self.rows.append(
            {
                "model": self.model,
                "track": track,
                "task": task,
                "metric": metric,
                "n": n,
                **interval(est, reps, self.ci),
                **extra,
            }
        )


def _nanmean_stack(arrays):
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.vstack(arrays), axis=0)


def _score_items(release: Release, answers: pd.Series, tasks) -> pd.DataFrame:
    qa = release.qa
    present = set(qa.loc[qa.index.intersection(answers.index), "prompt_category"])
    qa = qa[qa.prompt_category.isin(present)]
    records = []
    for qa_id, row in qa.iterrows():
        rec = score_answer(row.prompt_category, row.prompt, row.generated_answer, answers.get(qa_id), tasks)
        records.append({"qa_id": qa_id, "ecg_id": row.ecg_id, "category": row.prompt_category, **rec})
    items = pd.DataFrame.from_records(records)
    items["patient_id"] = release.patient_ids(items.ecg_id)
    return items


def _qa_tracks(res: _Results, items: pd.DataFrame, tasks):
    min_items = tasks["qa"]["min_items_for_macro"]
    macro_parts, macro_ests = [], []
    for category, g in items.groupby("category", sort=True):
        track = STRUCTURED.get(category, "C")
        score = g.score.to_numpy(float)
        res.add(track, category, "item_score", lambda W, s=score: M.mean(s, W), g.patient_id)
        res.add(track, category, "parsed", lambda W, s=g.parsed.to_numpy(float): M.mean(s, W), g.patient_id)
        if track == "C" and len(g) >= min_items:
            est, reps = res.reps[(track, category, "item_score")]
            macro_ests.append(est)
            macro_parts.append(reps)
        for col in ("full_ok", "segment_ok", "completeness_ok", "gate_ok", "category_ok", "hr_ok", "class_ok"):
            if col in g and g[col].notna().any():
                sub = g[g[col].notna()]
                res.add(track, category, col, lambda W, s=sub[col].to_numpy(float): M.mean(s, W), sub.patient_id)
        if "abs_err" in g and g.abs_err.notna().any():
            sub = g[g.abs_err.notna()]
            res.add(
                track, category, "mae_parsed", lambda W, s=sub.abs_err.to_numpy(float): M.mean(s, W), sub.patient_id
            )
        if "tp" in g and g.tp.notna().any():
            tp, fp, fn = (g[c].to_numpy(float) for c in ("tp", "fp", "fn"))
            res.add(track, category, "micro_f1", lambda W: M.micro_f1(tp, fp, fn, W), g.patient_id)
    if macro_parts:
        res.add_values(
            "C",
            "closed_qa",
            "macro_item_score",
            float(np.mean(macro_ests)),
            _nanmean_stack(macro_parts),
            n=int(items[items.category.map(lambda c: STRUCTURED.get(c, "C")) == "C"].shape[0]),
            categories=len(macro_parts),
        )


def biomarker_truth(release: Release, spec) -> pd.Series:
    y = release.labels[spec["label"]]
    if "round_decimals" in spec:
        y = y.round(spec["round_decimals"])
    if "threshold_le" in spec:
        y = (y <= spec["threshold_le"]).where(y.notna())
    return y.dropna().astype(float)


def _text_readout(release: Release, answers: pd.Series, tasks, res: _Results):
    """Biomarker scores read from the text answers (one QA pair per ECG and biomarker category)."""
    readers = {
        "structural_heart_disease": lambda a: P.binary_answer(a, P.SHD_TERMS),
        "acs_severity": lambda a: P.coronary_answer(a)["acute"],
        "afib_risk": P.afib_risk_level,
        "lvef": lambda a: None if P.ef_percent(a) is None else -P.ef_percent(a),
    }
    qa = release.qa
    for task, spec in tasks["biomarkers"].items():
        pairs = qa[(qa.prompt_category == spec["qa"])]
        pairs = pairs[pairs.index.isin(answers.index)]
        if pairs.empty:
            continue
        y_all = biomarker_truth(release, spec)
        pairs = pairs[pairs.ecg_id.isin(y_all.index)].drop_duplicates("ecg_id")
        y = y_all.loc[pairs.ecg_id].to_numpy(bool)
        raw = [readers[spec["qa"]](answers[q]) for q in pairs.index]
        parsed = np.array([v is not None for v in raw])
        s = np.array([float(v) if v is not None else np.nan for v in raw])
        # an unreadable answer counts as wrong: it is placed on the wrong side of every threshold
        lo, hi = np.nanmin(s, initial=0.0) - 1, np.nanmax(s, initial=1.0) + 1
        s = np.where(parsed, s, np.where(y, lo, hi))
        patients = release.patient_ids(pairs.ecg_id)
        res.add("B", task, "auroc_text", lambda W: M.auroc(y, s, W), patients, readout="text")
        res.add("B", task, "parsed", lambda W: M.mean(parsed.astype(float), W), patients, readout="text")
        if spec["qa"] in ("structural_heart_disease", "acs_severity"):
            pred = s >= 0.5
            res.add(
                "B", task, "sensitivity", lambda W: M.mean(pred[y].astype(float), W[..., y]), patients, readout="text"
            )
            res.add(
                "B",
                task,
                "specificity",
                lambda W: M.mean((~pred[~y]).astype(float), W[..., ~y]),
                patients,
                readout="text",
            )
    spec = tasks["lvef_regression"]
    pairs = qa[(qa.prompt_category == "lvef") & qa.index.isin(answers.index)]
    if not pairs.empty:
        truth = release.labels[spec["label"]]
        ef = pd.Series({q: P.ef_percent(answers[q]) for q in pairs.index}, dtype=float)
        ok = ef.notna().to_numpy() & truth.loc[pairs.ecg_id].notna().to_numpy()
        err = np.abs(ef.to_numpy() - truth.loc[pairs.ecg_id].to_numpy())[ok]
        res.add(
            "B", "lvef", "mae_parsed", lambda W: M.mean(err, W), release.patient_ids(pairs.ecg_id[ok]), readout="text"
        )


def _labeler_track(release: Release, answers: pd.Series, tasks, res: _Results, labeler):
    """Track E clinical efficacy: labels the BERT labeler reads from each generated report, compared with the
    released labels (primary) and with the labeler's reading of the reference answer (secondary)."""
    cfg = tasks["labeler"]
    keep = np.array([c not in set(cfg["exclude_classes"]) for c in release.classes])
    min_pos = tasks["diagnosis"]["min_positives"]
    qa = release.qa
    for category in cfg["categories"]:
        pairs = qa[qa.prompt_category == category]
        if not pairs.index.isin(answers.index).any():
            continue
        track = STRUCTURED.get(category, "C")
        pred = labeler.predict([answers.get(q) for q in pairs.index])[:, keep]  # missing answer: no labels
        released = release.labels.loc[pairs.ecg_id, release.classes].to_numpy(bool)[:, keep]
        reference = labeler.predict(pairs.generated_answer.tolist())[:, keep]
        patients = release.patient_ids(pairs.ecg_id)
        for metric, truth in (("labeler_f1", released), ("labeler_f1_vs_reference", reference)):
            tp, fp, fn = (pred & truth).sum(1), (pred & ~truth).sum(1), (~pred & truth).sum(1)
            res.add(track, category, metric, lambda W: M.micro_f1(tp, fp, fn, W), patients, readout="bert_labeler")
        eligible = (released.sum(0) >= min_pos) & ((~released).sum(0) >= min_pos)
        tp, fp, fn = (m[:, eligible] for m in (pred & released, pred & ~released, ~pred & released))
        res.add(
            track,
            category,
            "labeler_macro_f1",
            lambda W: M.macro_f1(tp, fp, fn, W),
            patients,
            readout="bert_labeler",
            classes=int(eligible.sum()),
        )


def _prediction_tracks(release: Release, predictions: pd.DataFrame, tasks, res: _Results) -> pd.DataFrame:
    aliases = tasks.get("head_aliases") or {}
    if aliases:
        predictions = predictions.assign(head=predictions["head"].replace(aliases))
    wide = predictions.pivot_table(index="ecg_id", columns="head", values="value", aggfunc="first")
    class_rows = []
    dx_heads = [c for c in wide.columns if str(c).startswith("dx:")]
    if dx_heads:
        missing = set(release.labels.index) - set(wide.index)
        if missing:
            raise ValueError(f"dx predictions are missing for {len(missing)} ECGs")
        min_pos = tasks["diagnosis"]["min_positives"]
        ecgs = release.labels.index
        W = res.boot.weights(release.patient_ids(ecgs))
        per_class, by_category = {}, {}
        category_of = {c: cat for cat, members in release.categories.items() for c in members}
        for cls in release.classes:
            head = f"dx:{cls}"
            y = release.labels.loc[ecgs, cls].to_numpy(bool)
            n_pos = int(y.sum())
            row = {
                "model": res.model,
                "class": cls,
                "category": category_of.get(cls),
                "n_pos": n_pos,
                "eligible": n_pos >= min_pos and len(y) - n_pos >= min_pos,
            }
            if head in wide and n_pos > 0:
                s = wide.loc[ecgs, head].to_numpy(float)
                est, reps = M.auroc(y, s, np.ones(len(y))), M.auroc(y, s, W)
                ap_est, ap_reps = M.average_precision(y, s, np.ones(len(y))), M.average_precision(y, s, W)
                row.update({f"auroc_{k}": v for k, v in interval(est, reps, res.ci).items() if k != "valid_replicates"})
                row["auprc"] = ap_est
                if row["eligible"]:
                    per_class[cls] = (est, reps, ap_est, ap_reps)
                    by_category.setdefault(row["category"], []).append(cls)
            class_rows.append(row)
        if per_class:
            n = len(ecgs)
            est = float(np.mean([v[0] for v in per_class.values()]))
            res.add_values(
                "A",
                "diagnosis",
                "macro_auroc",
                est,
                _nanmean_stack([v[1] for v in per_class.values()]),
                n=n,
                classes=len(per_class),
            )
            est = float(np.mean([v[2] for v in per_class.values()]))
            res.add_values(
                "A",
                "diagnosis",
                "macro_auprc",
                est,
                _nanmean_stack([v[3] for v in per_class.values()]),
                n=n,
                classes=len(per_class),
            )
            for cat, members in sorted(by_category.items()):
                res.add_values(
                    "A",
                    f"diagnosis/{cat}",
                    "macro_auroc",
                    float(np.mean([per_class[c][0] for c in members])),
                    _nanmean_stack([per_class[c][1] for c in members]),
                    n=n,
                    classes=len(members),
                )
    for task, spec in tasks["biomarkers"].items():
        head, sign = spec["head"], 1.0
        if head not in wide and task == "lvef_le40" and tasks["lvef_regression"]["head"] in wide:
            head, sign = tasks["lvef_regression"]["head"], -1.0
        if head not in wide:
            continue
        y_all = biomarker_truth(release, spec)
        s_all = wide[head].reindex(y_all.index)
        if s_all.isna().any():
            raise ValueError(f"head '{head}' is missing for {int(s_all.isna().sum())} labelled ECGs")
        y, s = y_all.to_numpy(bool), sign * s_all.to_numpy(float)
        patients = release.patient_ids(y_all.index)
        res.add("B", task, "auroc", lambda W: M.auroc(y, s, W), patients, readout=head)
        res.add("B", task, "auprc", lambda W: M.average_precision(y, s, W), patients, readout=head)
    spec = tasks["lvef_regression"]
    if spec["head"] in wide:
        truth = release.labels[spec["label"]].dropna()
        pred = wide[spec["head"]].reindex(truth.index)
        err = np.abs(pred.to_numpy(float) - truth.to_numpy(float))
        res.add("B", "lvef", "mae", lambda W: M.mean(err, W), release.patient_ids(truth.index), readout=spec["head"])
    return pd.DataFrame(class_rows)


def evaluate(
    release: Release,
    tasks: dict,
    answers: pd.DataFrame = None,
    predictions: pd.DataFrame = None,
    model: str = "model",
    replicates: int = None,
    boot: ClusterBootstrap = None,
    labeler=None,
    items: pd.DataFrame = None,
) -> Evaluation:
    """answers: columns qa_id, answer_text. predictions: long format ecg_id, head, value.
    labeler: a labeler.BertLabeler for the Track E clinical-efficacy F1 (optional).
    items: QA items already scored on the full release (Evaluation.items); a subset release then reuses them."""
    if boot is None:
        boot = ClusterBootstrap(
            release.metadata.patient_id, replicates or tasks["bootstrap"]["replicates"], tasks["seed"]
        )
    res = _Results(model, boot, tasks["bootstrap"]["ci"])
    items = classes = None
    if answers is not None:
        ans = answers.drop_duplicates("qa_id").set_index("qa_id")["answer_text"]
        if items is None:
            items = _score_items(release, ans, tasks)
        else:
            items = items[items.qa_id.isin(release.qa.index)]
        _qa_tracks(res, items, tasks)
        _text_readout(release, ans, tasks, res)
        if labeler is not None:
            _labeler_track(release, ans, tasks, res, labeler)
    if predictions is not None:
        classes = _prediction_tracks(release, predictions, tasks, res)
    summary = pd.DataFrame(res.rows)
    if not summary.empty:
        summary.insert(1, "gt_hash", release.gt_hash[:12])
        summary.insert(2, "tasks_hash", tasks["hash"][:12])
    return Evaluation(model, summary, items, classes, res.reps)
