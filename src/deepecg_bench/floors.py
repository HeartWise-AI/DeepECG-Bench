"""Reference floors that never look at the waveform.

- majority answer: for each question, the most common reference answer to the same question among the other
  patients (patient-grouped 5-fold cross-fit, so no patient's own answer is used)
- tabular: logistic / linear models on age, sex and the MUSE measurements, cross-fitted the same way
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .evaluate import biomarker_truth
from .release import Release

MUSE = "RestingECG_OriginalRestingECGMeasurements_"
TABULAR_FEATURES = ["age", "male"] + [
    MUSE + f
    for f in (
        "VentricularRate",
        "AtrialRate",
        "PRInterval",
        "QRSDuration",
        "QTInterval",
        "QTCorrected",
        "PAxis",
        "RAxis",
        "TAxis",
    )
]


def patient_folds(release: Release, k: int, seed: int) -> pd.Series:
    """Fold (0..k-1) of every ECG; all ECGs of a patient share a fold."""
    patients = np.unique(release.metadata.patient_id)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(patients), np.arange(len(patients)) % k))
    return release.metadata.patient_id.map(fold_of)


def majority_answers(release: Release, k: int = 5, seed: int = 0) -> pd.DataFrame:
    folds = patient_folds(release, k, seed)
    qa = release.qa.assign(fold=release.qa.ecg_id.map(folds))
    out = []
    for f in range(k):
        train, test = qa[qa.fold != f], qa[qa.fold == f]

        # most common answer per question; ties broken alphabetically so the floor is deterministic
        def top(g):
            counts = g.generated_answer.value_counts()
            return sorted(counts[counts == counts.max()].index)[0]

        by_prompt = train.groupby("prompt").apply(top)
        by_category = train.groupby("prompt_category").apply(top)
        answer = test.prompt.map(by_prompt).fillna(test.prompt_category.map(by_category))
        out.append(pd.DataFrame({"qa_id": test.index, "answer_text": answer.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def _features(release: Release) -> pd.DataFrame:
    m = release.metadata
    X = pd.DataFrame(
        {"age": m.RestingECG_PatientDemographics_PatientAge, "male": (m.gender == "M").astype(float)}, index=m.index
    )
    for col in TABULAR_FEATURES[2:]:
        X[col] = pd.to_numeric(m[col], errors="coerce")
    return X


def tabular_predictions(release: Release, tasks: dict, k: int = 5, seed: int = 0) -> pd.DataFrame:
    """Cross-fitted predictions for every dx class with positives and every biomarker head."""
    X = _features(release)
    folds = patient_folds(release, k, seed)
    targets = {f"dx:{c}": release.labels[c].astype(float) for c in release.classes if release.labels[c].sum() > 0}
    for spec in tasks["biomarkers"].values():
        targets[spec["head"]] = biomarker_truth(release, spec)
    rows = []
    for head, y in targets.items():
        y = y.astype(float).dropna()
        pred = pd.Series(np.nan, index=y.index)
        for f in range(k):
            train, test = y.index[folds.loc[y.index] != f], y.index[folds.loc[y.index] == f]
            Xtr = X.loc[train]
            fill = Xtr.median()
            if y.loc[train].nunique() < 2:
                pred.loc[test] = y.loc[train].mean()
                continue
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            model.fit(Xtr.fillna(fill), y.loc[train].astype(int))
            pred.loc[test] = model.predict_proba(X.loc[test].fillna(fill))[:, 1]
        rows.append(pd.DataFrame({"ecg_id": pred.index, "head": head, "value": pred.to_numpy()}))
    ef = release.labels[tasks["lvef_regression"]["label"]].dropna()
    pred = pd.Series(np.nan, index=ef.index)
    for f in range(k):
        train, test = ef.index[folds.loc[ef.index] != f], ef.index[folds.loc[ef.index] == f]
        fill = X.loc[train].median()
        model = make_pipeline(StandardScaler(), LinearRegression()).fit(X.loc[train].fillna(fill), ef.loc[train])
        pred.loc[test] = model.predict(X.loc[test].fillna(fill))
    rows.append(
        pd.DataFrame({"ecg_id": pred.index, "head": tasks["lvef_regression"]["head"], "value": pred.to_numpy()})
    )
    return pd.concat(rows, ignore_index=True)
