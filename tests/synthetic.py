"""Synthetic DeepECG-Bench release for tests and public CI.

Same files, column names, column order and value formats as the credentialed release, but every value is random: no
patient data. The question-answer pairs are written by the real generator (``deepecg_bench.qagen``), so every answer
format matches the released ones. The files are built once by ``tools/make_test_data.py`` and committed; tests read
the committed files, so they do not depend on random-number streams of a given numpy version.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deepecg_bench.parsers import CULPRIT_SEGMENTS
from deepecg_bench.qagen.constants import ACS_ACUTE_CONDITIONS, ACS_ARTERY_MAPPING
from deepecg_bench.qagen.release_io import build_pairs, generator_input

MUSE = "RestingECG_OriginalRestingECGMeasurements_"
SHD_FINDINGS = [
    "echonext_lvef_lte_45",
    "echonext_lvwt_gte_13",
    "echonext_aortic_stenosis_moderate_severe",
    "echonext_aortic_regurgitation_moderate_severe",
    "echonext_mitral_regurgitation_moderate_severe",
    "echonext_tricuspid_regurgitation_moderate_severe",
    "echonext_pulmonary_regurgitation_moderate_severe",
    "echonext_rv_systolic_dysfunction_moderate_severe",
    "echonext_pericardial_effusion_moderate_large",
    "echonext_pasp_gte_45",
]
SHD_VALUES = {  # column: (low, high, decimals)
    "shd_tte_lvef_visual_pct": (15, 75, 1),
    "shd_tte_ivs_thickness_cm": (0.6, 1.8, 3),
    "shd_tte_lvpw_thickness_cm": (0.6, 1.6, 3),
    "shd_tte_av_mean_gradient_mmhg": (2, 60, 2),
    "shd_tte_pasp_mmhg": (18, 80, 2),
    "shd_tte_tr_peak_velocity_ms": (1.5, 4.5, 3),
    "shd_tte_ar_grade": (0, 4, 0),
    "shd_tte_mr_grade": (0, 4, 0),
    "shd_tte_tr_grade": (0, 4, 0),
    "shd_tte_pr_grade": (0, 4, 0),
    "shd_tte_rv_systolic_function_grade": (0, 3, 0),
}
SEVERITIES = [
    "Acute Complete Coronary Occlusion",
    "Acute Incomplete Coronary Occlusion",
    "Chronic Total Coronary Occlusion",
    "No Coronary Disease",
    "Non-Obstructive Coronary Disease",
    "Obstructive Coronary Disease",
    "Obstructive Coronary Disease - PCI Performed",
]
#: French segment codes whose English name the answer parser recognises.
SEGMENTS = sorted(k for k, v in ACS_ARTERY_MAPPING.items() if str(v).lower() in CULPRIT_SEGMENTS)
DEVICES = ["MAC55", "MAC5K", "MV360"]
FREQUENT = {"Sinusal": 0.8, "Regular": 0.8, "Monomorph": 0.9}


def _binary(x: np.ndarray) -> list[float]:
    return [float(v) for v in x]


def _lvef_category(ef: float) -> str:
    if ef >= 55:
        return "normal"
    if ef >= 45:
        return "mildly reduced"
    return "moderately reduced" if ef >= 30 else "severely reduced"


def build(out: Path, vocabulary: Path, n_ecgs: int = 300, n_patients: int = 150, seed: int = 7) -> None:
    """Write a synthetic release folder to ``out`` (``vocabulary``: the 77-class ``label_vocabulary.json``)."""
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    vocab = json.loads(vocabulary.read_text())
    classes: list[str] = list(vocab["classes"])
    ids = [f"ECG_{i:06d}" for i in range(1, n_ecgs + 1)]
    patients = np.concatenate([np.arange(n_patients), rng.integers(0, n_patients, n_ecgs - n_patients)])
    rng.shuffle(patients)

    dx = pd.DataFrame(
        {c: (rng.random(n_ecgs) < FREQUENT.get(c, rng.uniform(0.02, 0.35))).astype(float) for c in classes}, index=ids
    )
    abnormal = dx.drop(columns=list(FREQUENT)).sum(axis=1) > 0
    ecg_type = np.where(~abnormal, "normal", np.where(rng.random(n_ecgs) < 0.15, "borderline", "pathological"))

    meta = pd.DataFrame(
        {
            "ecg_id": ids,
            "patient_id": [f"P_{p + 1:05d}" for p in patients],
            "dataset": "MHI",
            "RestingECG_PatientDemographics_PatientAge": rng.integers(18, 91, n_ecgs),
            "gender": rng.choice(["F", "M"], n_ecgs),
            "acquisition_year": rng.integers(2009, 2024, n_ecgs),
            "_device": rng.choice(DEVICES, n_ecgs),  # drawn and dropped: keeps the random stream of the committed files
            "ecg_type": ecg_type,
            "rr_interval": rng.integers(400, 1500, n_ecgs),
        }
    )
    meta = meta.drop(columns="_device")  # the release has no device column (release protocol ICM 2026-3686)
    ranges = {
        "VentricularRate": (40, 140),
        "PRInterval": (110, 240),
        "QRSDuration": (70, 170),
        "QTInterval": (300, 500),
        "QTCorrected": (360, 520),
        "QTcFrederica": (350, 510),
        "AtrialRate": (40, 150),
        "PAxis": (-60, 120),
        "RAxis": (-90, 180),
        "TAxis": (-90, 180),
        "QRSCount": (6, 20),
        "ECGSampleBase": (500, 501),
        "POnset": (180, 240),
        "POffset": (250, 300),
        "QOnset": (300, 330),
        "QOffset": (360, 420),
        "TOffset": (600, 760),
    }
    for name, (lo, hi) in ranges.items():
        meta[MUSE + name] = rng.integers(lo, hi, n_ecgs)

    report = [
        "Synthetic report. " + "; ".join(c for c in classes if dx.at[e, c] == 1 and c not in FREQUENT) or "Normal ECG"
        for e in ids
    ]
    labels = pd.DataFrame({"ecg_id": ids, "ecg_type": ecg_type, "diagnosis": report, "translated_diagnosis": report})
    has_shd = rng.random(n_ecgs) < 0.4
    findings = pd.DataFrame({c: rng.random(n_ecgs) < 0.12 for c in SHD_FINDINGS})
    labels["echonext_shd_binary"] = np.where(has_shd, findings.any(axis=1).astype(float), np.nan)
    for c in SHD_FINDINGS:
        labels[c] = np.where(has_shd, findings[c].astype(float), np.nan)
    for c, (lo, hi, dec) in SHD_VALUES.items():
        recorded = has_shd & (rng.random(n_ecgs) < 0.7)
        labels[c] = np.where(recorded, np.round(rng.uniform(lo, hi, n_ecgs), dec), np.nan)
    ef = np.where(rng.random(n_ecgs) < 0.35, np.round(rng.uniform(10, 75, n_ecgs)), np.nan)
    labels["deepecho_Visually_Estimated_EF"] = ef
    labels["lvef_category"] = [None if np.isnan(v) else _lvef_category(v) for v in ef]
    has_acs = rng.random(n_ecgs) < 0.25
    severity = np.where(has_acs, rng.choice(SEVERITIES, n_ecgs), None)
    labels["acs_condition_severity"] = severity
    labels["acs_condition_is_acute"] = np.where(has_acs, _binary(np.isin(severity, ACS_ACUTE_CONDITIONS)), np.nan)
    labels["acs_pci_regions"] = [
        None if s is None else (str([str(rng.choice(SEGMENTS))]) if s in ACS_ACUTE_CONDITIONS or "PCI" in s else "[]")
        for s in severity
    ]
    # release rule: new-onset AF only, so no AF-risk label when AF is on the ECG
    has_af = (rng.random(n_ecgs) < 0.45) & (dx["Afib"].to_numpy() == 0)
    af2 = rng.random(n_ecgs) < 0.1
    af5 = af2 | (rng.random(n_ecgs) < 0.08)
    labels["afib_label_2y"] = np.where(has_af, af2.astype(str), None)
    labels["afib_label_5y"] = np.where(has_af, af5.astype(str), None)
    labels["GT_Afib"] = dx["Afib"].to_numpy()
    labels = pd.concat([labels, dx.reset_index(drop=True)], axis=1)

    meta.to_csv(out / "metadata.csv", index=False)
    labels.to_csv(out / "labels.csv", index=False)
    (out / "label_vocabulary.json").write_text(vocabulary.read_text())
    table = generator_input(out)
    pairs = pd.DataFrame(build_pairs(table, seed), columns=["ecg_id", "prompt", "prompt_category", "generated_answer"])
    pairs.insert(0, "qa_id", [f"QA_{i:07d}" for i in range(1, len(pairs) + 1)])
    pairs[["qa_id", "ecg_id", "prompt_category", "prompt", "generated_answer"]].to_parquet(
        out / "qa_pairs.parquet", index=False
    )
    files = ["label_vocabulary.json", "labels.csv", "metadata.csv", "qa_pairs.parquet"]
    sums = "".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in files)
    (out / "SHA256SUMS.txt").write_text(sums)
