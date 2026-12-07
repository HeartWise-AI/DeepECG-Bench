"""Build a QA layer for every ECG of a cohort with a fixed, deterministic question rule.

Unlike generate_train_test_datasets.py (weighted candidates, top-N per ECG, stratified ECG sampling), every ECG gets:
  - one free-text interpretation question,
  - one JSON interpretation question,
  - one ECG-classification question,
  - one diagnostic-category question: a seeded random choice among the ECG's active categories (rhythm,
    conduction, chamber enlargement, pericarditis, infarction/ischemia, other); rhythm when none is active,
  - one question for each outcome label the ECG has: structural heart disease, LVEF, ACS severity, AFib risk, and
    culprit artery for acute occlusions with recorded PCI regions (an empty list has no answer target, as in
    ECGPromptMaker.has_valid_pci_regions).
The question template is drawn from the prompt maker's built-in template lists (the templates of the QA test sets;
the expanded paraphrase file prompt_variations.json is for training and is not loaded) with a random generator
seeded by (seed, ECG name, category), so the result does not depend on row order. Answers come from ECGAnswerGenerator with
canonical answers (no random answer variations), as in regenerate_qa.py.

Input: one row per ECG with the columns of the QA test parquets (labels, report text, measurements, `dataset`,
`waveform_name`). Output: one row per QA pair = input columns + prompt, prompt_category, generated_answer.

Usage:
  python -m deepecg_bench.qagen.build_full_test_qa \
      --input ECGS.parquet --output QA.parquet [--seed 20261103] [--workers 16]
"""
import argparse
import hashlib
import multiprocessing as mp
import os
import random
import sys
import time

import pandas as pd  # noqa: E402
from .ecg_answer_generator import ECGAnswerGenerator  # noqa: E402
from . import ecg_prompt_maker  # noqa: E402
from .ecg_prompt_maker import ECGPromptMaker, PROMPT_TEXT_FIXES, QAFeatureFlags  # noqa: E402

CATEGORY_PRIORITY = ["INFARCT, ISCHEMIA", "RHYTHM", "CONDUCTION", "CHAMBER ENLARGEMENT", "PERICARDITIS", "OTHER"]
_MAKER, _GEN, _FLAGS, _SEED = None, None, None, None


def _rng(seed, ecg_name, category):
    digest = hashlib.sha256(f"{seed}|{ecg_name}|{category}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def _available(row, col):
    return col in row.index and pd.notna(row.get(col))


def select_prompts(maker, row, flags, seed):
    """Fixed question rule for one ECG: list of (prompt, prompt_category)."""
    name = str(row.get("waveform_name"))
    pick = lambda options, category: _rng(seed, name, category).choice(options)
    out = [(pick(maker.interpretation_prompts, "interpretation"), "interpretation")]
    keys = list(maker._json_base_keys) + (["heart_rate_bpm"] if flags.has_heart_rate else []) + ["ecg_classification"]
    out.append((pick(maker.json_prompts, "json_interpretation").format(keys=", ".join(keys)), "json_interpretation"))
    out.append((pick(maker.classification_prompts, "classification"), "classification"))
    active = maker.determine_active_categories(row)
    ordered = [c for c in CATEGORY_PRIORITY if c in active and c in maker.category_specific_prompts]
    category = _rng(seed, name, "diagnostic_category").choice(ordered) if ordered else "RHYTHM"
    label = "category_" + category.lower().replace(" ", "_").replace(",", "")
    out.append((pick(maker.category_specific_prompts[category], label), label))
    if _available(row, "echonext_shd"):
        out.append((pick(maker.structural_heart_disease_prompts, "structural_heart_disease"), "structural_heart_disease"))
    if _available(row, "deepecho_Visually_Estimated_EF"):
        out.append((pick(maker.lvef_prompts, "lvef"), "lvef"))
    if _available(row, "acs_condition_severity"):
        from .constants import ACS_ACUTE_CONDITIONS
        out.append((pick(maker.acs_severity_prompts, "acs_severity"), "acs_severity"))
        regions = str(row.get("acs_pci_regions")).strip() if _available(row, "acs_pci_regions") else ""
        if row.get("acs_condition_severity") in ACS_ACUTE_CONDITIONS and len(regions) > 2 and regions != "[]":
            out.append((pick(maker.culprit_artery_prompts, "culprit_artery"), "culprit_artery"))
    if _available(row, "afib_label_2y") and _available(row, "afib_label_5y"):
        out.append((pick(maker.afib_risk_prompts, "afib_risk"), "afib_risk"))
    return [(PROMPT_TEXT_FIXES.get(p, p), c) for p, c in out]


def builtin_prompt_maker():
    """ECGPromptMaker with its built-in template lists only (no training paraphrase file)."""
    loader = ecg_prompt_maker.get_prompt_variations
    ecg_prompt_maker.get_prompt_variations = lambda: {}
    try:
        return ECGPromptMaker(dataset="mhi")
    finally:
        ecg_prompt_maker.get_prompt_variations = loader


def _init(flags, seed):
    global _MAKER, _GEN, _FLAGS, _SEED
    _MAKER, _FLAGS, _SEED = builtin_prompt_maker(), flags, seed
    _GEN = ECGAnswerGenerator(language="en", dataset="mhi", qa_feature_flags=flags)
    _GEN._answer_variations = {}  # canonical answers (no random prefix diversification)


def _work(rec):
    row = pd.Series(rec)
    pairs = []
    for prompt, category in select_prompts(_MAKER, row, _FLAGS, _SEED):
        q = dict(rec, prompt=prompt, prompt_category=category, generated_answer="")
        try:
            answer = _GEN.generate_answer(pd.Series(q))
        except Exception as e:  # recorded, never silently dropped
            answer = f"__ERROR__:{type(e).__name__}:{e}"
        pairs.append((rec["waveform_name"], prompt, category, answer))
    return pairs


def build(inp, outp, seed=20261103, workers=16):
    t0 = time.time()
    df = pd.read_parquet(inp)
    assert df.waveform_name.is_unique, "one row per ECG expected"
    flags = QAFeatureFlags.detect(df)
    recs = df.to_dict("records")
    rows = []
    with mp.get_context("fork").Pool(workers, initializer=_init, initargs=(flags, seed)) as pool:
        for i, pairs in enumerate(pool.imap(_work, recs, chunksize=500)):
            rows.extend(pairs)
            if (i + 1) % 50000 == 0:
                print(f"[qa] {i + 1:,}/{len(recs):,} ECGs, {len(rows):,} pairs ({time.time() - t0:.0f}s)", flush=True)
    qa = pd.DataFrame(rows, columns=["waveform_name", "prompt", "prompt_category", "generated_answer"])
    qa = df.merge(qa, on="waveform_name", how="right", validate="one_to_many")
    err = int(qa.generated_answer.astype(str).str.startswith("__ERROR__").sum())
    qa.to_parquet(outp, index=False)
    print(f"[done] {len(df):,} ECGs -> {len(qa):,} pairs, errors {err} ({time.time() - t0:.0f}s)", flush=True)
    return err


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=20261103)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    sys.exit(1 if build(a.input, a.output, a.seed, a.workers) else 0)
