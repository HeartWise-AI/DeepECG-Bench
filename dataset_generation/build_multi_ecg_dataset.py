#!/usr/bin/env python3
"""Build a multi-ECG (temporally-nearby) context dataset for LVEF / AFIB / ACS.

For each clinical anchor event we bundle the patient's temporally-nearby ECGs
(causal / pre-anchor windows) and emit a single training row whose answer states
"I analyzed X ECGs ...". We also emit adversarial rows: no-ECG refusals,
off-topic refusals, and count-mismatch traps.

Windows (per user spec):
  LVEF : [anchor-91d, anchor]   anchor = deepecho_TTE_StudyDate
  AFIB : [anchor-365d, anchor]  anchor = the labeled ECG (afib_label_2y/5y)
  ACS  : labeled ECG strictly within +-2h of acs_ANGIO_TIME; context out to -24h

Output columns are consumed by ECGClinicalReportDataset (medgemma/instruct mode):
  prompt, generated_answer, prompt_category, waveform_path_psa (anchor, back-compat),
  signal_paths (list[str]), ecg_count (int, true # spliced), window_count,
  anchor_idx, ecg_rel_times (list[str]), claimed_count, deepecho_Visually_Estimated_EF,
  split.

Design doc: analysis/multi_ecg_dataset_design.md
"""
import argparse
import hashlib
import os
import random
from typing import List

import numpy as np
import pandas as pd

META = "/media/data1/muse_ge/ECG_ad20241231_metadata.v1.6._with_translation_ROXs42Bb.cleaned.parquet"
GT = "/media/data1/muse_ge/ECG_ad20241231_gt_labels_v1.6.parquet"

DAY = np.timedelta64(1, "D")
HOUR = np.timedelta64(1, "h")


def _rel(delta: np.timedelta64) -> str:
    """Human-readable signed delta vs anchor (negative = before)."""
    secs = delta / np.timedelta64(1, "s")
    if secs == 0:
        return "index"
    sign = "-" if secs < 0 else "+"
    a = abs(secs)
    if a >= 86400:
        return f"{sign}{a/86400:.0f}d"
    if a >= 3600:
        return f"{sign}{a/3600:.0f}h"
    return f"{sign}{a/60:.0f}min"


def patient_split(pid) -> str:
    """Deterministic patient-level split: ~10% test. Build now; refine later."""
    h = hashlib.md5(str(pid).encode()).hexdigest()
    return "test" if int(h, 16) % 10 == 0 else "train"


def load_merged(limit_rows: int | None) -> pd.DataFrame:
    print(f"[load] metadata cols from {META}")
    m = pd.read_parquet(META, columns=["npy_path", "PatientID", "ecg_timestamp"])
    gt_cols = [
        "npy_path", "waveform_path_psa",
        "deepecho_Visually_Estimated_EF", "deepecho_TTE_StudyDate",
        "acs_condition_severity", "acs_pci_regions", "acs_ANGIO_TIME", "acs_time_diff",
        "afib_label_2y", "afib_label_5y",
    ]
    print(f"[load] gt cols from {GT}")
    g = pd.read_parquet(GT, columns=gt_cols)
    df = m.merge(g, on="npy_path", how="inner")
    df = df[df["PatientID"].notna() & df["waveform_path_psa"].notna()].copy()
    df["ts"] = pd.to_datetime(df["ecg_timestamp"], errors="coerce")
    df = df[df["ts"].notna()].copy()
    df = df.sort_values(["PatientID", "ts"]).drop_duplicates(["PatientID", "ts"], keep="first")
    if limit_rows:
        # keep whole patients up to ~limit_rows for speed
        df = df.head(limit_rows).copy()
    print(f"[load] merged rows={len(df):,}  patients={df['PatientID'].nunique():,}")
    return df


def build_patient_pools(df: pd.DataFrame):
    """pid -> (ts_array np.datetime64[ns], path_array np.ndarray[str])"""
    pools = {}
    for pid, sub in df.groupby("PatientID", sort=False):
        ts = sub["ts"].values.astype("datetime64[ns]")
        pools[pid] = (ts, sub["waveform_path_psa"].values)
    return pools


def gather(pool, anchor_ts, win, cap, force_anchor_within=None):
    """Return (paths, rel_times, anchor_idx, window_count) for one event, or None."""
    ts, paths = pool
    lo = anchor_ts - win
    sel = (ts >= lo) & (ts <= anchor_ts + (force_anchor_within or np.timedelta64(0, "s")))
    idx = np.nonzero(sel)[0]
    if idx.size == 0:
        return None
    window_count = int(idx.size)
    # nearest-to-anchor first, cap
    order = idx[np.argsort(np.abs((ts[idx] - anchor_ts) / np.timedelta64(1, "s")))][:cap]
    order = order[np.argsort(ts[order])]  # chronological for rendering
    chosen_ts = ts[order]
    chosen_paths = [str(p) for p in paths[order]]
    # dedup identical paths, keep order
    seen, dp, dts = set(), [], []
    for p, t in zip(chosen_paths, chosen_ts):
        if p in seen:
            continue
        seen.add(p)
        dp.append(p)
        dts.append(t)
    rels = [_rel(np.timedelta64(t - anchor_ts)) for t in dts]
    anchor_idx = int(np.argmin([abs((t - anchor_ts) / np.timedelta64(1, "s")) for t in dts]))
    return dp, rels, anchor_idx, window_count


# ---------------- prompts / answers ----------------
LVEF_Q = ["What is the patient's left ventricular ejection fraction?",
          "What is the LVEF based on echocardiography?", "What is the ejection fraction?"]
AFIB_Q = ["What is the patient's risk of developing atrial fibrillation?",
          "Is this patient at risk for incident AFib?",
          "What is the likelihood of developing AFib in the next 2-5 years?"]
ACS_Q = ["Is there evidence of an acute coronary occlusion? If present, state completeness and the likely culprit artery.",
         "Does this patient have an acute coronary syndrome? If so, which vessel is the culprit?"]
OFFTOPIC = ["What is the capital of France?", "Write a python function to sort a list.",
            "What's the weather today?", "Who won the world cup in 2018?"]


def header(n, task, rels, show_n=True):
    rl = ", ".join(f"ECG {i+1}: {r}" for i, r in enumerate(rels))
    ntxt = f"{n}" if show_n else "several"
    word = "ECGs" if not show_n else _ecg_word(n)
    if task == "lvef":
        return f"Here {'is' if show_n and n == 1 else 'are'} {ntxt} {word} from this patient recorded in the 3 months before the echocardiogram ({rl}). Using {'it' if show_n and n == 1 else 'all of them'}, "
    if task == "afib_risk":
        return f"Below {'is' if show_n and n == 1 else 'are'} {ntxt} {word} acquired over the year before the index date ({rl}). Considering this serial recording, "
    return f"You are given {ntxt} {word} obtained in the 24h up to angiography ({rl} relative to angiography). Reviewing the serial tracings, "


def preamble(n, task):
    if n <= 1:
        return ""
    if task == "lvef":
        return f"I analyzed {n} ECGs acquired within 3 months before the echocardiogram. "
    if task == "afib_risk":
        return f"I analyzed {n} ECGs spanning roughly one year, improving rhythm capture for paroxysmal events. "
    return f"I analyzed {n} ECGs from the time leading up to angiography, allowing comparison of evolving ST changes. "


def lvef_ans(ef):
    ef = int(round(float(ef)))
    cat = "reduced" if ef < 40 else ("mildly reduced" if ef < 50 else "preserved")
    return f"The left ventricular ejection fraction is {ef}% ({cat})."


def afib_ans(l2, l5):
    if bool(l2):
        risk = "high risk"
    elif bool(l5):
        risk = "moderate risk"
    else:
        risk = "low risk"
    return f"This patient is at {risk} of developing atrial fibrillation."


def _ecg_word(n: int) -> str:
    return "ECG" if int(n) == 1 else "ECGs"


# Cath-lab vessel codes (French MHI nomenclature) -> full anatomical artery names.
# Keys are the region string with any trailing segment numeral removed, upper-cased.
ARTERY_CODE_MAP = {
    "IVA": "left anterior descending artery",
    "CD": "right coronary artery",
    "CX": "left circumflex artery",
    "MARGINALE": "obtuse marginal artery",
    "DIAGONALE": "diagonal artery",
    "TRONC COMMUN": "left main coronary artery",
    "SAPHÈNE OU MAMMAIRE": "bypass graft (saphenous vein or mammary)",
    "IVP": "posterior descending artery",
    "BISSECTRICE": "ramus intermedius",
    "RVP": "posterolateral branch",
    "RVG": "posterolateral branch",
    "LVP": "left posterolateral branch",
    "SEPTALE": "septal branch",
    "MARGINAL DT": "acute marginal artery",
    # short-code aliases (harmless fallbacks)
    "TC": "left main coronary artery",
    "MG": "obtuse marginal artery",
    "DIAG": "diagonal artery",
}


def _vessel_name(region: str) -> str:
    """Map one region code (e.g. 'IVA II') to a full artery name, dropping the segment numeral."""
    import re
    raw = str(region).strip()
    # strip a trailing segment marker: roman numeral or digit (e.g. 'CD I', 'IVA 2')
    code = re.sub(r"\s+(?:[IVXLC]+|\d+)\s*$", "", raw).strip()
    return ARTERY_CODE_MAP.get(code.upper(), raw)


def _fmt_culprit(pci) -> str:
    """Render acs_pci_regions as prose with full artery names, merging segments.

    e.g. ['CD I', 'IVA I', 'IVA II'] -> 'right coronary artery and left anterior descending artery'.
    """
    import ast
    val = pci
    if isinstance(val, np.ndarray):
        val = val.tolist()
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                val = ast.literal_eval(s)
            except Exception:
                val = s
    if isinstance(val, (list, tuple)):
        regions = [str(x).strip() for x in val if str(x).strip() and str(x).strip().lower() != "nan"]
    else:
        s = str(val).strip()
        if s.lower() in ("nan", "none", "[]", ""):
            return ""
        regions = [s]
    # map to full names + dedup preserving order (merges 'IVA I'/'IVA II' -> one LAD)
    names: list[str] = []
    for r in regions:
        nm = _vessel_name(r)
        if nm and nm not in names:
            names.append(nm)
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def clinical_only(ans: str) -> str:
    """Strip a leading 'I analyzed N ECGs ...' preamble, leaving the clinical statement."""
    if ans.startswith("I analyzed"):
        parts = ans.split(". ", 1)
        return parts[1] if len(parts) > 1 else ans
    return ans


def acs_ans(sev, pci):
    sev = str(sev) if pd.notna(sev) else "no acute coronary occlusion"
    culprit_txt = _fmt_culprit(pci)
    culprit = f" The likely culprit territory is {culprit_txt}." if culprit_txt else ""
    return f"Findings: {sev}.{culprit}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="/volume/ECG_tokenizer/output/multi_ecg")
    ap.add_argument("--max_per_task", type=int, default=4000)
    ap.add_argument("--limit_rows", type=int, default=400000, help="cap merged rows for speed (0=all)")
    ap.add_argument("--cap", type=int, default=8)
    ap.add_argument("--adv_frac", type=float, default=0.13)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    df = load_merged(args.limit_rows or None)
    pools = build_patient_pools(df)
    rows: List[dict] = []

    def add(prompt, answer, cat, paths, rels, anchor_idx, window_count, claimed=None, ef=np.nan):
        n = len(paths)
        rows.append({
            "prompt": prompt,
            "generated_answer": answer,
            "prompt_category": cat,
            "waveform_path_psa": paths[anchor_idx] if paths else None,
            "signal_paths": list(paths),
            "ecg_count": n,
            "window_count": int(window_count),
            "anchor_idx": int(anchor_idx) if paths else -1,
            "ecg_rel_times": list(rels),
            "claimed_count": int(claimed if claimed is not None else n),
            "deepecho_Visually_Estimated_EF": float(ef) if pd.notna(ef) else np.nan,
        })

    # ---------- LVEF ----------
    lv = df[df["deepecho_Visually_Estimated_EF"].between(10, 75) & df["deepecho_TTE_StudyDate"].notna()].copy()
    lv["anchor"] = pd.to_datetime(lv["deepecho_TTE_StudyDate"], errors="coerce")
    lv = lv[lv["anchor"].notna()].drop_duplicates(["PatientID", "anchor"])
    lv = lv.sample(min(len(lv), args.max_per_task), random_state=args.seed)
    nlv = 0
    for r in lv.itertuples():
        g = gather(pools[r.PatientID], np.datetime64(r.anchor), 91 * DAY, args.cap)
        if not g:
            continue
        paths, rels, ai, wc = g
        show_n = len(paths) == 1 or random.random() > 0.4
        q = random.choice(LVEF_Q)
        prompt = header(len(paths), "lvef", rels, show_n) + q
        ans = preamble(len(paths), "lvef") + lvef_ans(r.deepecho_Visually_Estimated_EF)
        add(prompt, ans, "lvef", paths, rels, ai, wc, ef=r.deepecho_Visually_Estimated_EF)
        nlv += 1
    print(f"[lvef] {nlv} multi/positive rows")

    # ---------- AFIB ----------
    af = df[df["afib_label_2y"].notna() | df["afib_label_5y"].notna()].copy()
    af = af.sample(min(len(af), args.max_per_task), random_state=args.seed)
    naf = 0
    for r in af.itertuples():
        g = gather(pools[r.PatientID], np.datetime64(r.ts), 365 * DAY, args.cap)
        if not g:
            continue
        paths, rels, ai, wc = g
        show_n = len(paths) == 1 or random.random() > 0.4
        prompt = header(len(paths), "afib_risk", rels, show_n) + random.choice(AFIB_Q)
        ans = preamble(len(paths), "afib_risk") + afib_ans(r.afib_label_2y, r.afib_label_5y)
        add(prompt, ans, "afib_risk", paths, rels, ai, wc)
        naf += 1
    print(f"[afib] {naf} rows")

    # ---------- ACS (anchor +-2h, context -24h) ----------
    ac = df[df["acs_condition_severity"].notna() & df["acs_ANGIO_TIME"].notna()].copy()
    ac["anchor"] = pd.to_datetime(ac["acs_ANGIO_TIME"], errors="coerce")
    ac = ac[ac["anchor"].notna()].drop_duplicates(["PatientID", "anchor"])
    ac = ac.sample(min(len(ac), args.max_per_task), random_state=args.seed)
    nac = 0
    for r in ac.itertuples():
        anchor = np.datetime64(r.anchor)
        # require an ECG within +-2h of angiography
        ts, _ = pools[r.PatientID]
        if not np.any(np.abs((ts - anchor) / HOUR) <= 2):
            continue
        g = gather(pools[r.PatientID], anchor, 24 * HOUR, args.cap, force_anchor_within=2 * HOUR)
        if not g:
            continue
        paths, rels, ai, wc = g
        show_n = len(paths) == 1 or random.random() > 0.4
        prompt = header(len(paths), "acs_severity", rels, show_n) + random.choice(ACS_Q)
        ans = preamble(len(paths), "acs_severity") + acs_ans(r.acs_condition_severity, r.acs_pci_regions)
        add(prompt, ans, "acs_severity", paths, rels, ai, wc)
        nac += 1
    print(f"[acs] {nac} rows")

    n_pos = len(rows)
    # ---------- adversarial ----------
    n_adv = int(n_pos * args.adv_frac / max(1e-9, (1 - args.adv_frac)))
    pos_with_ecg = [r for r in rows if r["ecg_count"] >= 1]
    # (a) count-mismatch: claim a wrong number, answer corrects to true N
    n_cm = n_adv // 2
    for r in random.sample(pos_with_ecg, min(n_cm, len(pos_with_ecg))):
        true_n = r["ecg_count"]
        fake = true_n + random.choice([-1, 1, 2]) if true_n > 1 else true_n + random.choice([1, 2])
        fake = max(1, fake)
        rels = r["ecg_rel_times"]
        rl = ", ".join(f"ECG {i+1}: {x}" for i, x in enumerate(rels))
        prompt = f"Here are {fake} {_ecg_word(fake)} from this patient ({rl}). How many ECGs did you actually receive, and what do they show?"
        ans = (f"I see {true_n} {_ecg_word(true_n)}, not {fake}. "
               f"Based on the {true_n} {_ecg_word(true_n)} available: {clinical_only(r['generated_answer'])}")
        add(prompt, ans, "count_mismatch", r["signal_paths"], rels, r["anchor_idx"], r["window_count"], claimed=fake)
    # (b) no-ECG refusal
    n_no = n_adv - n_cm
    for _ in range(n_no // 2):
        q = random.choice(LVEF_Q + AFIB_Q + ACS_Q)
        add(q, "I don't see an ECG to analyze. Please provide a 12-lead ECG waveform and I can assess it.",
            "no_ecg_refusal", [], [], -1, 0, claimed=0)
    # (c) off-topic refusal
    for _ in range(n_no - n_no // 2):
        add(random.choice(OFFTOPIC),
            "I'm an ECG analysis assistant and can't help with that. I can interpret ECGs and answer cardiology questions.",
            "offtopic_refusal", [], [], -1, 0, claimed=0)

    out = pd.DataFrame(rows)
    out["split"] = out["waveform_path_psa"].map(  # patient via df lookup below
        lambda p: None)
    # assign split by patient of anchor path; refusal rows -> random patient hash on prompt
    path2pid = dict(zip(df["waveform_path_psa"], df["PatientID"]))
    def row_split(rr):
        pid = path2pid.get(rr["waveform_path_psa"]) if rr["waveform_path_psa"] else None
        key = pid if pid is not None else rr["prompt"]
        return patient_split(key)
    out["split"] = out.apply(row_split, axis=1)

    out = out.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    train = out[out["split"] == "train"].reset_index(drop=True)
    val = out[out["split"] == "test"].reset_index(drop=True)
    # ensure a small val even if hash skew
    if len(val) < 32 and len(train) > 64:
        val = train.tail(64).reset_index(drop=True)
        train = train.head(len(train) - 64).reset_index(drop=True)

    tp = os.path.join(args.out_dir, "multi_ecg_train.parquet")
    vp = os.path.join(args.out_dir, "multi_ecg_val.parquet")
    train.to_parquet(tp, index=False)
    val.to_parquet(vp, index=False)
    print(f"\n[done] total={len(out)}  train={len(train)}  val={len(val)}")
    print("[cats]\n" + out["prompt_category"].value_counts().to_string())
    print("[ecg_count dist]\n" + out["ecg_count"].value_counts().sort_index().to_string())
    print(f"[out] {tp}\n[out] {vp}")
    # show one example per category
    for c in out["prompt_category"].unique():
        ex = out[out["prompt_category"] == c].iloc[0]
        print(f"\n--- {c} (ecg_count={ex['ecg_count']}, claimed={ex['claimed_count']}) ---")
        print("Q:", ex["prompt"][:240])
        print("A:", ex["generated_answer"][:240])


if __name__ == "__main__":
    main()
