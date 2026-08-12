"""Regenerate the `generated_answer` column of an already-built QA parquet with the fixed
answer generator + label remediation. Mirrors generate_answers_for_dataset but operates on an
existing parquet (same rows/prompts/waveforms), so it is a faithful, row-for-row regeneration.

Usage:
  PYTHONPATH=/volume/ECG_tokenizer python regenerate_qa.py --input IN.parquet --output OUT.parquet [--workers 16]
"""
import argparse, os, sys, time, random
sys.path.insert(0, "/volume/ECG_tokenizer")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import multiprocessing as mp
from ecg_answer_generator import ECGAnswerGenerator
from ecg_prompt_maker import QAFeatureFlags
from label_remediation import remediate_labels

_GEN, _FLAGS = {}, None

def _init(flags, datasets):
    global _GEN, _FLAGS
    _FLAGS = flags
    random.seed(42)
    for ds in datasets:
        g = ECGAnswerGenerator(language='en', dataset=ds, qa_feature_flags=flags)
        g._answer_variations = {}  # deterministic canonical answers (no random prefix diversification)
        _GEN[ds] = g

def _work(item):
    i, rec = item
    rec['generated_answer'] = ''
    g = _GEN.get(str(rec.get('dataset'))) or next(iter(_GEN.values()))
    try:
        return i, g.generate_answer(pd.Series(rec))
    except Exception as e:
        return i, f"__ERROR__:{type(e).__name__}:{e}"

def regenerate(inp, outp, workers=16, chunk_rows=200000):
    t0 = time.time()
    df = pd.read_parquet(inp)
    n = len(df)
    print(f"[load] {n} rows, {df.shape[1]} cols from {inp}", flush=True)
    df, st = remediate_labels(df)
    print(f"[remediate] {st}", flush=True)
    flags = QAFeatureFlags.detect(df)
    datasets = list(df['dataset'].astype(str).unique())
    out = [None] * n
    ctx = mp.get_context('fork')
    with ctx.Pool(workers, initializer=_init, initargs=(flags, datasets)) as pool:
        for start in range(0, n, chunk_rows):
            sub = df.iloc[start:start+chunk_rows]
            recs = list(enumerate(sub.to_dict('records'), start))
            for i, ans in pool.imap_unordered(_work, recs, chunksize=2000):
                out[i] = ans
            print(f"[regen] {min(start+chunk_rows, n)}/{n}  ({time.time()-t0:.0f}s)", flush=True)
    df['generated_answer'] = out
    err = sum(1 for x in out if isinstance(x, str) and x.startswith('__ERROR__'))
    df.to_parquet(outp, index=False)
    print(f"[done] wrote {outp}  rows={n} errors={err}  ({time.time()-t0:.0f}s)", flush=True)
    return err

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    sys.exit(1 if regenerate(a.input, a.output, a.workers) else 0)
