# Tasks, scoring and statistics

The task definitions are in `src/deepecg_bench/tasks.yaml`. They were fixed before any model was scored. The SHA-256
of their parsed content (`tasks_hash`) and of the released ground-truth files (`gt_hash`) are written into every
result; results with different hashes are never combined or compared.

## Tracks

| Track | Task | Primary metric | Secondary |
|---|---|---|---|
| A | 77 diagnostic classes (`dx:` heads) | macro-AUROC over classes with at least 20 positive and 20 negative ECGs | macro-AUPRC; per-category macros; per-class results |
| B | structural heart disease, LVEF of 40% or less, acute coronary occlusion, incident AF at 2 and 5 years | AUROC | AUPRC; LVEF mean absolute error (`lvef_pct`) |
| C | closed questions | item score per question type | macro over types with at least 30 questions |
| D | structured JSON interpretation | micro-F1 over (key, label) pairs of the requested keys | heart rate within 5 bpm; ECG class |
| E | free-text interpretation | report-labeler F1 against the released labels | concept F1 against the reference answer |

Models that answer only in text get Track B scores from their answers to the matching questions (text readout); an
unreadable answer is placed on the wrong side of every threshold.

## How answers are read

The parsers (`parsers.py`) are strict and deterministic:

- yes/no questions are judged on the leading Yes or No; when the reference also names findings, the score is the
  concept F1 within the subject of the question (`concepts.py`);
- LVEF answers must be within 5 points of the reference; AF risk is low, moderate or high;
- acute occlusion is judged on yes/no, with completeness and the culprit segment as secondary scores;
- JSON answers are compared by canonical class name over the requested keys.

Stored LVEF values carry floating-point noise (for example 40.000001), so the LVEF threshold compares values at one
decimal.

## Report labeler (Track E)

`heartwise/Bert_diagnosis2classification_En_Fr` (Hugging Face) reads the generated report and returns the 77 classes,
with the per-class thresholds in `labeler_thresholds.json`. Sinusal, Regular, Monomorph and no_qrs are present on
almost every ECG and are left out. Install with `pip install deepecg-bench[labeler]` and pass `--labeler DIR`.

## Statistics

One matrix of patient-level bootstrap draws (1,000 replicates, seed in `tasks.yaml`) is shared by every task and
model. Intervals are 95% percentile intervals; differences between models are paired. Subgroups score a subset of the
release with the same draws, so they stay paired with the main analysis. `deepecg-bench selftest` checks that the
ground truth submitted as a model scores perfectly and that shuffled labels score at chance.
