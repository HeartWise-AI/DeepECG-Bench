# DeepECG-Bench evaluation harness

Scores models on the DeepECG-Bench release (MHI 12-lead ECGs, v1.0.0): 77 diagnoses, ECG biomarkers and
question answering, with patient-level bootstrap confidence intervals. The data itself is distributed separately
(PhysioNet, credentialed access); this repository holds no patient data.

```bash
pip install -e .
deepecg-bench selftest --release /path/to/release_v1.0.0          # ground truth must score 1.0 everywhere
deepecg-bench evaluate --release /path/to/release_v1.0.0 --name my_model \
    --predictions predictions.parquet --answers answers.parquet --out results/my_model \
    --labeler /path/to/Bert_diagnosis2classification_En_Fr                # optional, Track E labeler F1
deepecg-bench table   --results results/*/ --out table.md          # models x tasks
deepecg-bench compare --a results/model_a --b results/model_b       # paired bootstrap differences
```

## Submission files
- `predictions.parquet` - one row per ECG and output head: `ecg_id`, `head`, `value` (probability or number)
  - `dx:<class name>` for each of the 77 classes (names as in `label_vocabulary.json`)
  - `shd`, `lvef_le40`, `acco`, `afib_2y`, `afib_5y` (probabilities); `lvef_pct` (LVEF in %)
- `answers.parquet` - one row per question: `qa_id`, `answer_text`

A submission may cover some tasks only. Within a scored QA category every question counts; a missing or unreadable
answer scores 0.

## Tasks (`src/deepecg_bench/tasks_v1.yaml`, hashed into every result)
| Track | Task | Primary metric |
|---|---|---|
| A | 77 diagnostic classes | macro-AUROC over classes with >= 20 positive and >= 20 negative ECGs |
| B | structural heart disease, LVEF <= 40 %, acute coronary occlusion, incident AFib 2 y / 5 y | AUROC (+ AUPRC); LVEF MAE |
| C | closed questions (13 categories) | item score per category; macro over categories with >= 30 questions |
| D | structured JSON interpretation | micro-F1 over (key, label) pairs of the requested keys |
| E | free-text interpretation | BERT-labeler F1: labels read from the generated report vs the released labels (needs `--labeler`); concept micro-F1 between the generated and the reference report |

Models that only produce text get Track B scores from their answers to the matching questions ("text readout").
Thresholds for decision metrics must be fixed without the release; nothing is tuned on it.

### How answers are read
Parsers are strict (`parsers.py`). Yes/No questions are judged on the leading Yes/No; when the reference also names
findings, the score is the concept F1 within the question's subject (`concepts.py`). LVEF answers must be within
5 points; AFib risk is low / moderate / high; acute occlusion is judged on yes/no, with completeness and culprit as
secondary scores; JSON answers are compared by canonical class name over the requested keys.

Stored LVEF values carry float noise (e.g. 40.000001). LVEF thresholds compare at one decimal, so 40.000001 counts
as 40 % and LVEF <= 40 % has 538 positive ECGs.

### Report labeler (Track E)
`heartwise/Bert_diagnosis2classification_En_Fr` (Hugging Face, public) reads the generated report and returns the 77
classes, with the per-class thresholds in `labeler_thresholds.json`. Its labels are compared with the released
labels over 73 classes (Sinusal, Regular, Monomorph and no_qrs are on almost every ECG and are left out); micro-F1 is
primary, macro-F1 over classes with >= 20 positive ECGs and F1 against the labeler's reading of the reference answer
are secondary. On the French reports the labeler reproduces the released labels (micro-F1 0.978). The reference
answers to the report question name the main diagnoses, not every descriptive finding, and score 0.788.

## Statistics
One matrix of patient draws (seed in `tasks_v1.yaml`, 1,000 replicates) is shared by every task and model, so the
confidence intervals are patient-level and differences between models are paired. Intervals are percentile intervals.
Subgroups and sensitivity analyses score `Release.subset(...)` with the same draws, so they stay paired with the main
analysis.

## Rules
- Do not train or tune on the release. Report the training data of every model and its patient overlap with the
  release (the release ECGs are the test split of their source; no patient has ECGs in any training split).
- Results are only comparable when `gt_hash` and `tasks_hash` match.
