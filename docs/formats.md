# Submission formats

A submission is one or two files. Parquet or CSV (the file name ending decides). Check them with
`deepecg-bench validate` before scoring or submitting.

## predictions (per-ECG outputs)

| column | type | meaning |
|---|---|---|
| `ecg_id` | string | ECG identifier, `ECG_` followed by 6 digits |
| `head` | string | output head (below) |
| `value` | number | finite score; for probability heads, a higher value means the condition is more likely |

One row per ECG and head. Heads:

| head | task | coverage |
|---|---|---|
| `dx:<class>` (77 heads, class names as in `label_vocabulary.json`) | Track A, diagnostic classes | every ECG |
| `shd` | structural heart disease | every ECG (scored on ECGs with the label) |
| `lvef_le40` | LVEF of 40% or less | every ECG |
| `lvef_pct` | LVEF in % (used for LVEF of 40% or less when `lvef_le40` is absent, and for the LVEF error) | every ECG |
| `aco` | acute coronary occlusion (`acco` is accepted as the old name) | every ECG |
| `afib_2y`, `afib_5y` | incident atrial fibrillation within 2 / 5 years | every ECG |

The scorer uses only the labelled ECGs of each task, but submissions should cover every ECG: which ECGs have a label
is part of the restricted-access data.

## answers (question answering)

| column | type | meaning |
|---|---|---|
| `qa_id` | string | question identifier, `QA_` followed by 7 digits |
| `answer_text` | string | the model's answer, as scored |

One row per question. A question type is scored when at least one of its questions is answered; within a scored type,
an unanswered or unreadable question scores 0. Named question sets (for example `generative_1k`, the 5,497 questions
of the 1,000-ECG generative set) are checked with `deepecg-bench validate --answers FILE --set generative_1k`. The
ECGs of the generative set are listed in `src/deepecg_bench/subset_lists/generative_1k.csv` (`ecg_id`: the WFDB record
name; `path`: the record path in the PhysioNet folder); their questions are the generative question set.

## Checks

`deepecg-bench validate` reports errors (the submission cannot be scored as intended) and warnings:

- errors: missing columns, malformed identifiers, missing or infinite values, duplicate rows, both an old and a new
  head name, a `dx:` head that does not cover every ECG, identifiers that are not in the release (with `--release`);
- warnings: extra columns, unknown heads, old head names, LVEF values outside 0-100, answers that do not cover the
  intended question set, empty answers.

Without `--release`, coverage is checked against SHA-256 hashes of the identifier sets in the packaged `spec.json`, so
no restricted-access data is needed.
