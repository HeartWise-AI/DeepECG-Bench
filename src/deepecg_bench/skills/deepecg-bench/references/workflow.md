# Workflow details

## Install

| Extra | Adds | Needed for |
|---|---|---|
| `run` | wfdb | `run`, `dry-run`, `doctor` record checks |
| `render` | matplotlib 3.10.9, Pillow | ECG page images (`render`), dry run of image models |
| `lexical` | nltk 3.10.0, rouge-score 0.1.2 | ROUGE, BLEU-4, METEOR; then `python -m nltk.downloader punkt punkt_tab wordnet omw-1.4` |
| `judge` | requests | LLM-judge scoring of free-text answers |
| `labeler` | torch, transformers | report-labeler F1 of free-text interpretations (`evaluate --labeler DIR`) |

`pip install "deepecg-bench[run,render] @ git+https://github.com/HeartWise-AI/DeepECG-Bench"`

## The wrapper

A wrapper is a class with `name`, `needs`, `batch_size`, `card` and one method; no base class.

- Classifier: `outputs` (names, in column order) and `predict(batch) -> array (len(batch), len(outputs))`, higher =
  more likely (an `lvef_pct` output is the LVEF in %).
- Generator: `answer(batch of (Question, ECGRecord)) -> list[Answer]`. `Answer(text=..., raw=..., error=...,
  extra=...)`: `text` is scored; `raw` keeps the untouched output when `text` was post-processed; `error` (with empty
  text) marks a failure, and the question is asked again on the next run.

`needs = Needs(...)` declares the inputs:

| Field | Meaning |
|---|---|
| `signal=True` | `ECGRecord.signal`: (leads, 2500) float32 in mV, `ECGRecord.fs` = 250 Hz |
| `leads=(...)` | lead order; default I, II, III, aVR, aVL, aVF, V1-V6; a subset is allowed |
| `image=True` | `ECGRecord.image`: path of the page PNG (draw the pages first with `render`) |
| `metadata=(...)` | columns of `metadata.csv` (age, sex, machine measurements); `ecg_type` and `patient_id` are refused |

Resampling, filtering and normalisation belong in the wrapper, exactly as in training. Model arguments:
`--model-arg device=cuda:1` (repeatable) passes keyword arguments to `__init__`.

## Heads (classifiers)

`deepecg-bench heads --json` lists them: `dx:<class>` for the 77 diagnostic classes; `shd`, `lvef_le40`, `aco`,
`afib_2y`, `afib_5y` (higher = more likely); `lvef_pct` (LVEF in %). A submission may cover some heads only.

A model with its own label names maps them with `heads.csv` (give it to `dry-run --heads` and `collect --heads`):

| head | outputs | transform | match |
|---|---|---|---|
| `dx:Afib` | `atrial_fibrillation` | identity | exact |
| `shd` | `as\|mr\|lvef_low` | max | exact |
| `dx:Left axis deviation` | `lad` | identity | close |

`outputs` joins several outputs with `|`; `transform` is identity, negate, max or mean; `match` says whether the output
is the same concept (`exact`) or a related one (`close`). Only `exact` rows are used. Map a head only when the model
was trained for that concept; tell the user which heads are mapped.

## Long runs

- `run` writes chunks and can be resumed: run the same command again after an interruption.
- Several GPUs: one process per GPU, `CUDA_VISIBLE_DEVICES=k deepecg-bench run ... --shard k/n`, then one `collect`.
- Start long runs in the background (for example in tmux or with nohup) and check them with the command's output file
  or `run --json` again (it reports the items done in that call).
- `--set generative_1k` runs the 1,000 ECGs of the paper's generative set (for a generator: all their 5,497
  questions); give the same `--set` to `collect` (and to `render` to draw only these pages). The list is in the package
  (`deepecg_bench/subset_lists/generative_1k.csv`: `ecg_id` = WFDB record name, `path` = record path).
  `validate --answers FILE --set generative_1k` checks that answers cover exactly these questions.
- `--ids FILE` (a table with an `ecg_id` or `qa_id` column) runs any other subset; give the same file to
  `collect --ids`.

## Scoring

| Track | Task | Primary metric |
|---|---|---|
| A | 77 diagnostic classes | macro-AUROC over classes with at least 20 positive and 20 negative ECGs |
| B | structural heart disease, LVEF of 40% or less, acute coronary occlusion, incident AF at 2 and 5 years | AUROC (with AUPRC); LVEF mean absolute error |
| C | closed questions (12 question types) | item score per type; macro over types with at least 30 questions |
| D | structured JSON interpretation | micro-F1 over (key, label) pairs |
| E | free-text interpretation | report-labeler F1; concept F1 against the reference answer |

`evaluate` writes `summary.csv` (columns `track, task, metric, n, estimate, ci_low, ci_high`; 95% confidence intervals
from 1,000 patient-level bootstrap replicates), `summary.md`, `replicates.npz` and `run_manifest.json`. Results are
comparable only with the same `gt_hash` and `tasks_hash` (in `run_manifest.json`; `card` checks them).
`deepecg-bench compare --a results/A --b results/B` gives paired differences between two models.

Generators are scored on free text, as in the paper on the generative set (`--subset` takes a subset name or a
table with an `ecg_id` column):

```
deepecg-bench lexical --answers runs/NAME/answers.parquet --release DATA --subset generative_1k --name NAME \
    --out results/NAME_lexical
deepecg-bench judge fill  --answers runs/NAME/answers.parquet --release DATA --subset generative_1k \
    --out judge_cache_NAME   # data rule 2
deepecg-bench judge score --answers runs/NAME/answers.parquet --release DATA --subset generative_1k \
    --cache judge_cache_NAME --name NAME --out results/NAME_judge
```

`evaluate` with `--answers` scores the rule-based tracks C to E on every question; unanswered questions count as wrong,
so use it with answers to all questions.

`judge fill` needs `FIREWORKS_API_KEY`; the published results used the model `accounts/fireworks/models/minimax-m3`
at temperature 0. `judge score` is offline.
