---
name: deepecg-bench
description: Evaluate an ECG model on DeepECG-Bench (25,000 12-lead ECGs, 77 diagnostic classes, clinical endpoints, 125,100 question-answer pairs) without exposing the restricted-access data. Use it when the user asks to benchmark, evaluate, test, score or submit an ECG classifier, ECG foundation model, ECG-language model or multimodal LLM on DeepECG-Bench, or to write a DeepECG-Bench wrapper for a model.
license: MIT
compatibility: Python 3.10 or newer; pip install deepecg-bench[run]; the dataset needs PhysioNet restricted access (a signed data use agreement held by the user).
metadata:
  repository: https://github.com/HeartWise-AI/DeepECG-Bench
  skill-version: "1"
---

# DeepECG-Bench

DeepECG-Bench scores ECG models on 25,000 resting 12-lead ECGs (250 Hz, 10 s, mV) from the Montreal Heart Institute:
77 diagnostic classes, five clinical endpoints, LVEF, and 125,100 questions for models that answer in text. The
`deepecg-bench` command does everything; you write one small wrapper around the user's model.

## Data rules (always; read references/data-rules.md once)

1. **Do not read the data.** Never open, print or load into your context the files of the DeepECG-Bench folder
   (tables, waveforms, pages) or the per-item outputs of a real run (`runs/*/chunks/`, `*.parquet` in `runs/`,
   `results/*/qa_items.csv`, `*_items.parquet`). The commands print counts, hashes, metrics and errors only: use them.
   To debug a wrapper, use `dry-run` (synthetic data), never the real data.
2. **Do not send the data to an online service without the user's confirmation.** A wrapper that calls a cloud API, and
   `judge fill`, send restricted data off the machine. First ask the user to confirm that the service keeps no data,
   does not train on it and has no human review; record it in the wrapper's `card["data_handling"]`.
3. **Do not train, tune, select or calibrate on the benchmark** (weights, thresholds, prompts or checkpoints).
4. **Share aggregates only.** Commit, upload or post summary tables only; never per-ECG or per-question outputs.
5. **The user holds the data access.** Ask for the dataset folder; never ask for PhysioNet credentials.

## Workflow

Run every command with `--json`: it prints one JSON object with `ok`, `checks` (`name`, `status` pass, warn, fail or
info, `detail`) and `next` (the commands to run next). The exit code is 1 when a check fails.

1. **Install and check.**
   `pip install "deepecg-bench[run] @ git+https://github.com/HeartWise-AI/DeepECG-Bench"`
   (add `render` for image models, `judge,lexical` to score free-text answers), then `deepecg-bench doctor --json`.
2. **Ask the user** what the model reads (waveform, ECG page image, metadata), whether it gives scores per ECG
   (classifier) or text answers (generator), where its code and weights are, whether it runs locally or behind an
   API (rule 2), which GPUs to use, and where the DeepECG-Bench folder is.
3. **Write the wrapper.** `deepecg-bench new-model --kind classifier|generator --name NAME --json` writes `NAME.py`.
   Fill in its TODOs:
   - load the model in `__init__`;
   - preprocess exactly as in training (the inputs are given as stored: 250 Hz, mV, leads I, II, III, aVR, aVL, aVF,
     V1-V6);
   - classifier: `outputs` are benchmark heads (`deepecg-bench heads --json`), or the model's own names mapped with a
     `heads.csv` (references/workflow.md);
   - generator: the prompt, the decoding settings and any post-processing in `card`; keep the untouched output in
     `Answer.raw`.
4. **Dry run until `ok` is true.** `deepecg-bench dry-run --model NAME:Class --json` (run it from the folder of
   `NAME.py`). It runs the wrapper on 12 synthetic ECGs and checks loading, outputs, heads or readable answers, the
   submission format and the time. Read `examples` (synthetic answers) to check the post-processing; read `timing` for
   the estimated length of the real run. Fix the wrapper and repeat; see references/troubleshooting.md.
5. **Check the dataset.** `deepecg-bench doctor --data DATA --json` must report the released ECG and question sets and
   comparable ground truth. Image models need the pages first:
   `deepecg-bench render --data DATA --out DATA/pages --workers 8` (about 2 hours for 25,000 pages with 8 workers;
   add `--set generative_1k` to draw only the 1,000 pages of the generative set).
6. **Real run** (long: start it in the background, it can be resumed; with several GPUs, one process per GPU with
   `--shard k/n`):
   ```
   deepecg-bench run --model NAME:Class --data DATA --out runs/NAME --json
   deepecg-bench collect --out runs/NAME --data DATA [--heads heads.csv] --json
   deepecg-bench validate --predictions runs/NAME/predictions.parquet --release DATA --json   # or --answers
   deepecg-bench evaluate --release DATA --name NAME --predictions runs/NAME/predictions.parquet --out results/NAME --json
   ```
   Generators: the paper scored them on the 1,000-ECG generative set (5,497 questions). Add `--set generative_1k` to
   `run` and `collect`, check with `validate --answers runs/NAME/answers.parquet --set generative_1k`, and score with
   `lexical` (local) and the LLM judge (`judge fill`, then `judge score`; rule 2 applies to `judge fill`), each with
   `--subset generative_1k`. `evaluate` scores answers to all 125,100 questions. See references/workflow.md.
7. **Report to the user** the primary metrics with their 95% confidence intervals from `evaluate --json` (meaning of
   each metric: references/workflow.md). Do not report scores of the dry run: they are on random data.
8. **Leaderboard folder (optional).**
   `deepecg-bench card --results results/NAME --run runs/NAME [--judge DIR] [--lexical DIR] --out leaderboard/NAME --json`
   writes aggregates and a `model.yaml`; fill in its TODO fields with the user. Keep `runs/` and `results/` private.

## References

- references/data-rules.md: the data rules, their reasons, and what each command sends where.
- references/workflow.md: inputs, heads and `heads.csv`, pages, shards and GPUs, question sets, scoring, metrics.
- references/troubleshooting.md: dry-run failures and their fixes.
