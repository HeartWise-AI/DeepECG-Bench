# DeepECG-Bench

Code for the DeepECG-Bench benchmark of 12-lead ECG models: score a model, check a submission, regenerate or build
question-answer pairs, and (soon) run the published baselines and reproduce the paper.

The benchmark has 25,000 resting 12-lead ECGs from 14,815 patients at the Montreal Heart Institute, with 77 diagnostic
labels, clinical endpoints (structural heart disease, LVEF of 40% or less, acute coronary occlusion, incident atrial
fibrillation at 2 and 5 years) and 125,100 question-answer pairs. The data are distributed by PhysioNet under
credentialed access: credentialed PhysioNet users who complete the CITI "Data or Specimens Only Research" training and
sign the data use agreement of the PhysioNet Credentialed Health Data License 1.5.0 ([link]). **This repository holds no patient data.**

## Install

```bash
pip install "deepecg-bench @ git+https://github.com/HeartWise-AI/DeepECG-Bench"          # scoring only
pip install "deepecg-bench[run,labeler] @ git+https://github.com/HeartWise-AI/DeepECG-Bench"  # + WFDB reader, report labeler
pip install "deepecg-bench[run,render] @ git+https://github.com/HeartWise-AI/DeepECG-Bench"   # + ECG page images
pip install "deepecg-bench[judge] @ git+https://github.com/HeartWise-AI/DeepECG-Bench"        # + LLM judge for free-text answers
```

The dataset folder includes the ECG page images (`pages/<record path>.png`): the pages that the image models of the
paper read, drawn with the DeepECG-PNG page renderer from the original recordings. `run` reads them. To draw pages from
the WFDB records with the same renderer (for example for other ECGs), use
`deepecg-bench render --data DIR --out DIR/pages --workers 8` (about 2 s per page per worker).

Python 3.10 or newer. The published results were scored with numpy 1.26.4, pandas 2.3.3 and scikit-learn 1.7.2; every
result records the versions it was scored with.

## Evaluate a model with an AI coding agent

Ask your coding agent (Claude Code, Codex, GitHub Copilot, Gemini CLI, Cursor, ...): *"Evaluate my model in ./my_model
on DeepECG-Bench (https://github.com/HeartWise-AI/DeepECG-Bench)"*. In this repository the agent reads
[AGENTS.md](AGENTS.md); in your own project, install the skill first:

```bash
pip install "deepecg-bench[run] @ git+https://github.com/HeartWise-AI/DeepECG-Bench"
deepecg-bench skill install --agent claude   # .claude/skills; copilot: .github/skills; gemini: .gemini/skills;
                                             # agents: .agents/skills (Copilot, Gemini CLI); --user: all projects;
                                             # --to DIR: any other agent's skill folder
```

The skill ([src/deepecg_bench/skills/deepecg-bench](src/deepecg_bench/skills/deepecg-bench/SKILL.md), Agent Skills
format) takes the agent through these commands, each with `--json` output for agents:

| Command | What it does |
|---|---|
| `deepecg-bench doctor [--data DIR]` | checks the installation and the dataset folder (released ECG and question sets, ground truth), says what to do next |
| `deepecg-bench new-model --kind classifier\|generator --name NAME` | writes `NAME.py`, a wrapper with TODOs where the model's code goes |
| `deepecg-bench heads` | lists the prediction heads a classifier can submit |
| `deepecg-bench dry-run --model NAME:Class` | runs the wrapper on 12 synthetic ECGs (no restricted data): loading, outputs, heads or readable answers, submission format, time per item and an estimate for the full run |
| `deepecg-bench card --results DIR --out DIR` | writes a leaderboard folder with aggregates only and a `model.yaml` to complete |

The person who signed the PhysioNet agreement keeps control of the data. The skill tells the agent:
- never to read the data files or per-item outputs into its context (the commands print aggregates only);
- to ask before any online service (a model API or `judge fill`) receives benchmark data;
- never to train or tune on the benchmark;
- to share aggregates only.

## Quick start

```bash
# 1. check a submission (no data needed)
deepecg-bench validate --predictions predictions.parquet --answers answers.parquet

# 2. score it on the released folder
deepecg-bench evaluate --release /path/to/deepecg-bench --name my_model \
    --predictions predictions.parquet --answers answers.parquet --out results/my_model

# 3. tables and paired comparisons
deepecg-bench table   --results results/*/ --out table.md
deepecg-bench compare --a results/model_a --b results/model_b
```

A submission can cover some tasks only. The formats are in [docs/formats.md](docs/formats.md):

- `predictions.parquet`: one row per ECG and output head, columns `ecg_id, head, value`. Heads are `dx:<class>` for the
  77 classes, `shd`, `lvef_le40`, `aco`, `afib_2y`, `afib_5y` (higher means more likely) and `lvef_pct` (LVEF in %).
- `answers.parquet`: one row per question, columns `qa_id, answer_text`.

`evaluate` writes `summary.csv` (every metric with its 95% confidence interval), `summary.md`, `replicates.npz` (the
bootstrap replicates, for paired comparisons) and `run_manifest.json` (input files by name and SHA-256, versions).

## Run a model

A model is a Python class with a few attributes and one method ([docs/add-a-model.md](docs/add-a-model.md)).
`run` reads the WFDB records (resumable, can be split into shards); `collect` builds the submission:

```bash
deepecg-bench run     --model mypkg.models:MyClassifier --data /path/to/deepecg-bench --out runs/my_model
deepecg-bench collect --out runs/my_model --data /path/to/deepecg-bench [--heads heads.csv]
```

The paper scored the generative models on the 1,000-ECG generative set (5,497 questions). Its list is part of the
package (`src/deepecg_bench/subset_lists/generative_1k.csv`: `ecg_id`, the WFDB record name, and `path`, the record
path in the PhysioNet folder). Use it by name: `run --set generative_1k`, `collect --set generative_1k`,
and `--subset generative_1k` for `judge` and `lexical`.

`runners/` holds the published baselines, each with its own environment and a check against the published run:

| runner | reads | check on the public WFDB data |
|---|---|---|
| `runners/deepecg_sl` | signal | per-class AUROC equal at 2 decimals, 73 of 73 classes |
| `runners/ecgfounder` | signal | per-class AUROC equal at 2 decimals, 27 of 27 mapped classes |
| `runners/gem` | page image + signal | 113 of 199 answers identical (median ROUGE-L to the published answer 1.00) |
| `runners/medgemma_4b` | page image | 11 of 199 answers identical (median ROUGE-L 0.58): drawn pages change its answers |

## Tasks and scoring

| Track | Task | Primary metric |
|---|---|---|
| A | 77 diagnostic classes | macro-AUROC over classes with at least 20 positive and 20 negative ECGs |
| B | structural heart disease, LVEF of 40% or less, acute coronary occlusion, incident AF at 2 and 5 years | AUROC (with AUPRC); LVEF mean absolute error |
| C | closed questions (12 question types) | item score per type; macro over types with at least 30 questions |
| D | structured JSON interpretation | micro-F1 over (key, label) pairs |
| E | free-text interpretation | report-labeler F1 against the released labels; concept F1 against the reference answer |

Every interval comes from one matrix of patient-level bootstrap draws (1,000 replicates, fixed seed) shared by all
tasks and models, so differences between models are paired. Details: [docs/benchmark.md](docs/benchmark.md).

Results can be compared only when they have the same `gt_hash` (the released ground-truth files) and `tasks_hash`
(the task definitions in `src/deepecg_bench/tasks.yaml`).

## Question-answer pairs

```bash
deepecg-bench qa regenerate --release /path/to/deepecg-bench     # answers the released questions again (all identical)
deepecg-bench qa build --input my_labels.parquet --out my_pairs.parquet   # pairs for your own labelled ECGs
```

The generator is in `src/deepecg_bench/qagen` (provenance in its `__init__.py`).

## Judge-based scoring of free-text answers

Free-text answers are also scored by the ECG LLM judge (HeartWise-AI/ECG_LLM_Judge, included unchanged in
`deepecg_bench/judge/vendor`). Each answer is scored as given: findings answers by the judge's ontology F1, and yes/no,
ECG status, LVEF, AF-risk and coronary answers by comparing what the judge's model reads in the answer with the truth.
Judge outputs are cached by content: a cache folder holds the extractions and readings already made, and `judge score`
uses only the cache (offline, no API key). For new answers, `deepecg-bench judge fill` (`FIREWORKS_API_KEY` set) asks
the judge's model for what the cache lacks and writes it to a cache folder; then score:

```bash
deepecg-bench judge fill  --answers answers.parquet --release /path/to/deepecg-bench --out my_judge_cache
deepecg-bench judge score --answers answers.parquet --release /path/to/deepecg-bench --cache my_judge_cache \
    [--subset generative_1k] --name my_model --out results/my_model_judge
```

The cache behind the published judge results is part of the authors' baseline outputs (see `reproduce/`), not of the
PhysioNet release. The published results used
`accounts/fireworks/models/minimax-m3` at temperature 0 (`JUDGE_MODEL`).

## Rules

- Do not train, tune or select a model on the benchmark data. Report the training data of every model and any patient
  overlap with the benchmark.
- Decision thresholds must be fixed without the benchmark data.

## Development

```bash
pip install -e ".[dev,run]"
ruff check . && ruff format --check . && mypy && lint-imports && python tools/check_forbidden.py && pytest
```

The tests run on a synthetic release (random values, same formats; `tests/data`). Golden outputs in `tests/golden` fix
the scoring results (bootstrap draws identical; values to 1e-12, because float sums can differ in the last digit
between CPUs); a change to them needs a stated reason in [CHANGELOG.md](CHANGELOG.md). See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License and citation

Code: MIT ([LICENSE](LICENSE)). Data: PhysioNet Credentialed Health Data License 1.5.0 (credentialed access). Please cite the dataset and the paper ([reference]).
