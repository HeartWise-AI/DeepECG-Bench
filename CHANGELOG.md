# Changelog

The code uses semantic versioning. The benchmark itself is identified by the dataset version, `gt_hash` (released
ground-truth files) and `tasks_hash` (`tasks.yaml`); a change to either is listed here.

## Unreleased

### Benchmark definition
- `tasks.yaml` replaces the internal task files. Same tasks, seed, bootstrap and metrics. The acute coronary
  occlusion task and head are named `aco`; the old head name `acco` is still accepted (`head_aliases`).
- `tasks_hash` is now the SHA-256 of the parsed task content (comments and layout do not change it):
  `75566d5ea517060d77d2626ab5593274ec0a1b601a261f0f533f0497eb06a06d`.

### Longitudinal questions (proposed add-on, not part of v1.0.0)
- `python -m deepecg_bench.qagen.longitudinal` builds questions over two to four ECGs of one patient: what changed
  since the prior ECG (change), new acute ischemia or an old pattern (ischemia, needs an angiography label and a
  baseline at least 7 days earlier) and chronological order of shuffled ECGs with an irreversible change (sequence).
  Each item comes under four timestamp conditions (header stamp, JSON payload, none, conflicting stamps) and two
  layouts (separate images, side by side). Days count from the patient's first ECG; dates are never written out.
  ECGs marked `in_benchmark=False` (for example earlier test-pool ECGs) serve only as priors. The released pairs,
  `gt_hash` and `tasks_hash` do not change.
- `deepecg-bench longitudinal judge score` also writes the sequence results by number of ECGs
  (`judge_sequence_by_n.csv`: 2, 3, 4 and 3-4 ECGs per condition and layout, same patient-cluster draws as the
  summary; `judge_sequence_by_n_contrasts.csv`: A - C, B - C and D - C on 3-4 ECGs). The generator never shows a
  sequence in its true order, so every 2-ECG sequence has the answer "Image 2, Image 1"; claims about ordering without
  days rest on the 3-4 ECG rows.
- `deepecg-bench longitudinal subset --data DIR --out FILE` draws the 660-item evaluation subset of the article again
  from the released files (`longitudinal/longitudinal_questions.parquet` in its released row order and `ecg_type` of
  `metadata.csv`); the result equals the released `longitudinal/longitudinal_subset.csv` row for row.
- `reproduce/reproduce.py --steps longitudinal` recomputes every longitudinal result of the article from the
  authors' inference package (`longitudinal/`: answers of every run and the judge cache), offline;
  `reproduce/check.py` compares the summaries, contrasts, sequence results by number of ECGs and the subset with
  `reproduce/expected/longitudinal_*`.
- The GEM-7B and MedGemma-4B runners answer questions about several ECGs (`answer_multi`), with the prompt layout of
  the published longitudinal run.

### Generative set
- The list of the 1,000 ECGs of the generative set (5,497 questions, `generative_1k`) is part of the package:
  `subset_lists/generative_1k.csv` with the WFDB record name (`ecg_id`) and record path (`path`) of each ECG. Their
  questions are exactly the published `generative_1k` question set (same SHA-256 as in `spec.json`). `run`, `collect`
  and `render` take `--set NAME`; `judge` and `lexical` take a subset name for `--subset`.

### Coding agents
- New commands for people and coding agents: `doctor` (installation and dataset checks), `new-model` (wrapper
  template), `heads` (prediction heads), `dry-run` (a wrapper on 12 synthetic ECGs, no restricted data), `card`
  (leaderboard folder, aggregates only) and `skill install` / `skill path`. `validate`, `run`, `collect` and `evaluate`
  take `--json`; their default output is unchanged.
- The agent skill `deepecg-bench` (Agent Skills format) is part of the package, with its data rules; `AGENTS.md` and
  `CLAUDE.md` point agents to it.

### Data access and dataset (release protocol ICM 2026-3686)
- The dataset is distributed by PhysioNet under credentialed access: the PhysioNet Credentialed Health Data License
  1.5.0, CITI "Data or Specimens Only Research" training and a signed data use agreement, as the release protocol
  (project ICM 2026-3686) requires.
- `metadata.csv` no longer has the column `RestingECG_TestDemographics_AcquisitionDevice` (the protocol removes device
  technical information); every other value is unchanged. No scoring code used the column, so no score changes, but
  `gt_hash` is now `b124f6b9c679189478eb9592e0fb1f7c3556c1bbc755a74405861a0530268ca6` (was `b205c475…`): `spec.json`
  and `reproduce/expected` carry the new value. The synthetic test release drops the column too; its golden outputs
  changed in `gt_hash` only.
- The dataset folder includes the 25,000 ECG pages (`pages/<record path>.png`), the pages that the published image
  models read; `run` uses them by default and `render` is needed only for other pages.

### Baselines
- Gemini 4 Neon (`gemini_4_neon`, Google Gemini API) added as the twelfth generative baseline: its judge and lexical
  summaries are in `reproduce/expected`, and `reproduce/` reproduces them exactly from the inference package.

### Code
- Scoring package imported unchanged from the code that scored the published results; formatting only afterwards
  (same syntax tree).
- Question-answer generator added (`deepecg_bench.qagen`, from HeartWise-AI/ECG_Dataset_QA `full-test-qa` @77a0409:
  commits 11e827f, 07696fb, 8b0cc59, cbaf1fd, b510957, ed80bf5, 6694b71, 77a0409). `qa regenerate` reproduces all
  125,100 released answers.
- New commands: `validate`, `spec`, `qa regenerate`, `qa build`, `--version`.
- Run manifests record input files by name and SHA-256 (no paths) and the package versions.
- Tests on a synthetic release with golden outputs; ruff, mypy, import-linter and a forbidden-strings check.
- Model runs: `run` and `collect` (classifier and generator protocols, resumable sharded runs), runners for
  DeepECG-SL, ECGFounder, GEM-7B and MedGemma-4B, each checked against the published run.
- `render`: ECG page images from the WFDB records (the DeepECG-PNG training renderer, unchanged).
- `judge score` and `judge fill`: the ECG LLM judge (HeartWise-AI/ECG_LLM_Judge @eeca37c, unchanged) with the reader
  routes of the published judge results; offline scoring from the authors' judge cache reproduces the
  published judge summaries of all 12 generative models.
- `lexical`: ROUGE-1/2/L, BLEU-4 and METEOR as in the published results (identical for all 12 generative models with
  the published package versions).
- `reproduce/`: recomputes every published baseline number from the baseline outputs (the authors' inference
  package, not part of the PhysioNet release) and compares it
  with `reproduce/expected` (aggregates only).
- CSV inputs are read with exact float parsing; answer files keep every text as written.
