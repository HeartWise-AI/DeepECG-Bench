# AGENTS.md

Instructions for AI coding agents that work in this repository.

## Evaluate a model on DeepECG-Bench

Read and follow the skill [`src/deepecg_bench/skills/deepecg-bench/SKILL.md`](src/deepecg_bench/skills/deepecg-bench/SKILL.md)
(Agent Skills format). In short: `deepecg-bench doctor`, then `new-model` (a wrapper to fill in), `dry-run` (the
wrapper on synthetic data, no restricted data needed), then `run`, `collect`, `validate` and `evaluate` on the user's
dataset folder, and `card` for a leaderboard folder. Every one of these commands takes `--json`.

The data rules of the skill always apply:

1. Never read the dataset's files or the per-item outputs of a real run into your context; the commands print
   aggregates only.
2. No benchmark data to an online service (model API or `judge fill`) without the user's confirmation that it keeps no
   data, does not train on it and has no human review.
3. No training, tuning, selection or calibration on the benchmark.
4. Share aggregates only.
5. The user holds the PhysioNet access; ask for the dataset folder, never for credentials.

To use the skill outside this repository: `deepecg-bench skill install --agent claude|copilot|gemini|agents`
(`--user` for every project, `--to DIR` for another agent's skill folder).

## Change the code of this repository

- Setup and checks: `pip install -e ".[dev,run]"`, then
  `ruff check . && ruff format --check . && mypy && lint-imports && python tools/check_forbidden.py && pytest`.
- No patient data in the repository, ever: tests use the synthetic release in `tests/data`.
- The scoring modules produced the published results: change their behaviour only as CONTRIBUTING.md describes
  (regenerated golden outputs and the reason in CHANGELOG.md).
- Commit, push or open pull requests only when the user asks.
