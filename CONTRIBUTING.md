# Contributing

## Ground rules

- No patient data, ever: no ECG or question identifiers from the credentialed release, no per-ECG outputs, no server
  paths. Tests use the synthetic release in `tests/data`. `python tools/check_forbidden.py` runs in CI.
- The scoring modules (`release`, `tasks`, `evaluate`, `qa`, `parsers`, `concepts`, `metrics`, `bootstrap`, `floors`,
  `labeler`, `report`, `table`, `selftest`) produced the published results. A change to their behaviour must come with
  regenerated golden outputs (`python tests/make_test_data.py --golden-only`), the reason in `CHANGELOG.md`, and a
  check on the credentialed release by a maintainer.
- A change to `tasks.yaml` changes `tasks_hash` and is a new benchmark version.
- One purpose per pull request; each commit is one checked step.

## Checks

```bash
pip install -e ".[dev,run]"
ruff check . && ruff format --check . && mypy && lint-imports && python tools/check_forbidden.py && pytest
```

New modules are fully typed (`mypy --strict`). Dependencies point one way: the scoring modules never import model
running, judging or question generation (enforced by import-linter).

## Adding a model

Write predictions or answers in the formats of `docs/formats.md`, check them with `deepecg-bench validate`, score them
with `deepecg-bench evaluate`. A model runner interface and examples are added in the next release.
