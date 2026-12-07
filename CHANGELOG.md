# Changelog

The code uses semantic versioning. The benchmark itself is identified by the dataset version, `gt_hash` (released
ground-truth files) and `tasks_hash` (`tasks.yaml`); a change to either is listed here.

## Unreleased

### Benchmark definition
- `tasks.yaml` replaces the internal task files. Same tasks, seed, bootstrap and metrics. The acute coronary
  occlusion task and head are named `aco`; the old head name `acco` is still accepted (`head_aliases`).
- `tasks_hash` is now the SHA-256 of the parsed task content (comments and layout do not change it):
  `75566d5ea517060d77d2626ab5593274ec0a1b601a261f0f533f0497eb06a06d`.

### Code
- Scoring package imported unchanged from the code that scored the published results; formatting only afterwards
  (same syntax tree).
- Question-answer generator added (`deepecg_bench.qagen`, from HeartWise-AI/ECG_Dataset_QA `full-test-qa` @77a0409:
  commits 11e827f, 07696fb, 8b0cc59, cbaf1fd, b510957, ed80bf5, 6694b71, 77a0409). `qa regenerate` reproduces all
  125,100 released answers.
- New commands: `validate`, `spec`, `qa regenerate`, `qa build`, `--version`.
- Run manifests record input files by name and SHA-256 (no paths) and the package versions.
- Tests on a synthetic release with golden outputs; ruff, mypy, import-linter and a forbidden-strings check.
