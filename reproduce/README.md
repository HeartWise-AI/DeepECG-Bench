# Reproduce the published results

The published baseline numbers are computed again from the baselines' outputs with this repository's commands: no
model is run and no API is called. Two folders are needed:

- `--data`: the DeepECG-Bench dataset (PhysioNet package: ECGs, labels, questions).
- `--outputs`: the baseline outputs, i.e. the authors' inference package. It is not part of the PhysioNet release
  (the outputs are derived from credentialed data and are kept by the authors). Layout: `models.csv` (model, type,
  folder), `classifiers/<model>/predictions.parquet` (per-ECG scores of the 16 classifiers),
  `generative/<model>/answers.parquet` (answers of the 12 generative models), `subsets/` (the 1,000-ECG generative
  subset), `judge_cache/` (every judge extraction and reading behind the published judge results) and
  `longitudinal/` (`models.csv`, `answers/<run>.parquet` and `judge_cache/` of the longitudinal evaluation).

```bash
pip install -e ".[run,labeler,judge,lexical]"
python -m nltk.downloader punkt punkt_tab wordnet omw-1.4
python reproduce/reproduce.py --data /path/to/deepecg-bench --outputs /path/to/deepecg-bench-inference --out reproduced
python reproduce/check.py --out reproduced
```

| step | command it runs | output |
|---|---|---|
| `classifiers` | `deepecg-bench evaluate --predictions classifiers/<model>/predictions.parquet` for the 16 classifiers | `reproduced/results/<model>/` |
| `deepecg_tok` | `deepecg-bench evaluate --answers generative/deepecg_tok/answers.parquet --labeler heartwise/Bert_diagnosis2classification_En_Fr` | `reproduced/results/deepecg_tok/` |
| `judge` | `deepecg-bench judge score` on the 1,000-ECG generative subset, offline from `judge_cache/` | `reproduced/judge/<model>/` |
| `lexical` | `deepecg-bench lexical` on the same subset | `reproduced/lexical/<model>/` |
| `table` | `deepecg-bench table` over `reproduced/results` | `reproduced/main_table.md` |
| `longitudinal` | `deepecg-bench longitudinal subset`, then `deepecg-bench longitudinal judge score` for every run in `longitudinal/models.csv`, offline from `longitudinal/judge_cache/` (questions from the dataset's `longitudinal/`) | `reproduced/longitudinal/` |

Run some steps only with `--steps classifiers,judge` (or `--steps longitudinal`), and several at a time with `--jobs N`. `check.py` compares every
number with `expected/` (the published results, aggregates only).

Checked on the scoring server (December 2026):

| | result |
|---|---|
| 16 classifiers | every number identical |
| judge, lexical | estimates identical; confidence bounds identical with the published runs' BLAS thread count (128), within 1.4e-15 with 8 threads |
| DeepECG-Tok (report labeler on GPU) | 61 of 64 rows identical; 3 `item_score` values within 6e-16 (also matrix-product sums; cause not isolated further) |
| longitudinal (14 runs, December 2026) | subset identical (660 items); summaries (633 rows), contrasts (696), sequence by number of ECGs (400) and their contrasts (72) identical with 128 BLAS threads |

Exact identity needs the published package versions (numpy 1.26.4, pandas 2.3.3, scikit-learn 1.7.2, nltk 3.10.0,
rouge-score 0.1.2) and the same BLAS thread count: the bootstrap's matrix products sum in another order otherwise. Run
`python reproduce/check.py --out reproduced --atol 1e-14` to see that the remaining differences are only that.

`--resent` scores the judge with the second extraction of the texts where the judge's first reply was not valid JSON
(`judge_cache/findings.csv.gz`, column `findings_resent`); the published numbers use the first extraction.
