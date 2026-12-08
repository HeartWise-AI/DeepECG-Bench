# Reproduce the published results

The credentialed package's `results/` folder holds every published baseline's outputs (per-ECG predictions of the
classifiers, answers of the generative models), the subsets used for the generative comparison, and the judge cache.
From these, the published numbers are computed again with this repository's commands: no model is run and no API is
called.

```bash
pip install -e ".[run,labeler,judge,lexical]"
python -m nltk.downloader punkt punkt_tab wordnet omw-1.4
python reproduce/reproduce.py --data /path/to/deepecg-bench --out reproduced
python reproduce/check.py --out reproduced
```

| step | command it runs | output |
|---|---|---|
| `classifiers` | `deepecg-bench evaluate --predictions results/predictions/<model>.csv.gz` for the 16 classifiers | `reproduced/results/<model>/` |
| `deepecg_tok` | `deepecg-bench evaluate --answers results/answers/deepecg_tok.csv.gz --labeler heartwise/Bert_diagnosis2classification_En_Fr` | `reproduced/results/deepecg_tok/` |
| `judge` | `deepecg-bench judge score` on the 1,000-ECG generative subset, offline from `results/judge` | `reproduced/judge/<model>/` |
| `lexical` | `deepecg-bench lexical` on the same subset | `reproduced/lexical/<model>/` |
| `table` | `deepecg-bench table` over `reproduced/results` | `reproduced/main_table.md` |

Run some steps only with `--steps classifiers,judge`, and several at a time with `--jobs N`. `check.py` compares every
number with `expected/` (the published results, aggregates only).

Checked on the scoring server with the package itself (December 2026):

| | result |
|---|---|
| 16 classifiers | every number identical |
| judge, lexical | estimates identical; confidence bounds identical with the published runs' BLAS thread count (128), within 1.4e-15 with 8 threads |
| DeepECG-Tok (report labeler on GPU) | 61 of 64 rows identical; 3 `item_score` values within 6e-16 (also matrix-product sums; cause not isolated further) |

Exact identity needs the published package versions (numpy 1.26.4, pandas 2.3.3, scikit-learn 1.7.2, nltk 3.10.0,
rouge-score 0.1.2) and the same BLAS thread count: the bootstrap's matrix products sum in another order otherwise. Run
`python reproduce/check.py --out reproduced --atol 1e-14` to see that the remaining differences are only that.

`--resent` scores the judge with the second extraction of the texts where the judge's first reply was not valid JSON
(`results/judge/findings.csv.gz`, column `findings_resent`); the published numbers use the first extraction.
