# Troubleshooting the dry run

Each failed check of `dry-run --json` has a `detail` with the error and where it happened (file:line in function).

| Check | Detail | Fix |
|---|---|---|
| load | `ModuleNotFoundError` | Run the command from the folder that holds `NAME.py`, or install the model's package. |
| load | `AttributeError: ... has no attribute` | The part after `:` must be the class name in the module. |
| load | `TypeError: ... neither a Classifier ... nor a Generator` | The class needs `name`, `needs`, `batch_size`, `card` and `predict` (with `outputs`) or `answer`. |
| load | an error in `__init__` | Weights path, device or package of the model; pass arguments with `--model-arg KEY=VALUE`. |
| dataset | `No module named 'wfdb'` / `'matplotlib'` | `pip install "deepecg-bench[run]"`; image models also need `[render]`. |
| run | `NotImplementedError: fill in ...` | The wrapper still has its TODOs. |
| run | `predict returned (a, b), expected (c, d)` | One row per record and one column per name in `outputs`. |
| run | `answer returned N answers for M questions` | One `Answer` per (question, record), in the same order. |
| run | CUDA out of memory | Lower `batch_size`. |
| outputs | values are NaN or infinite | Check the preprocessing (division by zero in normalisation, wrong lead order). |
| outputs (warn) | same value for every ECG | The model probably ignores its input: check the input key and the preprocessing. |
| heads | no output is a benchmark head | Name `outputs` as heads (`deepecg-bench heads`) or give `--heads heads.csv`. |
| heads (warn) | names are not benchmark heads | They are ignored; map them in `heads.csv` if they are the same concept. |
| answers | every answer has an error | The error text says why (API key, timeout, model loading). |
| readable (warn) | the scorer could not read answers of some types | Read `examples`: reasoning text or markup left in `text`? Put the untouched output in `raw` and the final answer in `text`. Do not tune the prompt on the benchmark. |
| submission format | an error from `validate` | The detail names the column or identifier problem. |

The dry run uses synthetic waveforms (Gaussian P-QRS-T complexes): a model's outputs on them mean nothing, and a model
may give the same answer to every synthetic ECG. Only the checks above matter.
