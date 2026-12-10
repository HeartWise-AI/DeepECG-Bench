# Add a model

A model is a Python class with a few attributes and one method. No base class and no registration are needed: you
pass `--model package.module:Class` to `deepecg-bench run`, so your model can live in your own package and environment.

Start from a template and check it on synthetic data before the real run (no restricted data needed):

```bash
deepecg-bench new-model --kind classifier --name my_model   # writes my_model.py with TODOs
deepecg-bench dry-run --model my_model:MyModel              # 12 synthetic ECGs: outputs, heads, format, time
```

## Classifier (per-ECG scores)

```python
class MyClassifier:
    name = "my_model"
    needs = Needs(signal=True)  # what the model reads (see below)
    batch_size = 64
    outputs = ("dx:Afib", "shd")  # the model's output names, in column order
    card = {"weights": "org/repo@<revision>", "sha256": "...", "licence": "..."}

    def __init__(self, device: str = "cuda") -> None:  # --model-arg device=cpu
        ...

    def predict(self, batch: Sequence[ECGRecord]) -> np.ndarray:
        # one row per record, one column per name in `outputs`
        ...
```

If your outputs are not named as benchmark heads (`docs/formats.md`), give `collect` a `heads.csv`:

| head | outputs | transform | match |
|---|---|---|---|
| `dx:Afib` | `atrial_fibrillation` | identity | exact |
| `shd` | `as\|mr\|lvef_low` | max | exact |
| `dx:Left axis deviation` | `lad` | identity | close |

`transform` is `identity`, `negate`, `max` or `mean`; `match` says whether the output is the same concept (`exact`) or
a related one (`close`). Only `exact` rows are used unless you choose otherwise; report which you used.

## Generator (answers to questions)

```python
class MyGenerator:
    name = "my_llm"
    needs = Needs(image=True)
    batch_size = 1
    card = {"weights": "...", "prompt": "...", "decoding": {"temperature": 0, "max_new_tokens": 512}}

    def answer(self, batch: Sequence[tuple[Question, ECGRecord]]) -> list[Answer]:
        # Answer(text=..., raw=..., error=None, extra={"tokens": ...})
        ...
```

Set `error` (and no text) when an answer could not be produced (for example an API timeout): `run` asks that
question again on the next call. Put the untouched model output in `raw` when `text` is post-processed (for example
with a reasoning block removed) and say how in the card.

## What a model can read (`Needs`)

| field | meaning |
|---|---|
| `signal` | the 12-lead waveform: `ECGRecord.signal`, shape (leads, samples), float32, mV, at `ECGRecord.fs` (250 Hz) |
| `leads` | lead order (default I, II, III, aVR, aVL, aVF, V1-V6); a subset is allowed |
| `image` | path of the ECG page image (`ECGRecord.image`): the pages are in the dataset folder (`pages/<record path>.png`); `deepecg-bench render` draws pages from the WFDB records (`pip install deepecg-bench[render]`) |
| `metadata` | columns of `metadata.csv` (age, sex, machine measurements); `ecg_type` and `patient_id` are refused |

The data are given as stored. Resampling, filtering and normalisation are part of your model: do them in `predict` or
`answer`, exactly as in training.

## Run, collect, check, score

```bash
deepecg-bench run --model mypkg.models:MyClassifier --data /path/to/deepecg-bench --out runs/my_model --shard 0/2
deepecg-bench run --model mypkg.models:MyClassifier --data /path/to/deepecg-bench --out runs/my_model --shard 1/2
deepecg-bench collect --out runs/my_model --data /path/to/deepecg-bench [--heads heads.csv]
deepecg-bench validate --predictions runs/my_model/predictions.parquet
deepecg-bench evaluate --release /path/to/deepecg-bench --name my_model \
    --predictions runs/my_model/predictions.parquet --out results/my_model
```

`run` is resumable: run it again after an interruption and it continues where it stopped. Each shard writes
`run_<k>of<n>.json` with the model card, inputs, batch size and package versions.

See `examples/example_models.py` for two complete minimal models.
