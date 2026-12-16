"""Run a model over the benchmark inputs and collect a submission.

The loop is deliberately simple: a fixed order (sorted identifiers), sharding as ``ids[k::n]``, batches of the model's
``batch_size``, and resumable output chunks. It never preprocesses data; that is the model adapter's job.

Classifiers write their native outputs; :func:`map_heads` turns them into benchmark heads with a reviewed table
(``heads.csv``: ``head, outputs, transform, match``), so the mapping from a model's label space to the benchmark is
explicit and reviewable.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from .inputs import InputSource
from .models import Answer, Classifier, Generator, MultiECGGenerator
from .provenance import environment

#: Rows kept in memory before a chunk is written (classifiers are cheap to recompute; generators are not).
CLASSIFIER_FLUSH_ROWS = 2048
GENERATOR_FLUSH_ROWS = 64
TRANSFORMS: dict[str, Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]] = {
    "identity": lambda x: x[:, 0],
    "negate": lambda x: -x[:, 0],
    "max": lambda x: x.max(axis=1),
    "mean": lambda x: x.mean(axis=1),
}


def shard_of(ids: Sequence[str], shard: tuple[int, int]) -> list[str]:
    k, n = shard
    if not 0 <= k < n:
        raise ValueError(f"shard {k}/{n} is not valid")
    return list(sorted(ids)[k::n])


def batches(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for i in range(0, len(items), max(1, size)):
        yield items[i : i + size]


class RunStore:
    """Output chunks of one run: ``<out>/chunks/chunk_<k>of<n>_<seq>.parquet``, each written atomically."""

    def __init__(self, out: str | Path, key: str) -> None:
        self.out = Path(out)
        self.key = key
        self.chunks = self.out / "chunks"
        self.chunks.mkdir(parents=True, exist_ok=True)

    def _files(self) -> list[Path]:
        return sorted(self.chunks.glob("chunk_*.parquet"))

    def read(self) -> pd.DataFrame:
        files = self._files()
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()

    def done(self) -> set[str]:
        """Identifiers that already have a row without an error."""
        rows = self.read()
        if rows.empty:
            return set()
        ok = rows["error"].isna() if "error" in rows else pd.Series(True, index=rows.index)
        return set(rows.loc[ok, self.key].astype(str))

    def write(self, rows: pd.DataFrame, shard: tuple[int, int]) -> Path:
        k, n = shard
        seq = len(list(self.chunks.glob(f"chunk_{k}of{n}_*.parquet")))
        final = self.chunks / f"chunk_{k}of{n}_{seq:05d}.parquet"
        tmp = final.with_suffix(".tmp")
        rows.to_parquet(tmp, index=False)
        tmp.replace(final)
        return final

    def collect(self, expected: Sequence[str]) -> pd.DataFrame:
        """One row per identifier: the last row without an error. Raises when an identifier has none."""
        rows = self.read()
        if rows.empty:
            raise ValueError(f"no output chunks in {self.chunks}")
        if "error" in rows:
            rows = rows[rows["error"].isna()]
        rows = rows.drop_duplicates(self.key, keep="last")
        missing = set(expected) - set(rows[self.key].astype(str))
        if missing:
            raise ValueError(f"{len(missing):,} of {len(expected):,} identifiers have no output yet (run again)")
        result: pd.DataFrame = rows[rows[self.key].isin(set(expected))].sort_values(self.key).reset_index(drop=True)
        return result


def _write_manifest(
    out: Path, model: Classifier | Generator | MultiECGGenerator, source: InputSource, shard: tuple[int, int], n: int
) -> None:
    manifest = {
        "model": model.name,
        "card": dict(model.card),
        "needs": {
            "signal": model.needs.signal,
            "image": model.needs.image,
            "metadata": list(model.needs.metadata),
            "leads": list(model.needs.leads),
        },
        "batch_size": model.batch_size,
        "order": "sorted identifiers; shard k of n takes ids[k::n]",
        "shard": list(shard),
        "items_in_shard": n,
        "input_source": type(source).__name__,
        "environment": environment(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"run_{shard[0]}of{shard[1]}.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n")


def run_classifier(
    model: Classifier,
    source: InputSource,
    out: str | Path,
    *,
    ecg_ids: Sequence[str] | None = None,
    shard: tuple[int, int] = (0, 1),
    flush_rows: int = CLASSIFIER_FLUSH_ROWS,
) -> int:
    """Score the ECGs of this shard that have no output yet. Returns the number of ECGs scored in this call."""
    store = RunStore(out, "ecg_id")
    mine = shard_of(list(ecg_ids) if ecg_ids is not None else list(source.ecg_ids()), shard)
    _write_manifest(store.out, model, source, shard, len(mine))
    done = store.done()
    todo = [e for e in mine if e not in done]
    buffer: list[pd.DataFrame] = []
    for batch in batches(todo, model.batch_size):
        scores = np.asarray(model.predict(source.records(batch, model.needs)), dtype=np.float64)
        if scores.shape != (len(batch), len(model.outputs)):
            raise ValueError(
                f"{model.name}.predict returned {scores.shape}, expected {(len(batch), len(model.outputs))}"
            )
        frame = pd.DataFrame(scores, columns=list(model.outputs))
        frame.insert(0, "ecg_id", list(batch))
        buffer.append(frame)
        if sum(len(b) for b in buffer) >= flush_rows:
            store.write(pd.concat(buffer, ignore_index=True), shard)
            buffer = []
    if buffer:
        store.write(pd.concat(buffer, ignore_index=True), shard)
    return len(todo)


def run_generator(
    model: Generator | MultiECGGenerator,
    source: InputSource,
    out: str | Path,
    *,
    qa_ids: Sequence[str] | None = None,
    shard: tuple[int, int] = (0, 1),
    flush_rows: int = GENERATOR_FLUSH_ROWS,
) -> int:
    """Answer the questions of this shard that have no answer yet. Returns the number asked in this call.

    Questions about several ECGs (``Question.ecg_ids``) go to ``model.answer_multi``; the others to ``model.answer``."""
    store = RunStore(out, "qa_id")
    questions = {q.qa_id: q for q in source.questions(qa_ids)}
    mine = shard_of(list(questions), shard)
    _write_manifest(store.out, model, source, shard, len(mine))
    done = store.done()
    todo = [questions[q] for q in mine if q not in done]
    buffer: list[dict[str, Any]] = []
    for batch in batches(todo, model.batch_size):
        answers: list[Answer]
        if any(q.ecg_ids for q in batch):
            if not all(q.ecg_ids for q in batch) or not isinstance(model, MultiECGGenerator):
                raise TypeError(f"{model.name}: questions about several ECGs need a MultiECGGenerator (answer_multi)")
            ids = sorted({e for q in batch for e in q.ecg_ids})
            by_id = dict(zip(ids, source.records(ids, model.needs), strict=True))
            answers = model.answer_multi([(q, [by_id[e] for e in q.ecg_ids]) for q in batch])
        else:
            if not isinstance(model, Generator):
                raise TypeError(f"{model.name} answers only questions about several ECGs")
            ecgs = sorted({q.ecg_id for q in batch})
            records = dict(zip(ecgs, source.records(ecgs, model.needs), strict=True))
            answers = model.answer([(q, records[q.ecg_id]) for q in batch])
        if len(answers) != len(batch):
            raise ValueError(f"{model.name}.answer returned {len(answers)} answers for {len(batch)} questions")
        for q, a in zip(batch, answers, strict=True):
            buffer.append(
                {
                    "qa_id": q.qa_id,
                    "answer_text": a.text,
                    "answer_raw": a.raw,
                    "error": a.error,
                    "extra": json.dumps(dict(a.extra)),
                }
            )
        if len(buffer) >= flush_rows:
            store.write(pd.DataFrame(buffer), shard)
            buffer = []
    if buffer:
        store.write(pd.DataFrame(buffer), shard)
    return len(todo)


def map_heads(
    native: pd.DataFrame, head_map: pd.DataFrame, include: frozenset[str] = frozenset({"exact"})
) -> pd.DataFrame:
    """Benchmark predictions (``ecg_id, head, value``) from native outputs (``ecg_id`` + one column per output).

    ``head_map`` columns: ``head`` (benchmark head), ``outputs`` (native output names joined by ``|``), ``transform``
    (identity, negate, max, mean) and ``match`` (exact or close; only the kinds in ``include`` are used).
    """
    rows = []
    for spec in head_map.itertuples(index=False):
        if spec.match not in include:
            continue
        cols = str(spec.outputs).split("|")
        unknown = [c for c in cols if c not in native.columns]
        if unknown:
            raise KeyError(f"head {spec.head}: unknown output(s) {unknown}")
        if spec.transform not in TRANSFORMS:
            raise ValueError(f"head {spec.head}: unknown transform {spec.transform!r}")
        if spec.transform in {"identity", "negate"} and len(cols) != 1:
            raise ValueError(f"head {spec.head}: {spec.transform} takes exactly one output")
        value = TRANSFORMS[str(spec.transform)](native[cols].to_numpy(dtype=np.float64))
        rows.append(pd.DataFrame({"ecg_id": native["ecg_id"].to_numpy(), "head": spec.head, "value": value}))
    mapped: pd.DataFrame = (
        pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["ecg_id", "head", "value"])
    )
    return mapped
