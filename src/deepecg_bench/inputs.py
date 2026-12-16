"""What a model may see: ECG signals, ECG page images, declared metadata columns and question text.

An :class:`InputSource` never exposes labels or reference answers, so a model adapter cannot read them by accident.
A question may be about several ECGs (longitudinal questions): it then carries ``ecg_ids`` (Image 1, 2, ... order) and
``images`` (the prepared images of that question, for example with acquisition-day stamps).
The source reads data as stored and only reorders leads; resampling and normalisation belong to each model adapter
(different models were trained with different preprocessing, and a shared preprocessing would change their outputs).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

#: metadata.csv columns a model may not read: ``ecg_type`` is the answer to the normal/abnormal question,
#: and the patient identifier is not an ECG input.
NOT_INPUTS = frozenset({"ecg_type", "patient_id"})

#: Columns of a questions file that a model may see. Reference answers, true days and patient identifiers are never
#: read, so a questions file with those columns can be passed as it is.
QUESTION_COLUMNS = ("qa_id", "ecg_id", "ecg_ids", "prompt", "images")

#: Lead order of the released records.
STANDARD_12: tuple[str, ...] = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


@dataclass(frozen=True)
class Needs:
    """What a model reads. ``leads`` is a permutation (or subset) of the standard 12 leads."""

    signal: bool = False
    image: bool = False
    metadata: tuple[str, ...] = ()
    leads: tuple[str, ...] = STANDARD_12


@dataclass(frozen=True)
class ECGRecord:
    ecg_id: str
    signal: npt.NDArray[np.float32] | None = None  # (n_leads, n_samples), mV, in Needs.leads order
    fs: float | None = None  # sampling frequency of ``signal`` as stored (Hz)
    image: Path | None = None  # ECG page image
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Question:
    qa_id: str
    ecg_id: str  # the ECG of a one-ECG question; for a several-ECG question, the first of ``ecg_ids``
    prompt: str
    ecg_ids: tuple[str, ...] = ()  # several-ECG question: the ECGs in the order the prompt names them (Image 1, 2, ...)
    images: tuple[Path, ...] = ()  # several-ECG question: its prepared images (one per ECG, or one side-by-side image)


class InputSource(Protocol):
    def ecg_ids(self) -> Sequence[str]: ...

    def questions(self, qa_ids: Iterable[str] | None = None) -> Sequence[Question]: ...

    def records(self, ecg_ids: Sequence[str], needs: Needs) -> list[ECGRecord]: ...


class WFDBSource:
    """A dataset folder in the PhysioNet layout: ``record_list.csv`` + WFDB records, ``metadata.csv``,
    ``qa_pairs.parquet`` and, when present, ECG page images in ``pages/<record path>.png``.

    ``questions``: another questions file (parquet or CSV), for example longitudinal questions; only
    :data:`QUESTION_COLUMNS` are read. ``ecg_ids`` and ``images`` are JSON lists; image paths are relative to
    ``images`` (the folder of the prepared images)."""

    def __init__(
        self,
        root: str | Path,
        pages: str | Path | None = None,
        questions: str | Path | None = None,
        images: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self._records = pd.read_csv(self.root / "record_list.csv", dtype={"ecg_id": str}).set_index("ecg_id")
        self._pages = Path(pages) if pages is not None else self.root / "pages"
        self._questions = Path(questions) if questions is not None else None
        self._images = Path(images) if images is not None else None
        self._metadata: pd.DataFrame | None = None
        self._qa: pd.DataFrame | None = None

    def ecg_ids(self) -> list[str]:
        return sorted(self._records.index)

    def record_path(self, ecg_id: str) -> str:
        """Path of the WFDB record relative to the dataset folder, without extension."""
        return str(self._records.at[ecg_id, "path"])

    def _read_questions(self) -> pd.DataFrame:
        if self._questions is None:
            return pd.read_parquet(self.root / "qa_pairs.parquet", columns=["qa_id", "ecg_id", "prompt"])
        if self._questions.suffix == ".parquet":
            import pyarrow.parquet as pq

            cols = [c for c in QUESTION_COLUMNS if c in pq.read_schema(self._questions).names]
            table = pd.read_parquet(self._questions, columns=cols)
        else:
            table = pd.read_csv(self._questions, dtype=str, keep_default_na=False)
            table = table[[c for c in QUESTION_COLUMNS if c in table.columns]]
        if "ecg_id" not in table.columns:
            table["ecg_id"] = table["ecg_ids"].map(lambda v: json.loads(v)[0])
        result: pd.DataFrame = table
        return result

    def _question(self, row: Mapping[Any, Any]) -> Question:
        ecg_ids = tuple(str(e) for e in json.loads(str(row["ecg_ids"]))) if "ecg_ids" in row else ()
        images: tuple[Path, ...] = ()
        if "images" in row and str(row["images"]):
            folder = self._images if self._images is not None else Path()
            images = tuple(folder / str(p) for p in json.loads(str(row["images"])))
        return Question(str(row["qa_id"]), str(row["ecg_id"]), str(row["prompt"]), ecg_ids, images)

    def questions(self, qa_ids: Iterable[str] | None = None) -> list[Question]:
        if self._qa is None:
            self._qa = self._read_questions()
        qa = self._qa
        if qa_ids is not None:
            wanted = set(qa_ids)
            qa = qa[qa.qa_id.isin(wanted)]
            missing = wanted - set(qa.qa_id)
            if missing:
                raise KeyError(f"{len(missing)} question ids are not in {self.root}")
        qa = qa.sort_values("qa_id")
        if "ecg_ids" in qa.columns or "images" in qa.columns:
            return [self._question(row) for row in qa.to_dict(orient="records")]
        return [Question(str(q), str(e), str(p)) for q, e, p in zip(qa.qa_id, qa.ecg_id, qa.prompt, strict=True)]

    def records(self, ecg_ids: Sequence[str], needs: Needs) -> list[ECGRecord]:
        meta = self._metadata_for(ecg_ids, needs.metadata)
        return [self._record(e, needs, meta.get(e, {})) for e in ecg_ids]

    def _record(self, ecg_id: str, needs: Needs, metadata: Mapping[str, object]) -> ECGRecord:
        path = self.record_path(ecg_id)
        signal, fs = None, None
        if needs.signal:
            import wfdb  # optional dependency: pip install deepecg-bench[run]

            rec = wfdb.rdrecord(str(self.root / path))
            order = [rec.sig_name.index(lead) for lead in needs.leads]
            signal = np.ascontiguousarray(rec.p_signal[:, order].T, dtype=np.float32)
            fs = float(rec.fs)
        image = None
        if needs.image:
            image = self._pages / f"{path}.png"
            if not image.exists():
                raise FileNotFoundError(f"no ECG page image for {ecg_id} under {self._pages}")
        return ECGRecord(ecg_id, signal, fs, image, metadata)

    def _metadata_for(self, ecg_ids: Sequence[str], columns: tuple[str, ...]) -> dict[str, dict[str, object]]:
        if not columns:
            return {}
        refused = NOT_INPUTS.intersection(columns)
        if refused:
            raise ValueError(f"metadata column(s) {sorted(refused)} cannot be model inputs")
        if self._metadata is None:
            self._metadata = pd.read_csv(self.root / "metadata.csv", low_memory=False).set_index("ecg_id")
        missing = [c for c in columns if c not in self._metadata.columns]
        if missing:
            raise KeyError(f"metadata column(s) not in metadata.csv: {missing}")
        rows = self._metadata.loc[list(ecg_ids), list(columns)]
        return {str(e): {c: row[c] for c in columns} for e, row in rows.iterrows()}
