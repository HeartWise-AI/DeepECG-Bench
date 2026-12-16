"""The two model interfaces. A model is any class with these attributes and one method; no base class is required.

- :class:`Classifier`: per-ECG scores. ``predict`` returns one row per record and one column per name in ``outputs``
  (the model's own output names). A ``heads.csv`` table maps outputs to benchmark heads (see :mod:`.run`).
- :class:`Generator`: free-text answers to questions about an ECG.
- :class:`MultiECGGenerator`: free-text answers to questions about several ECGs of one patient (longitudinal questions):
  ``answer_multi`` receives each question with its records, in the order the question names them (Image 1, 2, ...);
  ``Question.images`` holds the prepared images of the question when the model reads images.

``card`` describes the model for the run manifest: weights (repository, revision, SHA-256), code pins, licence, and for
generators the prompt template and decoding settings. Load a model with ``--model package.module:Class``.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from .inputs import ECGRecord, Needs, Question


@dataclass(frozen=True)
class Answer:
    text: str  # the answer that is scored
    raw: str | None = None  # the untouched model output, when ``text`` was post-processed
    error: str | None = None  # set when no answer could be produced; the question is retried on resume
    extra: Mapping[str, float | int | str] = field(default_factory=dict)  # e.g. token counts


@runtime_checkable
class Classifier(Protocol):
    name: str
    needs: Needs
    batch_size: int
    outputs: tuple[str, ...]
    card: Mapping[str, Any]

    def predict(self, batch: Sequence[ECGRecord]) -> npt.NDArray[np.floating[Any]]: ...


@runtime_checkable
class Generator(Protocol):
    name: str
    needs: Needs
    batch_size: int
    card: Mapping[str, Any]

    def answer(self, batch: Sequence[tuple[Question, ECGRecord]]) -> list[Answer]: ...


@runtime_checkable
class MultiECGGenerator(Protocol):
    name: str
    needs: Needs
    batch_size: int
    card: Mapping[str, Any]

    def answer_multi(self, batch: Sequence[tuple[Question, Sequence[ECGRecord]]]) -> list[Answer]: ...


def load_model(spec: str, **kwargs: Any) -> Classifier | Generator | MultiECGGenerator:
    """Instantiate ``package.module:Class`` with ``kwargs`` and check that it is a Classifier or a Generator.

    Like ``python -m``, the current directory is searched too, so a model file next to where you run the command works.
    """
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"model must be given as package.module:Class, got {spec!r}")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError:
        cwd = str(Path.cwd())
        if cwd in sys.path:
            raise
        sys.path.insert(0, cwd)
        module = importlib.import_module(module_name)
    model = getattr(module, attr)(**kwargs)
    if isinstance(model, (Classifier, Generator, MultiECGGenerator)):
        return model
    raise TypeError(f"{spec} is neither a Classifier (predict) nor a Generator (answer or answer_multi)")
