"""Small models for the run-layer tests (no weights, deterministic)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np

from deepecg_bench.inputs import ECGRecord, Needs, Question
from deepecg_bench.models import Answer


class FakeClassifier:
    """Outputs lead-I statistics; can be told to crash after some calls (to test resuming)."""

    name = "fake_classifier"
    needs = Needs(signal=True, leads=("II", "I"))
    batch_size = 3
    outputs = ("lead1_mean", "lead1_max", "lead2_std")
    card: ClassVar[dict[str, Any]] = {"weights": "none"}

    def __init__(self, crash_after: int | str = -1) -> None:
        self.crash_after = int(crash_after)
        self.calls = 0

    def predict(self, batch: Sequence[ECGRecord]) -> np.ndarray:
        self.calls += 1
        if self.crash_after >= 0 and self.calls > self.crash_after:
            raise RuntimeError("simulated crash")
        out = []
        for r in batch:
            assert r.signal is not None and r.signal.shape == (2, 2500) and r.fs == 250.0
            lead2, lead1 = r.signal  # Needs.leads = (II, I)
            out.append([lead1.mean(), lead1.max(), lead2.std()])
        return np.asarray(out)


class FakeGenerator:
    """Answers from the declared metadata; the first call fails for one question (to test retries)."""

    name = "fake_generator"
    needs = Needs(image=True, metadata=("RestingECG_PatientDemographics_PatientAge",))
    batch_size = 4
    card: ClassVar[dict[str, Any]] = {"prompt": "none"}

    def __init__(self, fail_first: str = "") -> None:
        self.fail_first = fail_first
        self.failed = False

    def answer(self, batch: Sequence[tuple[Question, ECGRecord]]) -> list[Answer]:
        out = []
        for q, r in batch:
            assert r.image is not None and r.image.exists() and r.signal is None
            if q.qa_id == self.fail_first and not self.failed:
                self.failed = True
                out.append(Answer(text="", error="timeout"))
                continue
            age = r.metadata["RestingECG_PatientDemographics_PatientAge"]
            out.append(Answer(text=f"Yes. Age {age}.", raw=f"<think>x</think>Yes. Age {age}.", extra={"tokens": 7}))
        return out
