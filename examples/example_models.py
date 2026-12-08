"""Two minimal models that show the interfaces. Copy one and replace the body of ``predict`` or ``answer``.

    deepecg-bench run --model examples.example_models:HeartRateClassifier --data DATA --out runs/hr
    deepecg-bench collect --out runs/hr --data DATA
    deepecg-bench validate --predictions runs/hr/predictions.parquet

(Run from the repository root so that ``examples`` can be imported, or put your model in your own package.)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np

from deepecg_bench.inputs import ECGRecord, Needs, Question
from deepecg_bench.models import Answer

RATE = "RestingECG_OriginalRestingECGMeasurements_VentricularRate"


class HeartRateClassifier:
    """Scores two diagnostic heads from the machine-measured heart rate only (a weak, transparent baseline)."""

    name = "heart_rate_baseline"
    needs = Needs(metadata=(RATE,))  # no signal needed
    batch_size = 256
    outputs = ("dx:Bradycardia", "dx:Atrial tachycardia (>= 100 BPM)")  # named as benchmark heads: no heads.csv needed
    card: ClassVar[dict[str, Any]] = {"weights": "none", "licence": "MIT"}

    def predict(self, batch: Sequence[ECGRecord]) -> np.ndarray:
        rate = np.array([float(r.metadata[RATE]) for r in batch])
        return np.column_stack([60.0 - rate, rate - 100.0])  # higher = more likely


class AlwaysYesGenerator:
    """Answers "Yes" to every question (the floor for yes/no questions)."""

    name = "always_yes"
    needs = Needs()  # reads nothing
    batch_size = 64
    card: ClassVar[dict[str, Any]] = {"prompt": "none", "decoding": "none"}

    def answer(self, batch: Sequence[tuple[Question, ECGRecord]]) -> list[Answer]:
        return [Answer(text="Yes") for _ in batch]
