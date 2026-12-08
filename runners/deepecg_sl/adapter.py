"""DeepECG-SL: EfficientNetV2 for the 77 diagnostic classes (published baseline).

Same weights, input scaling and output as the published benchmark run: the TorchScript model from Hugging Face
``heartwise/EfficientNetV2_77_Classes``, input in mV multiplied by 1/0.0048 (as in the DeepECG Docker wrapper),
sigmoid outputs in the order of the 77 classes. The released waveforms are already the DeepECG preprocessing output,
so no other preprocessing is applied.

    deepecg-bench run --model runners.deepecg_sl.adapter:DeepECGSL --data DATA --out runs/deepecg_sl
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from deepecg_bench.inputs import ECGRecord, Needs

REPO = "heartwise/EfficientNetV2_77_Classes"
REVISION = "82274f2e6da2414ab37f209fd9bbb8d480f9543a"
FILENAME = "efficientnet_deepecg_unscaled.pt"
SHA256 = "247fa9b57dfc1f8ea2c968302a8e88cf6bbe0ba48f61a75468b8fa47d19568a4"
INPUT_SCALE = 1 / 0.0048

#: Model output order (the DeepECG class order, identical to the benchmark's label_vocabulary.json).
CLASSES = (
    "Sinusal",
    "Regular",
    "Monomorph",
    "QS complex in V1-V2-V3",
    "R complex in V5-V6",
    "T wave inversion (inferior - II, III, aVF)",
    "Left bundle branch block",
    "RaVL > 11 mm",
    "SV1 + RV5 or RV6 > 35 mm",
    "T wave inversion (lateral -I, aVL, V5-V6)",
    "T wave inversion (anterior - V3-V4)",
    "Left axis deviation",
    "Left ventricular hypertrophy",
    "Bradycardia",
    "Q wave (inferior - II, III, aVF)",
    "Afib",
    "Irregularly irregular",
    "Atrial tachycardia (>= 100 BPM)",
    "Nonspecific intraventricular conduction delay",
    "Premature ventricular complex",
    "Polymorph",
    "T wave inversion (septal- V1-V2)",
    "Right bundle branch block",
    "Ventricular paced",
    "ST elevation (anterior - V3-V4)",
    "ST elevation (septal - V1-V2)",
    "1st degree AV block",
    "Premature atrial complex",
    "Atrial flutter",
    "rSR' in V1-V2",
    "qRS in V5-V6-I, aVL",
    "Left anterior fascicular block",
    "Right axis deviation",
    "2nd degree AV block - mobitz 1",
    "ST depression (inferior - II, III, aVF)",
    "Acute pericarditis",
    "ST elevation (inferior - II, III, aVF)",
    "Low voltage",
    "Regularly irregular",
    "Junctional rhythm",
    "Left atrial enlargement",
    "ST elevation (lateral - I, aVL, V5-V6)",
    "Atrial paced",
    "Right ventricular hypertrophy",
    "Delta wave",
    "Wolff-Parkinson-White (Pre-excitation syndrome)",
    "Prolonged QT",
    "ST depression (anterior - V3-V4)",
    "QRS complex negative in III",
    "Q wave (lateral- I, aVL, V5-V6)",
    "Supraventricular tachycardia",
    "ST downslopping",
    "ST depression (lateral - I, avL, V5-V6)",
    "2nd degree AV block - mobitz 2",
    "U wave",
    "R/S ratio in V1-V2 >1",
    "RV1 + SV6 > 11 mm",
    "Left posterior fascicular block",
    "Right atrial enlargement",
    "ST depression (septal- V1-V2)",
    "Q wave (septal- V1-V2)",
    "Q wave (anterior - V3-V4)",
    "ST upslopping",
    "Right superior axis",
    "Ventricular tachycardia",
    "ST elevation (posterior - V7-V8-V9)",
    "Ectopic atrial rhythm (< 100 BPM)",
    "Lead misplacement",
    "Third Degree AV Block",
    "Acute MI",
    "Early repolarization",
    "Q wave (posterior - V7-V9)",
    "Bi-atrial enlargement",
    "LV pacing",
    "Brugada",
    "Ventricular Rhythm",
    "no_qrs",
)


def verified(path: str | Path, sha256: str) -> Path:
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(f"{path}: SHA-256 {digest} does not match the pinned {sha256}")
    return Path(path)


class DeepECGSL:
    name = "deepecg_sl_efficientnetv2"
    needs = Needs(signal=True)
    batch_size = 256
    outputs = tuple(f"dx:{c}" for c in CLASSES)
    card: ClassVar[dict[str, Any]] = {
        "weights": f"huggingface.co/{REPO}@{REVISION}/{FILENAME}",
        "sha256": SHA256,
        "licence": "Apache-2.0 (model card)",
        "input": "12 x 2500 mV at 250 Hz, multiplied by 1/0.0048; sigmoid outputs",
    }

    def __init__(self, device: str = "cuda", weights: str | None = None) -> None:
        import torch

        if weights is None:
            from huggingface_hub import hf_hub_download

            weights = hf_hub_download(REPO, FILENAME, revision=REVISION)
        self._torch = torch
        self.device = device
        self.model = torch.jit.load(str(verified(weights, SHA256)), map_location=device).eval()

    def predict(self, batch: Sequence[ECGRecord]) -> np.ndarray:
        torch = self._torch
        x = np.stack([r.signal for r in batch]).astype(np.float32)
        with torch.inference_mode():
            out = torch.sigmoid(self.model(torch.from_numpy(x).to(self.device) * INPUT_SCALE))
        return out.float().cpu().numpy()
