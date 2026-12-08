"""ECGFounder with its released 150-class head (third-party baseline; published benchmark run).

Same weights and preprocessing as the published run: Hugging Face ``PKUDigitalHealth/ECGFounder`` @ d9b17939,
``12_lead_ECGFounder.pth``; the repository's Net1D (in_channels 12, base_filters 64, n_classes 150); the released 250 Hz
waveform linearly interpolated to 5,000 samples (the repository's ``resample_unequal``), ``filter_bandpass`` at 500 Hz
(50 Hz notch, 0.67-40 Hz band-pass, median-filter baseline removal), one z-score over the 12 x 5,000 array, sigmoid.
Outputs keep the model's own label names (``vendor/tasks.txt``); ``heads.csv`` maps them to benchmark heads.

    deepecg-bench run --model runners.ecgfounder.adapter:ECGFounder --data DATA --out runs/ecgfounder
    deepecg-bench collect --out runs/ecgfounder --data DATA --heads runners/ecgfounder/heads.csv
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from scipy.interpolate import interp1d

from deepecg_bench.inputs import ECGRecord, Needs

from .vendor.filtering import filter_bandpass

REPO = "PKUDigitalHealth/ECGFounder"
REVISION = "d9b1793951b2342f5f7e84f1ac03cd37f8a08724"
FILENAME = "12_lead_ECGFounder.pth"
SHA256 = "ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997"
VENDOR = Path(__file__).with_name("vendor")
TASKS = tuple(line.strip() for line in (VENDOR / "tasks.txt").read_text().splitlines() if line.strip())


def resample_unequal(ts: np.ndarray, fs_in: float, fs_out: int) -> np.ndarray:
    """The repository's dataset.py resample_unequal (``fs_out`` is the number of output samples, as used there)."""
    t = ts.shape[1] / fs_in
    x_old = np.linspace(0, t, num=ts.shape[1], endpoint=True)
    x_new = np.linspace(0, t, num=int(fs_out), endpoint=True)
    out = np.zeros((ts.shape[0], int(fs_out)))
    for i in range(ts.shape[0]):
        out[i] = interp1d(x_old, ts[i], kind="linear")(x_new)
    return out


def prep(x250: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x250, dtype=np.float64), nan=0.0)
    x = resample_unequal(x, 250, 5000)
    x = filter_bandpass(x, 500)
    return ((x - np.mean(x)) / (np.std(x) + 1e-8)).astype(np.float32)


class ECGFounder:
    name = "ecgfounder"
    needs = Needs(signal=True)  # leads I, II, III, aVR, aVL, aVF, V1-V6 (PTB-XL order)
    batch_size = 64
    outputs = TASKS
    card: ClassVar[dict[str, Any]] = {
        "weights": f"huggingface.co/{REPO}@{REVISION}/{FILENAME}",
        "code": "github.com/PKUDigitalHealth/ECGFounder@04edac702b61 (net1d.py, filter_bandpass; MIT)",
        "sha256": SHA256,
        "licence": "MIT",
        "input": "250 Hz -> 5,000 samples (linear), filter_bandpass(500 Hz), one z-score; sigmoid of 150 logits",
    }

    def __init__(self, device: str = "cuda", weights: str | None = None) -> None:
        import torch

        from .vendor.net1d import Net1D

        if weights is None:
            from huggingface_hub import hf_hub_download

            weights = hf_hub_download(REPO, FILENAME, revision=REVISION)
        assert len(TASKS) == 150, len(TASKS)
        model = Net1D(
            in_channels=12, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16, verbose=False,
            use_bn=False, use_do=False, n_classes=150,
        )  # fmt: skip
        digest = hashlib.sha256(Path(weights).read_bytes()).hexdigest()
        if digest != SHA256:
            raise ValueError(f"{weights}: SHA-256 {digest} does not match the pinned {SHA256}")
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        log = model.load_state_dict(ck["state_dict"], strict=False)
        if log.missing_keys:
            raise ValueError(f"weights are missing {len(log.missing_keys)} keys, e.g. {log.missing_keys[:3]}")
        self._torch = torch
        self.device = device
        self.model = model.to(device).eval()

    def predict(self, batch: Sequence[ECGRecord]) -> np.ndarray:
        torch = self._torch
        x = np.stack([prep(r.signal) for r in batch])
        with torch.no_grad():
            return torch.sigmoid(self.model(torch.from_numpy(x).to(self.device))).cpu().numpy()
