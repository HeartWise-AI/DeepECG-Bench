"""Clinical-efficacy scoring of free text with the HeartWise BERT report labeler.

Model: huggingface.co/heartwise/Bert_diagnosis2classification_En_Fr (BertForSequenceClassification, 77 sigmoid
outputs in label_vocabulary.json order; English and French). Per-class thresholds (labeler_thresholds.json) are
copied from HeartWise-AI/ECG_tokenizer utils/constants.py, the values used to score DeepECG-Tok.
The labeler reads a generated report; its 77 labels are compared with the released labels of the ECG.
Needs torch and transformers (optional dependencies, only for this metric).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

THRESHOLDS_FILE = Path(__file__).with_name("labeler_thresholds.json")


class BertLabeler:
    def __init__(self, model_dir, classes, device: str = None, batch_size: int = 64, max_length: int = 512):
        import torch
        from transformers import BertForSequenceClassification, BertTokenizer

        thresholds = json.loads(THRESHOLDS_FILE.read_text())["thresholds"]
        if list(thresholds) != list(classes):
            raise ValueError("labeler thresholds do not follow the release class order")
        self.classes = list(classes)
        self.thresholds = np.array([thresholds[c] for c in self.classes])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = BertTokenizer.from_pretrained(model_dir)
        self.model = (
            BertForSequenceClassification.from_pretrained(model_dir, num_labels=len(self.classes), use_safetensors=True)
            .to(self.device)
            .eval()
        )
        self.batch_size, self.max_length, self._torch = batch_size, max_length, torch
        self._cache = {}

    def probabilities(self, texts) -> np.ndarray:
        """(n_texts, 77) sigmoid outputs; identical texts are run once."""
        texts = ["" if t is None else str(t).strip() for t in texts]
        todo = sorted({t for t in texts if t and t not in self._cache})
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i : i + self.batch_size]
            enc = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
            with self._torch.no_grad():
                p = self._torch.sigmoid(self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits)
            for t, row in zip(batch, p.float().cpu().numpy()):
                self._cache[t] = row
        empty = np.zeros(len(self.classes))
        return np.vstack([self._cache.get(t, empty) if t else empty for t in texts])

    def predict(self, texts) -> np.ndarray:
        """(n_texts, 77) boolean labels; an empty text has no label."""
        return self.probabilities(texts) >= self.thresholds


class CachedLabels:
    """Labeler outputs computed beforehand (BertLabeler.predict on every text needed); no model, picklable."""

    def __init__(self, texts, labels: np.ndarray):
        self._rows = {("" if t is None else str(t).strip()): row for t, row in zip(texts, labels)}
        self._width = labels.shape[1]

    def predict(self, texts) -> np.ndarray:
        rows = []
        for t in texts:
            t = "" if t is None else str(t).strip()
            if t and t not in self._rows:
                raise KeyError("text was not labelled beforehand")
            rows.append(
                self._rows.get(t, np.zeros(self._width, dtype=bool)) if t else np.zeros(self._width, dtype=bool)
            )
        return np.vstack(rows)
