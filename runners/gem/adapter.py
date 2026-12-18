"""GEM-7B (LANSG/GEM): an ECG model that reads the ECG page image and the 12-lead signal (third-party baseline).

Loaded and prompted as the published run, which follows the repository's evaluation script
``llava/eval/model_ecg_resume.py`` (github.com/lanxiang1017/GEM @c8a580f): ``load_pretrained_model(path, None, "GEM")``;
conversation template ``llava_v1`` with ``"<image>\\n" + question``; the page through ``process_images`` (the released
``image_aspect_ratio: "ori"``); the signal as a float16 (12, 5,000) tensor in mV; fp16, greedy, 1 beam, at most 1,024
new tokens, one question per call. Signal: the released waveform (250 Hz) resampled to 500 Hz with
``scipy.signal.resample_poly(x, 2, 1)``, leads in the order of GEM's training files (MIMIC-IV-ECG: I, II, III, aVR, aVF,
aVL, V1-V6; GEM's loader does not reorder). Image: the page from ``deepecg-bench render``, RGBA put on white.

Questions about several ECGs (``deepecg-bench longitudinal``): ``answer_multi`` writes "Image k: <image>" on one line
per prepared image of the question (with the day stamps of conditions A and D), then the question; the images go
through ``process_images`` together and image k is paired with the signal of ECG k (a (n, 12, 5,000) tensor), as the
published longitudinal run; same template and decoding.

The released config.json points the ECG tower to a placeholder. Download ``cpt_wfep_epoch_20.pt`` (ECG-CoCa) from the
authors' link in the GEM README and pass it as ``ecg_tower``; the runner checks its SHA-256 and writes a copy of the
config with that path into ``work_dir``.

    deepecg-bench run --model runners.gem.adapter:GEM --model-arg ecg_tower=/path/cpt_wfep_epoch_20.pt \
        --data DATA --ids QUESTIONS.csv --out runs/gem_7b   (QUESTIONS.csv: a qa_id column)
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from scipy.signal import resample_poly

from deepecg_bench.inputs import ECGRecord, Needs, Question
from deepecg_bench.models import Answer

REPO = "LANSG/GEM"
REVISION = "69ae5d620e7bbca8c9c6e76d0f75ae160ac137fa"
CODE = "github.com/lanxiang1017/GEM@c8a580faae819c57c008e94fa080f5d3c6881769"
ECG_TOWER_SHA256 = "64c8acfc389018f1e91c69973869c6fe8a199afbd608726f3c78d0a14961f631"
GEM_LEADS = ("I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6")
MAX_NEW_TOKENS = 1024


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def signal_500hz(signal: np.ndarray) -> np.ndarray:
    """(12, 2500) mV at 250 Hz in GEM's lead order -> (12, 5000) float32 at 500 Hz, non-finite values set to 0."""
    x = resample_poly(np.asarray(signal, dtype=np.float64), 2, 1, axis=1)
    x[~np.isfinite(x)] = 0
    return x.astype(np.float32)


def load_page(path: str | Path) -> Any:
    from PIL import Image

    im = Image.open(path)
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return bg
    return im.convert("RGB")


def model_dir(ecg_tower: str, work_dir: str | Path) -> Path:
    """The pinned Hugging Face snapshot, linked into ``work_dir`` with config.json pointing to ``ecg_tower``."""
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(REPO, revision=REVISION))
    out = Path(work_dir) / REVISION
    out.mkdir(parents=True, exist_ok=True)
    for f in snapshot.iterdir():
        if f.name != "config.json" and not (out / f.name).exists():
            (out / f.name).symlink_to(f.resolve())
    config = json.loads((snapshot / "config.json").read_text())
    config["mm_ecg_tower"] = str(Path(ecg_tower).resolve())
    (out / "config.json").write_text(json.dumps(config, indent=2))
    return out


class GEM:
    name = "gem_7b"
    needs = Needs(signal=True, image=True, leads=GEM_LEADS)
    batch_size = 1
    card: ClassVar[dict[str, Any]] = {
        "weights": f"huggingface.co/{REPO}@{REVISION}",
        "ecg_tower": f"ECG-CoCa cpt_wfep_epoch_20.pt (authors' Google Drive), sha256 {ECG_TOWER_SHA256}",
        "code": CODE,
        "licence": "Apache-2.0 (code); see the model card for the weights",
        "input": "page image (process_images, 'ori') + signal resampled to 500 Hz, MIMIC lead order; fp16, greedy",
    }

    def __init__(self, ecg_tower: str, work_dir: str = ".gem_model", device: str = "cuda") -> None:
        digest = sha256_file(ecg_tower)
        if digest != ECG_TOWER_SHA256:
            raise ValueError(f"{ecg_tower}: SHA-256 {digest} does not match the pinned ECG-CoCa checkpoint")
        import torch
        from llava.model.builder import load_pretrained_model

        path = model_dir(ecg_tower, work_dir)
        self.tok, self.model, self.proc, _ = load_pretrained_model(str(path), None, "GEM", device=device)
        self.model.eval()
        self.device = device
        self._torch = torch

    def _prompt_ids(self, question: str) -> Any:
        from llava.constants import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import tokenizer_image_token

        if self.model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + question
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + question
        conv = conv_templates["llava_v1"].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        ids = tokenizer_image_token(conv.get_prompt(), self.tok, IMAGE_TOKEN_INDEX, return_tensors="pt")
        return ids.unsqueeze(0).to(self.device)

    def _answer_one(self, question: Question, record: ECGRecord) -> Answer:
        from llava.mm_utils import process_images

        torch = self._torch
        assert record.signal is not None and record.image is not None
        t0 = time.time()
        image = load_page(record.image)
        img = process_images([image], self.proc, self.model.config)[0]
        ecg = torch.Tensor(signal_500hz(record.signal)).half()
        with torch.inference_mode():
            out = self.model.generate(
                self._prompt_ids(question.prompt), ecgs=ecg, images=img.unsqueeze(0).half().to(self.device),
                image_sizes=[image.size], do_sample=False, temperature=0, top_p=None, num_beams=1,
                max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
            )  # fmt: skip
        text = self.tok.batch_decode(out, skip_special_tokens=True)[0].strip()
        # n_new_tokens counts the leading BOS of transformers 4.37 outputs (a limit hit shows as 1,025)
        return Answer(text=text, extra={"n_new_tokens": int(out.shape[-1]), "seconds": round(time.time() - t0, 2)})

    def answer(self, batch: Sequence[tuple[Question, ECGRecord]]) -> list[Answer]:
        return [self._answer_one(q, r) for q, r in batch]

    def _answer_several(self, question: Question, records: Sequence[ECGRecord]) -> Answer:
        from llava.constants import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token

        torch = self._torch
        t0 = time.time()
        paths = list(question.images) or [r.image for r in records if r.image is not None]
        tag = (
            DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
            if self.model.config.mm_use_im_start_end
            else DEFAULT_IMAGE_TOKEN
        )
        qs = "".join(f"Image {k}: {tag}\n" for k in range(1, len(paths) + 1)) + question.prompt
        conv = conv_templates["llava_v1"].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        ids = tokenizer_image_token(conv.get_prompt(), self.tok, IMAGE_TOKEN_INDEX, return_tensors="pt")
        images = [load_page(p) for p in paths]
        tensors = process_images(images, self.proc, self.model.config)
        if isinstance(tensors, list):
            tensors = [t.half().to(self.device) for t in tensors]
        else:
            tensors = tensors.half().to(self.device)
        ecgs = torch.stack([torch.Tensor(signal_500hz(r.signal)).half() for r in records if r.signal is not None])
        with torch.inference_mode():
            out = self.model.generate(
                ids.unsqueeze(0).to(self.device), images=tensors, image_sizes=[im.size for im in images],
                do_sample=False, temperature=0, top_p=None, num_beams=1, max_new_tokens=MAX_NEW_TOKENS,
                use_cache=True, ecgs=ecgs,
            )  # fmt: skip
        text = self.tok.batch_decode(out, skip_special_tokens=True)[0].strip()
        return Answer(text=text, extra={"n_new_tokens": int(out.shape[-1]), "seconds": round(time.time() - t0, 2)})

    def answer_multi(self, batch: Sequence[tuple[Question, Sequence[ECGRecord]]]) -> list[Answer]:
        return [self._answer_several(q, rs) for q, rs in batch]
