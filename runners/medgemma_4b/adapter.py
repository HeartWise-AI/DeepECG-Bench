"""MedGemma-4B-it (google/medgemma-4b-it): a general medical vision-language model that reads the ECG page image.

As the published run: ``AutoModelForImageTextToText`` in bfloat16; the processor's chat template as on the model card,
with the system message "You are an expert cardiologist." (the card uses "You are an expert radiologist." for X-rays)
and a user turn with the question text followed by the page image; greedy decoding, at most 1,024 new tokens, one
question per call. Image: the page from ``deepecg-bench render`` (1,250 x 625), RGBA put on white.

Questions about several ECGs (``deepecg-bench longitudinal``): ``answer_multi`` gives the question text, then the
question's prepared images in order (Image 1 to n, with the day stamps of conditions A and D, or one side-by-side
image), as the published longitudinal run; same system message and decoding.

The weights are gated on Hugging Face: accept Google's Health AI Developer Foundations terms on the model page and log
in (``huggingface-cli login``) before the first run.

    deepecg-bench run --model runners.medgemma_4b.adapter:MedGemma4B --data DATA --ids QUESTIONS.csv \
        --out runs/medgemma_4b_image   (QUESTIONS.csv: a qa_id column)
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from deepecg_bench.inputs import ECGRecord, Needs, Question
from deepecg_bench.models import Answer

REPO = "google/medgemma-4b-it"
REVISION = "290cda5eeccbee130f987c4ad74a59ae6f196408"
SYSTEM = "You are an expert cardiologist."
MAX_NEW_TOKENS = 1024


def load_page(path: str | Path) -> Any:
    from PIL import Image

    im = Image.open(path)
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return bg
    return im.convert("RGB")


class MedGemma4B:
    name = "medgemma_4b_image"
    needs = Needs(image=True)
    batch_size = 1
    card: ClassVar[dict[str, Any]] = {
        "weights": f"huggingface.co/{REPO}@{REVISION}",
        "licence": "Health AI Developer Foundations terms (gated)",
        "input": "ECG page image; system 'You are an expert cardiologist.'; bfloat16, greedy, 1,024 new tokens",
    }

    def __init__(self, device: str = "cuda") -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self.proc = AutoProcessor.from_pretrained(REPO, revision=REVISION)
        self.model = AutoModelForImageTextToText.from_pretrained(
            REPO, revision=REVISION, torch_dtype=torch.bfloat16, device_map=device
        ).eval()

    def _answer_one(self, question: Question, record: ECGRecord) -> Answer:
        assert record.image is not None
        return self._generate(question.prompt, [record.image])

    def _generate(self, prompt: str, images: Sequence[str | Path]) -> Answer:
        torch = self._torch
        t0 = time.time()
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        content += [{"type": "image", "image": load_page(p)} for p in images]
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": content},
        ]
        inp = self.proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device, dtype=torch.bfloat16)
        n_in = inp["input_ids"].shape[-1]
        with torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        gen = out[0][n_in:]
        text = self.proc.decode(gen, skip_special_tokens=True).strip()
        return Answer(text=text, extra={"n_new_tokens": int(gen.shape[0]), "seconds": round(time.time() - t0, 2)})

    def answer(self, batch: Sequence[tuple[Question, ECGRecord]]) -> list[Answer]:
        return [self._answer_one(q, r) for q, r in batch]

    def answer_multi(self, batch: Sequence[tuple[Question, Sequence[ECGRecord]]]) -> list[Answer]:
        """Several ECGs: the question's prepared images (else the plain pages), in order, after the question text."""
        out = []
        for q, records in batch:
            images = list(q.images) or [r.image for r in records if r.image is not None]
            out.append(self._generate(q.prompt, images))
        return out
