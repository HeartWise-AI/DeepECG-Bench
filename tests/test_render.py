"""Page drawing (needs the [render] extra)."""

from __future__ import annotations

import hashlib
import importlib.metadata as md

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("PIL")

from PIL import Image

from deepecg_bench.cli import main
from deepecg_bench.inputs import WFDBSource
from deepecg_bench.render_page import render_training_page

#: The page of a fixed signal, as drawn when the renderer was verified pixel-identical to the DeepECG-PNG training
#: pages (DeepECG_Docker tests/test_pdf_inputs.py: matplotlib 3.10.9, Pillow 12.3.0 and 13.0.0).
GOLDEN_PIXELS_SHA256 = "c4fba3cc04ec22c3d577dc9c8c883e3f1a3f3e6bd41e4474cba235afbd8aefc7"
VERIFIED_MATPLOTLIB = "3.10.9"


@pytest.mark.skipif(md.version("matplotlib") != VERIFIED_MATPLOTLIB, reason="pixels verified with matplotlib 3.10.9")
def test_the_renderer_draws_the_verified_pixels():
    t = np.arange(2500) / 250.0
    leads = []
    for k in range(12):
        beat = sum(np.exp(-((t - c) ** 2) / (2 * 0.012**2)) for c in np.arange(0.4, 10, 0.85))
        sign = 1 if k % 3 else -1
        leads.append(np.round(sign * (150 + 20 * k) * beat + 40 * np.sin(2 * np.pi * (0.3 + 0.05 * k) * t)))
    page = render_training_page(np.stack(leads, axis=1))
    assert hashlib.sha256(np.asarray(page).tobytes()).hexdigest() == GOLDEN_PIXELS_SHA256


def test_cli_render_draws_one_page_per_record_and_keeps_existing(dataset, tmp_path):
    out = tmp_path / "pages"
    first = WFDBSource(dataset).ecg_ids()[0]
    main(["render", "--data", str(dataset), "--out", str(out), "--workers", "2"])
    pages = sorted(out.rglob("*.png"))
    assert len(pages) == len(WFDBSource(dataset).ecg_ids())
    page = out / f"{WFDBSource(dataset).record_path(first)}.png"
    with Image.open(page) as im:
        assert im.size == (1250, 625)
    stamp = page.stat().st_mtime_ns
    main(["render", "--data", str(dataset), "--out", str(out)])
    assert page.stat().st_mtime_ns == stamp
