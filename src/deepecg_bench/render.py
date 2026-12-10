"""Draw ECG page images from WFDB records, with the renderer of the benchmark's pages.

The drawing code is ``render_page.py``: HeartWise-AI/DeepECG_Docker ``utils/ecg_page_renderer.py`` @3f80e74, unchanged
(SHA-256 df73a3a681d6e0e9abfd85bdf98ae87d3f2b31d43b7d4d6b99d481d8ea45bcfe), the renderer of the DeepECG-PNG training
pages. It needs ``pip install deepecg-bench[render]`` (matplotlib, Pillow).

The published image-model results used pages drawn with this code from the original recordings (drawn again from
them, the pages are pixel-identical); these pages are part of the dataset folder (``pages/<record path>.png``), and
``run`` reads them. Use ``render`` to draw pages for other ECGs, or from the released waveforms. The released
waveforms are those recordings times one amplitude factor per ECG (0.95 to 1.07 in a check of 20 ECGs), rounded to
1 uV, with small local differences (at most 7 uV in that check). Pages drawn here from the released waveforms
therefore show the same traces at a slightly different height and are not pixel-identical with the pages behind the
published results; each image runner's README states how much this changes its results.

    deepecg-bench render --data /path/to/deepecg-bench --out /path/to/deepecg-bench/pages [--workers 8]
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .inputs import STANDARD_12, Needs, WFDBSource

MV_PER_COUNT = 0.00488  # MUSE resolution, 4.88 uV per count


def render_ecg(signal_mv: npt.NDArray[np.floating[Any]], out: Path) -> None:
    """Draw one page from a (12, 2500) waveform in mV (leads in the standard order) and save it as PNG."""
    from .render_page import render_training_page, save_training_page

    counts = np.asarray(signal_mv, dtype=np.float64).T / MV_PER_COUNT
    out.parent.mkdir(parents=True, exist_ok=True)
    save_training_page(render_training_page(counts), str(out))


def _render_one(args: tuple[str, str, str]) -> str:
    data, out, ecg_id = args
    source = WFDBSource(data)
    record = source.records([ecg_id], Needs(signal=True, leads=STANDARD_12))[0]
    assert record.signal is not None
    target = Path(out) / f"{source.record_path(ecg_id)}.png"
    if not target.exists():
        render_ecg(record.signal, target)
    return ecg_id


def render_dataset(data: str | Path, out: str | Path, ecg_ids: Sequence[str] | None = None, workers: int = 1) -> int:
    """Draw a page for every ECG (or ``ecg_ids``) into ``out/<record path>.png``; existing pages are kept."""
    ids = list(ecg_ids) if ecg_ids is not None else WFDBSource(data).ecg_ids()
    jobs = [(str(data), str(out), e) for e in ids]
    if workers <= 1:
        return len([_render_one(j) for j in jobs])
    with ProcessPoolExecutor(workers) as pool:
        return len(list(pool.map(_render_one, jobs, chunksize=max(1, min(64, len(jobs) // workers)))))
