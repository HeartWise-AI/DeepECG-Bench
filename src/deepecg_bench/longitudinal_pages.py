"""Images of longitudinal questions: the released ECG pages with a header strip, one per ECG or side by side.

Every image gets a white header strip of :data:`HEADER` pixels above the page, with "Image k" on the left. Under the
timestamp conditions A and D the strip also shows the stamped day on the right ("Day N", from ``image_headers``); under
B and C it shows no day. So the conditions differ only in the stamp text. Side by side: the stamped pages left to right
in one image, separated by :data:`GAP` white pixels, as the prompt describes ("Image 1 to Image n, left to right").

The released pages (``pages/<record path>.png``, the pages that the image models of the benchmark read) are read and
never changed. Each distinct image content (ECGs, stamps, layout) is written once, in a folder named by its hash, and
shared by the rows that show it (the B and C rows of an item). Needs ``pip install deepecg-bench[render]`` (Pillow).

    deepecg-bench longitudinal pages --questions longitudinal_qa.parquet --data DATA --out IMAGES
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .inputs import QUESTION_COLUMNS

HEADER = 64
GAP = 24
FONT_SIZE = 40


def _open_page(path: Path) -> Any:
    from PIL import Image  # pip install deepecg-bench[render]

    with Image.open(path) as im:
        page = im.convert("RGBA")
    white = Image.new("RGBA", page.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, page).convert("RGB")


def stamped_page(page: Path, k: int, day: str | None) -> Any:
    """The page with a header strip: "Image k" on the left and, when given, the day stamp on the right."""
    from PIL import Image, ImageDraw, ImageFont

    body = _open_page(page)
    out = Image.new("RGB", (body.width, body.height + HEADER), (255, 255, 255))
    out.paste(body, (0, HEADER))
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=FONT_SIZE)
    draw.text((16, (HEADER - FONT_SIZE) // 2), f"Image {k}", fill=(0, 0, 0), font=font)
    if day:
        width = draw.textlength(day, font=font)
        draw.text((body.width - 16 - width, (HEADER - FONT_SIZE) // 2), day, fill=(0, 0, 0), font=font)
    return out


def side_by_side(images: Sequence[Any]) -> Any:
    """The images left to right in one image, separated by :data:`GAP` white pixels."""
    from PIL import Image

    width = sum(im.width for im in images) + GAP * (len(images) - 1)
    out = Image.new("RGB", (width, max(im.height for im in images)), (255, 255, 255))
    x = 0
    for im in images:
        out.paste(im, (x, 0))
        x += im.width + GAP
    return out


def content_key(ecg_ids: Sequence[str], days: Sequence[str], layout: str) -> str:
    """Folder name of an image set: the hash of its ECGs, stamps and layout."""
    return hashlib.sha256(json.dumps([list(ecg_ids), list(days), layout]).encode()).hexdigest()[:16]


def write_images(questions: pd.DataFrame, data: str | Path, out: str | Path) -> pd.DataFrame:
    """Write the images of every row of ``questions`` (longitudinal rows) under ``out``.

    Returns the run file: one row per question with only :data:`~.inputs.QUESTION_COLUMNS` (``qa_id``, ``ecg_id``,
    ``ecg_ids``, ``prompt``, ``images``), where ``images`` lists the image paths relative to ``out``."""
    data, out = Path(data), Path(out)
    paths = pd.read_csv(data / "record_list.csv", dtype=str).set_index("ecg_id").path
    rows = []
    for row in questions.itertuples(index=False):
        ecg_ids = [str(e) for e in json.loads(str(row.ecg_ids))]
        days = [str(d) for d in json.loads(str(row.image_headers))]
        layout = str(row.layout)
        key = content_key(ecg_ids, days, layout)
        folder = out / key
        names = [f"image_{k}.png" for k in range(1, len(ecg_ids) + 1)] if layout == "separate" else ["side_by_side.png"]
        if not all((folder / n).exists() for n in names):
            folder.mkdir(parents=True, exist_ok=True)
            pages = [
                stamped_page(data / "pages" / f"{paths[e]}.png", k, days[k - 1] if days else None)
                for k, e in enumerate(ecg_ids, 1)
            ]
            images = pages if layout == "separate" else [side_by_side(pages)]
            for name, image in zip(names, images, strict=True):
                tmp = folder / f"{name}.tmp"
                image.save(tmp, format="PNG")
                tmp.replace(folder / name)
        rows.append(
            {
                "qa_id": str(row.qa_id),
                "ecg_id": ecg_ids[0],
                "ecg_ids": json.dumps(ecg_ids),
                "prompt": str(row.prompt),
                "images": json.dumps([f"{key}/{n}" for n in names]),
            }
        )
    run: pd.DataFrame = pd.DataFrame(rows, columns=list(QUESTION_COLUMNS))  # typed: newer pandas-stubs give Any
    return run
