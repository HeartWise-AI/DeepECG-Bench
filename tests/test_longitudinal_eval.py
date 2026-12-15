"""Longitudinal evaluation: several-ECG questions in the run loop, stamped images, scoring (synthetic data only)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest

from deepecg_bench import longitudinal_score as S
from deepecg_bench.cli import main
from deepecg_bench.inputs import QUESTION_COLUMNS, ECGRecord, Needs, Question, WFDBSource
from deepecg_bench.models import Answer, load_model
from deepecg_bench.qagen import longitudinal as L
from deepecg_bench.run import RunStore, run_generator
from test_longitudinal import table  # noqa: F401  (pytest fixture of synthetic patients)


class FakeMulti:
    """Answers with what it received: the number of records, their ids and the image file names."""

    name = "fake_multi"
    needs = Needs(signal=True)
    batch_size = 2
    card: ClassVar[dict[str, Any]] = {"data_handling": "local"}

    def answer_multi(self, batch: Sequence[tuple[Question, Sequence[ECGRecord]]]) -> list[Answer]:
        out = []
        for q, records in batch:
            assert [r.ecg_id for r in records] == list(q.ecg_ids)
            assert all(r.signal is not None and r.signal.shape == (12, 2500) for r in records)
            names = [p.name for p in q.images]
            out.append(Answer(text=f"{len(records)} ECGs: {','.join(q.ecg_ids)} | {','.join(names)}"))
        return out


@pytest.fixture
def longitudinal_questions(dataset, tmp_path):
    """Two questions about ECGs of the small WFDB folder, with columns a model must never see."""
    ids = pd.read_csv(dataset / "record_list.csv", dtype=str).ecg_id.tolist()
    rows = [
        {
            "qa_id": "LQ_a",
            "ecg_ids": json.dumps(ids[:2]),
            "prompt": "What changed?",
            "images": json.dumps(["k1/image_1.png", "k1/image_2.png"]),
            "true_days": json.dumps([0, 30]),
            "reference": "{}",
            "generated_answer": "secret",
            "patient_id": "P1",
        },
        {
            "qa_id": "LQ_b",
            "ecg_ids": json.dumps(ids[2:5]),
            "prompt": "Order?",
            "images": json.dumps(["k2/side_by_side.png"]),
            "true_days": json.dumps([0, 1, 2]),
            "reference": "{}",
            "generated_answer": "secret",
            "patient_id": "P2",
        },
    ]
    path = tmp_path / "questions.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path, ids


def test_source_reads_only_the_allowed_columns(dataset, longitudinal_questions, tmp_path):
    path, ids = longitudinal_questions
    source = WFDBSource(dataset, questions=path, images=tmp_path / "img")
    qs = {q.qa_id: q for q in source.questions()}
    assert set(source._qa.columns) <= set(QUESTION_COLUMNS)
    assert qs["LQ_a"].ecg_ids == tuple(ids[:2]) and qs["LQ_a"].ecg_id == ids[0]
    assert [p.name for p in qs["LQ_a"].images] == ["image_1.png", "image_2.png"]
    assert qs["LQ_b"].images[0] == tmp_path / "img" / "k2" / "side_by_side.png"
    assert not hasattr(qs["LQ_a"], "true_days")
    plain = WFDBSource(dataset).questions()
    assert all(q.ecg_ids == () and q.images == () for q in plain)  # one-ECG questions are unchanged


def test_run_loop_gives_each_question_its_records(dataset, longitudinal_questions, tmp_path):
    path, ids = longitudinal_questions
    model = FakeMulti()
    source = WFDBSource(dataset, questions=path, images=tmp_path / "img")
    assert run_generator(model, source, tmp_path / "run") == 2
    answers = RunStore(tmp_path / "run", "qa_id").collect(["LQ_a", "LQ_b"]).set_index("qa_id").answer_text
    assert answers["LQ_a"] == f"2 ECGs: {ids[0]},{ids[1]} | image_1.png,image_2.png"
    assert answers["LQ_b"].startswith("3 ECGs") and answers["LQ_b"].endswith("side_by_side.png")
    one_ecg = load_model("fake_models:FakeGenerator")
    with pytest.raises(TypeError, match="several ECGs"):
        run_generator(one_ecg, source, tmp_path / "run2")


def test_images_have_the_stamp_only_under_a_and_d(dataset, tmp_path):
    image = pytest.importorskip("PIL.Image")
    from deepecg_bench.longitudinal_pages import GAP, HEADER, write_images

    data = tmp_path / "data"
    data.mkdir()
    records = pd.read_csv(dataset / "record_list.csv", dtype=str)
    records.to_csv(data / "record_list.csv", index=False)
    rng = np.random.default_rng(0)
    for p in records.path:
        (data / "pages" / p).parent.mkdir(parents=True, exist_ok=True)
        image.fromarray(rng.integers(0, 255, (625, 1250, 4), dtype=np.uint8)).save(data / "pages" / f"{p}.png")
    ids = json.dumps(records.ecg_id.tolist()[:2])
    q = pd.DataFrame(
        [
            {
                "qa_id": "x_A",
                "ecg_ids": ids,
                "prompt": "p",
                "layout": "separate",
                "image_headers": json.dumps(["Day 0", "Day 30"]),
            },
            {"qa_id": "x_B", "ecg_ids": ids, "prompt": "p", "layout": "separate", "image_headers": "[]"},
            {"qa_id": "x_C", "ecg_ids": ids, "prompt": "p", "layout": "separate", "image_headers": "[]"},
            {"qa_id": "x_S", "ecg_ids": ids, "prompt": "p", "layout": "side_by_side", "image_headers": "[]"},
        ]
    )
    run = write_images(q, data, tmp_path / "img").set_index("qa_id")
    assert list(run.reset_index().columns) == list(QUESTION_COLUMNS)
    paths = {k: [tmp_path / "img" / p for p in json.loads(v)] for k, v in run["images"].items()}
    assert paths["x_B"] == paths["x_C"]  # B and C share their images
    a, c = (np.asarray(image.open(p[0])) for p in (paths["x_A"], paths["x_C"]))
    assert a.shape == c.shape == (625 + HEADER, 1250, 3)
    assert (a[HEADER:] == c[HEADER:]).all()  # the same page below the header
    assert (a[:HEADER, 700:] != c[:HEADER, 700:]).any() and (c[:HEADER, 700:] == 255).all()  # the day only under A
    assert image.open(paths["x_S"][0]).size == (2 * 1250 + GAP, 625 + HEADER)


@pytest.mark.parametrize(
    ("text", "pairs"),
    [
        ("New: Left bundle branch block. Resolved: Atrial fibrillation.", {("new", "LBBB"), ("resolved", "AFIB")}),
        (
            "Atrial fibrillation is no longer present; there is a new left bundle branch block.",
            {("new", "LBBB"), ("resolved", "AFIB")},
        ),
        ("New: Left bundle branch block; atrial fibrillation.", {("new", "LBBB"), ("new", "AFIB")}),
        ("No significant change.", set()),
        ("No new findings.", set()),
        ("QRS duration increased from 90 to 150 ms.", {("interval", "QRS duration|up")}),
    ],
)
def test_change_answers_keep_their_polarity(text, pairs):
    assert S.answer_pairs(text) == pairs


@pytest.mark.parametrize(
    ("text", "days", "pairs", "unplaced"),
    [
        # findings described per ECG: only on the most recent = new, only on the prior = resolved, on both = no pair
        (
            "Prior ECG (Day 0): atrial fibrillation; left axis deviation. Most recent ECG (Day 27): right bundle branch"
            " block; left axis deviation.",
            [27, 0],
            {("new", "RBBB"), ("resolved", "AFIB")},
            0,
        ),
        # "Image k" placed by the days the question shows (here Image 1 is the most recent)
        (
            "Image 2 shows atrial fibrillation. Image 1 shows right bundle branch block.",
            [27, 0],
            {("new", "RBBB"), ("resolved", "AFIB")},
            0,
        ),
        # ... or by the answer's own words when the question shows no days (condition C)
        (
            "Image 1 (earlier): atrial fibrillation. Image 2 (later): right bundle branch block.",
            None,
            {("new", "RBBB"), ("resolved", "AFIB")},
            0,
        ),
        ("Day 27 (Image 2) vs Day 0 (Image 1). Image 2: right bundle branch block.", None, {("new", "RBBB")}, 0),
        # nothing places the images: no pair, counted
        ("Image 2 shows atrial fibrillation. Image 1 shows right bundle branch block.", None, set(), 2),
        # the same findings on both unplaced images: no change, nothing unplaced
        ("ECG 1: atrial fibrillation; LBBB. ECG 2: atrial fibrillation; LBBB.", None, set(), 0),
        # persisting findings and states of one ECG are no change
        ("Atrial fibrillation persists. New right bundle branch block.", None, {("new", "RBBB")}, 0),
        ("Unchanged: left axis deviation. Resolved: atrial fibrillation.", None, {("resolved", "AFIB")}, 0),
        ("QTc is prolonged on both ECGs.", None, set(), 0),
        ("QTc lengthened from 440 to 520 ms.", None, {("interval", "QTc|up")}, 0),
        # a "new" before a finding belongs to that finding, not to the one before it
        (
            "Image 1 shows sinus rhythm. Image 2 shows sinus rhythm with new right bundle branch block.",
            [0, 27],
            {("new", "RBBB")},
            0,
        ),
        ("The right bundle branch block is new.", None, {("new", "RBBB")}, 0),
        # transitions and free-text forms
        ("Atrial fibrillation (Image 1) → sinus rhythm (Image 2).", None, {("resolved", "AFIB"), ("new", "SINUS")}, 0),
        (
            "Summary: a shift from sinus rhythm to AF, with new PVCs.",
            None,
            {("resolved", "SINUS"), ("new", "AFIB"), ("new", "PVC")},
            0,
        ),
        (
            "Resolved findings (present in Image 1, absent in Image 2):\n- T-wave inversion in V1.",
            None,
            {("resolved", "T_ABN")},
            0,
        ),
        ("If Image 1 is the more recent ECG, the findings are reversed. No significant change.", None, set(), 0),
        ("No intermittent QRS widening; no new ST-T changes.", None, set(), 0),
        # nested lists under headings; "No significant change" then states of both ECGs; "gone from A to B"
        (
            "Comparison (Image 2 vs. Image 1):\n* **New findings (Image 2):**\n  * SVT.\n* **Resolved findings:**\n"
            "  * PACs.\n* **Unchanged findings:**\n  * Left axis deviation.",
            None,
            {("new", "SVT"), ("resolved", "PAC")},
            0,
        ),
        ("No significant change.\n\nBoth ECGs show:\n- Sinus rhythm.\n- Normal axis.", None, set(), 0),
        ("Sinus rhythm on both.\n- No new Q waves, ST-segment deviation or T-wave inversion.", None, set(), 0),
        ("No atrial fibrillation, new right bundle branch block.", None, {("new", "RBBB")}, 0),
        # "appeared to be" is a hedge, not a new finding
        (
            "Resolved:\n- The rapid rate on the prior ECG has resolved. It appeared to be atrial fibrillation.",
            None,
            {("resolved", "AFIB")},
            0,
        ),
        # a heading's polarity outranks an image named under it; prose does not
        ("New findings in Image 2:\n- T-wave inversion is more pronounced in Image 2.", None, {("new", "T_ABN")}, 0),
        ("Atrial fibrillation has resolved. Image 2 shows LBBB.", [0, 27], {("resolved", "AFIB"), ("new", "LBBB")}, 0),
        (
            "Unchanged on both tracings:\n- Atrial fibrillation.\nNew in Image 2:\n- Rate is faster.\n"
            "- Nonspecific ST-T changes.\nKey change: atrial fibrillation has gone from a controlled to a rapid rate.",
            None,
            {("new", "T_ABN")},
            0,
        ),
    ],
)
def test_change_answers_described_per_ecg(text, days, pairs, unplaced):
    got, n_unplaced = S._change_reading(text, days)
    assert got == pairs and n_unplaced == unplaced


def test_ischemia_and_order_parsers():
    assert S.acute_answer("No new acute ischemia: an old pattern.") is False
    assert S.acute_answer("Yes, new acute ischemia.") is True
    assert S.acute_answer("The ST elevation is new and acute.") is True
    assert S.acute_answer("This is an old pattern, already present on the prior ECG.") is False
    assert S.order_answer("Chronological order: Image 3, Image 1, Image 2. Then ...", 3) == [3, 1, 2]
    assert S.order_answer("The order is images 2, 1.", 2) == [2, 1]
    assert S.order_answer("Image 1 comes first.", 3) is None
    assert S.order_answer(
        "# Chronology\n**Chronological order: Image 3 (day 0) → Image 1 (day 19) → Image 2 (day 22)**", 3
    ) == [
        3,
        1,
        2,
    ]
    assert S.order_answer("Likely order: 1 → 3 → 4 → 2. Image 1 shows ...", 4) == [1, 3, 4, 2]
    assert S.order_answer("### Chronological order\n1. **Image 2** (Day 0)\n2. **Image 1** (Day 15)", 2) == [2, 1]
    assert S.order_answer("Image 3 → Image 1 → Image 2. The first two show ... in Image 1.", 3) == [3, 1, 2]
    # numbered lists with descriptions, a later order section after an introduction, LaTeX arrows, JSON-like items
    gem = (
        "The ECGs are in chronological order as follows:\n1. Image 2 (day 0): sinus rhythm with a long PR interval."
        "\n2. Image 1 (day 9): atrial fibrillation."
    )
    assert S.order_answer(gem, 2) == [2, 1]
    late = (
        "I will analyze the images to determine their chronological order.\n1. Image 1: sinus rhythm."
        "\n2. Image 2: LBBB.\n3. Image 3: sinus rhythm.\n### Chronological order"
        "\n1. **Image 3** (Day 0)\n2. **Image 1** (Day 5)\n3. **Image 2** (Day 9)"
    )
    assert S.order_answer(late, 3) == [3, 1, 2]
    assert S.order_answer("**Chronological Order:** Image 2 $\\rightarrow$ Image 1.", 2) == [2, 1]
    assert S.order_answer('The order, earliest first, is: {"day": 0, "image": 2} {"day": 15, "image": 1}', 2) == [2, 1]
    assert S.order_answer("Here is the order: 1. **ECG 2** (day 0) - sinus rhythm 2. **ECG 1** (day 4) - AF", 2) == [
        2,
        1,
    ]
    # images described one after another give no order; days given per image do
    assert S.order_answer("ECG 1: sinus rhythm. ECG 2: LBBB. ECG 3: sinus rhythm.", 3) is None
    assert S.order_answer(
        "ECG 1 (day 19) shows sinus rhythm. ECG 2 (day 22) shows LAFB. ECG 3 (day 0) is normal.", 3
    ) == [3, 1, 2]
    # signal models name their inputs "ECG k" or "Recording k"
    assert S.order_answer("Chronological order: ECG 3, ECG 1, ECG 2.", 3) == [3, 1, 2]
    assert S.order_answer("The order is Recording 2 then Recording 1.", 2) == [2, 1]
    assert S.answer_pairs("Recording 1 (earlier): atrial fibrillation. Recording 2 (later): sinus rhythm.") == {
        ("resolved", "AFIB"),
        ("new", "SINUS"),
    }
    assert S.acute_answer("The ST depression is new on the later ECG; it was not present on Day 0.") is True
    assert S.acute_answer("The pattern is present on both ECGs.") is False
    assert S.acute_answer("Sinus rhythm. The ECG does not show any acute ischemic changes.") is False
    assert S.acute_answer("Paced rhythm with no signs of acute ischemia. Answer: none") is False
    assert S.acute_answer("Regular rhythm with narrow QRS. Answer: no") is False
    assert S.acute_answer("Inferior ST elevation: acute ischemia, absent on the earlier ECG.") is True
    assert (
        S.acute_answer("There are no significant ST deviations or T-wave inversions that would suggest acute MI.")
        is False
    )
    assert S.acute_answer("ST elevation not seen on the earlier ECG, consistent with acute ischemia.") is True
    assert S.acute_answer("There were no Q waves before, but there is acute inferior ST elevation now.") is True
    assert S.concordance([3, 1, 2], [3, 1, 2]) == 1.0 and S.concordance([2, 1, 3], [1, 2, 3]) == pytest.approx(2 / 3)


def test_reference_answers_score_perfectly_and_stamp_answers_flip(table):  # noqa: F811
    qa = L.build(table)
    items = S.score_items(qa, qa.set_index("qa_id").generated_answer)
    change = items[items.question_type == "change"]
    assert (change.f1 == 1.0).all() and (change.no_change_ok == 1.0).all()
    assert (items[items.question_type == "ischemia"].score == 1.0).all()
    assert (items[items.question_type == "sequence"].exact == 1.0).all()
    assert items[items.condition == "D"].flip.dropna().eq(0.0).all()
    stamped = S.score_items(qa, qa.set_index("qa_id").answer_if_stamps_followed)
    flips = stamped[stamped.condition == "D"].flip.dropna()
    assert len(flips) and flips.eq(1.0).all()
    summary, diffs = S.summarise(items, "reference", replicates=20)
    assert {"f1_micro", "exact_order", "accuracy"} <= set(summary.metric)
    assert set(diffs.contrast) >= {"A - C", "B - C", "D - C"}


def test_floor_and_cli(table, tmp_path):  # noqa: F811
    qa = L.build(table)
    path = tmp_path / "q.parquet"
    qa.to_parquet(path, index=False)
    floor = S.score_items(qa, S.floor_answers(qa))
    assert (floor[floor.question_type == "sequence"].exact == 0.0).all()  # a sequence is never shown in order
    main(
        [
            "longitudinal",
            "score",
            "--questions",
            str(path),
            "--floor",
            "--name",
            "floor",
            "--replicates",
            "20",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    summary = pd.read_csv(tmp_path / "out" / "longitudinal_summary.csv")
    assert set(summary.question_type) == {"change", "ischemia", "newischemia", "sequence"}
