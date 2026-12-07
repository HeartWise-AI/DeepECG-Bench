"""The run layer on a small WFDB folder built from the synthetic release (fake models, no weights)."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from deepecg_bench.cli import main
from deepecg_bench.inputs import STANDARD_12, Needs, WFDBSource
from deepecg_bench.run import RunStore, map_heads, run_classifier, run_generator, shard_of
from fake_models import FakeClassifier, FakeGenerator
from golden_cases import RELEASE

N = 10


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    wfdb = pytest.importorskip("wfdb")
    root = tmp_path_factory.mktemp("dataset")
    meta = pd.read_csv(RELEASE / "metadata.csv")
    ids = sorted(meta.ecg_id)[:N]
    meta[meta.ecg_id.isin(ids)].to_csv(root / "metadata.csv", index=False)
    qa = pd.read_parquet(RELEASE / "qa_pairs.parquet")
    qa[qa.ecg_id.isin(ids)].to_parquet(root / "qa_pairs.parquet", index=False)
    rng = np.random.default_rng(0)
    rows = []
    for e in ids:
        path = f"waveforms/000/{e}"
        (root / "waveforms/000").mkdir(parents=True, exist_ok=True)
        signal = rng.normal(0, 0.3, (2500, 12)).round(3)
        wfdb.wrsamp(
            e,
            fs=250,
            units=["mV"] * 12,
            sig_name=list(STANDARD_12),
            p_signal=signal,
            fmt=["16"] * 12,
            adc_gain=[1000.0] * 12,
            baseline=[0] * 12,
            write_dir=str(root / "waveforms/000"),
        )
        page = root / "pages" / f"{path}.png"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_bytes(b"\x89PNG fake")
        rows.append({"ecg_id": e, "patient_id": "P", "path": path, "adc_gain": 1000.0})
    pd.DataFrame(rows).to_csv(root / "record_list.csv", index=False)
    return root


def test_source_reorders_leads_and_refuses_label_columns(dataset):
    source = WFDBSource(dataset)
    e = source.ecg_ids()[0]
    full = source.records([e], Needs(signal=True))[0].signal
    swapped = source.records([e], Needs(signal=True, leads=("aVF", "aVL")))[0].signal
    np.testing.assert_array_equal(swapped, full[[5, 4]])
    with pytest.raises(ValueError, match="cannot be model inputs"):
        source.records([e], Needs(metadata=("ecg_type",)))


def test_shards_are_disjoint_and_complete():
    ids = [f"ECG_{i:06d}" for i in range(1, 12)]
    parts = [shard_of(ids, (k, 3)) for k in range(3)]
    assert sorted(i for p in parts for i in p) == ids and not set(parts[0]) & set(parts[1])


def test_classifier_resumes_after_a_crash(dataset, tmp_path):
    source = WFDBSource(dataset)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_classifier(FakeClassifier(crash_after=2), source, tmp_path, shard=(0, 1), flush_rows=1)
    done_before = RunStore(tmp_path, "ecg_id").done()
    assert len(done_before) == 2 * FakeClassifier.batch_size  # the two finished batches were kept
    assert run_classifier(FakeClassifier(), source, tmp_path) == N - len(done_before)
    native = RunStore(tmp_path, "ecg_id").collect(source.ecg_ids())
    assert len(native) == N and native.ecg_id.is_unique
    assert run_classifier(FakeClassifier(), source, tmp_path) == 0  # nothing left to do


def test_generator_retries_failed_answers(dataset, tmp_path):
    source = WFDBSource(dataset)
    first = source.questions()[0].qa_id
    run_generator(FakeGenerator(fail_first=first), source, tmp_path)
    with pytest.raises(ValueError, match="no output yet"):
        RunStore(tmp_path, "qa_id").collect([q.qa_id for q in source.questions()])
    assert run_generator(FakeGenerator(), source, tmp_path) == 1
    answers = RunStore(tmp_path, "qa_id").collect([q.qa_id for q in source.questions()])
    assert answers.answer_text.str.startswith("Yes. Age").all()


def test_map_heads():
    native = pd.DataFrame({"ecg_id": ["a", "b"], "x": [0.1, 0.9], "y": [0.5, 0.2]})
    table = pd.DataFrame(
        {
            "head": ["dx:A", "dx:B", "shd", "lvef_le40"],
            "outputs": ["x", "x|y", "y", "x"],
            "transform": ["identity", "max", "mean", "negate"],
            "match": ["exact", "exact", "close", "exact"],
        }
    )
    out = map_heads(native, table).set_index(["ecg_id", "head"]).value
    assert out[("b", "dx:B")] == 0.9 and out[("a", "lvef_le40")] == -0.1 and ("a", "shd") not in out.index
    with_close = map_heads(native, table, include=frozenset({"exact", "close"}))
    assert set(with_close["head"]) == {"dx:A", "dx:B", "shd", "lvef_le40"}
    with pytest.raises(KeyError):
        map_heads(native, table.assign(outputs="z"))


def test_cli_run_and_collect(dataset, tmp_path):
    out = tmp_path / "run"
    for k in range(2):
        main(
            [
                "run",
                "--model",
                "fake_models:FakeClassifier",
                "--data",
                str(dataset),
                "--out",
                str(out),
                "--shard",
                f"{k}/2",
            ]
        )
    heads = tmp_path / "heads.csv"
    pd.DataFrame({"head": ["dx:Afib"], "outputs": ["lead1_max"], "transform": ["identity"], "match": ["exact"]}).to_csv(
        heads, index=False
    )
    main(["collect", "--out", str(out), "--data", str(dataset), "--heads", str(heads)])
    preds = pd.read_parquet(out / "predictions.parquet")
    assert len(preds) == N and set(preds["head"]) == {"dx:Afib"}
    assert (out / "run_0of2.json").exists() and (out / "run_1of2.json").exists()
    gen_out = tmp_path / "gen"
    main(["run", "--model", "fake_models:FakeGenerator", "--data", str(dataset), "--out", str(gen_out)])
    main(["collect", "--out", str(gen_out), "--data", str(dataset)])
    assert pd.read_parquet(gen_out / "answers.parquet").columns.tolist() == ["qa_id", "answer_text"]
    shutil.rmtree(out)
