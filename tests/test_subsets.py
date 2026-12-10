"""Named ECG subsets: the packaged generative_1k list, and --set / --subset in the command line."""

from __future__ import annotations

import re

import pandas as pd
import pytest

from deepecg_bench import subsets
from deepecg_bench.cli import main
from deepecg_bench.inputs import WFDBSource
from deepecg_bench.spec import load_spec


def test_generative_1k_lists_record_names_and_paths():
    """1,000 distinct ECGs, named and placed as in the PhysioNet folder (1,000 records per waveform folder)."""
    table = subsets.load_subset("generative_1k")
    assert list(table.columns) == ["ecg_id", "path"]
    assert len(table) == 1000 and table.ecg_id.is_unique and table.ecg_id.is_monotonic_increasing
    assert table.ecg_id.str.fullmatch(r"ECG_\d{6}").all()
    for ecg_id, path in zip(table.ecg_id, table.path, strict=True):
        folder, name = re.fullmatch(r"waveforms/(\d{3})/(ECG_\d{6})", path).groups()
        assert name == ecg_id and int(folder) == (int(ecg_id[4:]) - 1) // 1000
    assert load_spec().question_sets["generative_1k"].count == 5497  # the questions of these ECGs (checked on the
    # restricted-access release: same SHA-256 as the published question set)


def test_unknown_subset_and_tables(tmp_path):
    with pytest.raises(KeyError, match="unknown subset"):
        subsets.load_subset("no_such_subset")
    table = tmp_path / "ecgs.csv"
    pd.DataFrame({"ecg_id": ["ECG_000002", "ECG_000001"]}).to_csv(table, index=False)
    assert subsets.ecg_list(str(table)) == ["ECG_000002", "ECG_000001"]
    assert subsets.ecg_list(None) is None
    assert len(subsets.ecg_list("generative_1k")) == 1000


@pytest.fixture
def test_subset(dataset, tmp_path, monkeypatch):
    """A subset of 4 ECGs of the small WFDB folder, served as a packaged list."""
    lists = tmp_path / "lists"
    lists.mkdir()
    records = pd.read_csv(dataset / "record_list.csv", dtype=str)
    records[["ecg_id", "path"]].iloc[[1, 3, 5, 7]].to_csv(lists / "four.csv", index=False)
    monkeypatch.setattr(subsets, "LISTS", lists)
    return records.ecg_id.iloc[[1, 3, 5, 7]].tolist()


def test_run_and_collect_with_a_set(dataset, test_subset, tmp_path):
    out = tmp_path / "gen"
    main(["run", "--model", "fake_models:FakeGenerator", "--data", str(dataset), "--out", str(out), "--set", "four"])
    main(["collect", "--out", str(out), "--data", str(dataset), "--set", "four"])
    answers = pd.read_parquet(out / "answers.parquet")
    expected = [q.qa_id for q in WFDBSource(dataset).questions() if q.ecg_id in set(test_subset)]
    assert sorted(answers.qa_id) == sorted(expected) and len(expected) > 4
    out = tmp_path / "cls"
    main(["run", "--model", "fake_models:FakeClassifier", "--data", str(dataset), "--out", str(out), "--set", "four"])
    main(["collect", "--out", str(out), "--data", str(dataset), "--set", "four"])
    assert sorted(pd.read_parquet(out / "native.parquet").ecg_id) == sorted(test_subset)


def test_render_a_set(dataset, test_subset, tmp_path):
    pytest.importorskip("matplotlib")
    pages = tmp_path / "pages"
    main(["render", "--data", str(dataset), "--out", str(pages), "--set", "four"])
    assert sorted(p.stem for p in pages.rglob("*.png")) == sorted(test_subset)


def test_lexical_records_a_subset_name_in_its_manifest(tmp_path):
    """--subset NAME is recorded by name and by the SHA-256 of the packaged list (not read as a file path)."""
    from deepecg_bench.cli import _subset_record
    from deepecg_bench.provenance import sha256

    record = _subset_record("generative_1k")
    assert record == {
        "subset": "generative_1k",
        "file": "generative_1k.csv",
        "sha256": sha256(subsets.LISTS / "generative_1k.csv"),
    }
    table = tmp_path / "ecgs.csv"
    pd.DataFrame({"ecg_id": ["ECG_000001"]}).to_csv(table, index=False)
    assert _subset_record(str(table))["file"] == "ecgs.csv" and _subset_record(None) is None
