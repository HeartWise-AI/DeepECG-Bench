"""The agent-facing commands: dry-run, new-model, doctor, card, heads, skill install, and --json output."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from deepecg_bench import card as card_module
from deepecg_bench.cli import main
from deepecg_bench.doctor import doctor
from deepecg_bench.dryrun import DATA, build_dataset, dry_run
from deepecg_bench.scaffold import heads, install_skill, new_model, skill_source
from deepecg_bench.spec import load_spec
from golden_cases import RELEASE

TEST_SPEC = RELEASE.parent / "spec.json"
SUBMISSIONS = RELEASE.parent / "submissions"


def statuses(report, name):
    return [c.status for c in report.checks if c.name == name]


def test_dryrun_data_are_rows_of_the_synthetic_release():
    """The packaged dry-run tables come from the synthetic release (random values) and cover every question type."""
    for name in ("metadata.csv", "labels.csv"):
        packaged = pd.read_csv(DATA / name, dtype=str, keep_default_na=False)
        source = pd.read_csv(RELEASE / name, dtype=str, keep_default_na=False)
        assert list(packaged.columns) == list(source.columns)
        assert len(packaged.merge(source, how="inner")) == len(packaged) == 12
    qa = pd.read_csv(DATA / "qa_pairs.csv", dtype=str, keep_default_na=False)
    source_qa = pd.read_parquet(RELEASE / "qa_pairs.parquet")
    assert len(qa.merge(source_qa.astype(str), how="inner")) == len(qa)
    assert set(qa.prompt_category) == set(source_qa.prompt_category)


def test_dry_run_classifier_needs_benchmark_heads(tmp_path):
    pytest.importorskip("wfdb")
    report = dry_run("fake_models:FakeClassifier")  # reads leads (II, I) of 12 synthetic ECGs at 250 Hz
    assert statuses(report, "run") == ["pass"]
    assert statuses(report, "heads") == ["fail"] and not report.ok
    heads_csv = tmp_path / "heads.csv"
    pd.DataFrame(
        {
            "head": ["dx:Afib", "shd"],
            "outputs": ["lead1_mean", "lead1_max|lead2_std"],
            "transform": ["identity", "max"],
            "match": ["exact", "exact"],
        }
    ).to_csv(heads_csv, index=False)
    report = dry_run("fake_models:FakeClassifier", heads=heads_csv)
    assert report.ok, report.to_text()
    assert report.values["heads"]["dx"] == 1 and report.values["heads"]["biomarkers"] == ["shd"]
    assert statuses(report, "submission format") == ["pass"]
    assert report.values["timing"]["items"] == 12
    assert any("--heads" in step for step in report.next)


def test_dry_run_image_generator_reads_its_pages_and_reports_readable_answers():
    pytest.importorskip("wfdb")
    pytest.importorskip("matplotlib")
    report = dry_run("fake_models:FakeGenerator")  # asserts that each page exists; answers "Yes. Age N."
    assert report.ok, report.to_text()
    readable = report.values["readable"]
    assert len(readable) == 14 and all(v["answers"] == 1 for v in readable.values())
    assert readable["structural_heart_disease"]["readable"] == 1
    assert readable["lvef"]["readable"] == 0  # "Yes" gives no LVEF value
    assert statuses(report, "readable") == ["warn"]
    assert report.values["examples"] and report.values["timing"]["estimate_hours_generative_1k"] is not None


def test_dry_run_load_failures():
    report = dry_run("fake_models:NoSuchModel")
    assert statuses(report, "load") == ["fail"] and "AttributeError" in report.checks[0].detail
    report = dry_run("no_such_module_xyz:Model")
    assert statuses(report, "load") == ["fail"] and "ModuleNotFoundError" in report.checks[0].detail


@pytest.mark.parametrize("kind", ["classifier", "generator"])
def test_new_model_template_fails_until_filled_then_passes(kind, tmp_path, monkeypatch):
    pytest.importorskip("wfdb")
    if kind == "generator":
        pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    name = f"tmpl_{kind}"
    report = new_model(kind, name, tmp_path)
    assert report.ok and (tmp_path / f"{name}.py").exists()
    assert not new_model(kind, name, tmp_path).ok  # no overwrite without force
    model = report.values["model"]
    first = dry_run(model)
    assert statuses(first, "run") == ["fail"] and "NotImplementedError" in first.checks[-1].detail
    source = (tmp_path / f"{name}.py").read_text()
    body = (
        "return np.random.default_rng(0).random((len(batch), len(self.outputs)))"
        if kind == "classifier"
        else 'return [Answer(text="Yes") for _ in batch]'
    )
    filled = re.sub(r"raise NotImplementedError\(.*\)", body, source)
    (tmp_path / f"filled_{name}.py").write_text(filled)
    second = dry_run(f"filled_{name}:{model.split(':')[1]}")
    assert second.ok, second.to_text()
    assert statuses(second, "card") and statuses(second, "card")[0] == "warn"  # TODO fields of the card


def test_new_model_refuses_bad_names(tmp_path):
    assert not new_model("classifier", "My-Model", tmp_path).ok
    assert not new_model("classifier", "class", tmp_path).ok
    assert not new_model("regressor", "ok_name", tmp_path).ok


def test_doctor_without_and_with_a_folder(tmp_path):
    report = doctor()
    assert report.ok and any("doctor --data" in step for step in report.next)
    pytest.importorskip("wfdb")
    data = build_dataset(tmp_path / "data")
    report = doctor(data, full=True)
    assert report.ok, report.to_text()
    assert statuses(report, "ECGs") == ["warn"]  # 12 synthetic ECGs: not the released set
    assert statuses(report, "ground truth") == ["warn"]  # matches its checksums, but not the published gt_hash
    assert statuses(report, "WFDB records") == ["pass"] and statuses(report, "all checksums") == ["pass"]
    (data / "labels.csv").write_text("changed\n")
    assert statuses(doctor(data), "ground truth") == ["fail"]
    assert statuses(doctor(tmp_path / "nowhere"), "dataset") == ["fail"]


@pytest.fixture
def scored(tmp_path):
    out = tmp_path / "results"
    main(
        [
            "evaluate",
            "--release",
            str(RELEASE),
            "--name",
            "full",
            "--replicates",
            "20",
            "--out",
            str(out),
            "--predictions",
            str(SUBMISSIONS / "predictions_full.parquet"),
        ]
    )
    return out


def test_card_writes_aggregates_only(scored, tmp_path, monkeypatch):
    assert not card_module.make_card(scored, tmp_path / "entry").ok  # synthetic release: not the published benchmark
    monkeypatch.setattr(card_module, "load_spec", lambda: load_spec(TEST_SPEC))
    report = card_module.make_card(scored, tmp_path / "entry")
    assert report.ok, report.to_text()
    assert report.values["files"] == ["model.yaml", "run_manifest.json", "summary.csv"]
    assert set(report.values["submitted"]) == {"predictions"}
    assert any(c.name == "model.yaml" and c.status == "warn" for c in report.checks)  # TODO fields
    summary = pd.read_csv(tmp_path / "entry" / "summary.csv")
    assert not {"ecg_id", "qa_id", "patient_id"} & set(summary.columns)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "run_manifest.json").write_text((scored / "run_manifest.json").read_text())
    pd.DataFrame({"ecg_id": ["ECG_000001"], "estimate": [0.5]}).to_csv(bad / "summary.csv", index=False)
    report = card_module.make_card(bad, tmp_path / "entry2")
    assert not report.ok and not (tmp_path / "entry2").exists()


def test_heads_and_skill(tmp_path):
    report = heads()
    spec = load_spec()
    assert report.values["diagnostic"] == list(spec.dx_heads) and "lvef_pct" in report.values["regression"]
    installed = install_skill(to=tmp_path)
    assert installed.ok and (tmp_path / "deepecg-bench" / "SKILL.md").exists()
    assert not install_skill(to=tmp_path).ok and install_skill(to=tmp_path, force=True).ok
    assert not install_skill().ok  # neither --agent nor --to


def test_skill_follows_the_agent_skills_specification():
    skill = skill_source() / "SKILL.md"
    text = skill.read_text()
    fields = yaml.safe_load(text.split("---")[1])
    assert set(fields) <= {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
    name, description = fields["name"], fields["description"]
    assert name == skill.parent.name and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) and len(name) <= 64
    assert 0 < len(description) <= 1024
    assert len(fields["compatibility"]) <= 500
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in fields["metadata"].items())
    assert len(text.splitlines()) < 500
    for ref in re.findall(r"references/[\w-]+\.md", text):
        assert (skill.parent / ref).exists(), ref
    agents = Path(__file__).resolve().parents[1] / "AGENTS.md"
    assert "src/deepecg_bench/skills/deepecg-bench/SKILL.md" in agents.read_text()


def test_json_output(capsys):
    main(["heads", "--json"])
    assert len(json.loads(capsys.readouterr().out)["diagnostic"]) == 77
    with pytest.raises(SystemExit) as exit_:
        main(
            [
                "validate",
                "--spec",
                str(TEST_SPEC),
                "--json",
                "--predictions",
                str(SUBMISSIONS / "predictions_full.parquet"),
            ]
        )
    out = json.loads(capsys.readouterr().out)
    assert out["command"] == "validate" and out["ok"] is (exit_.value.code == 0)
    with pytest.raises(SystemExit) as exit_:
        main(["dry-run", "--model", "fake_models:NoSuchModel", "--json"])
    assert exit_.value.code == 1 and json.loads(capsys.readouterr().out)["ok"] is False
