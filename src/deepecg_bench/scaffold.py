"""Start a model wrapper, list the benchmark heads, and install the agent skill.

- ``deepecg-bench new-model --kind classifier|generator --name NAME`` writes ``NAME.py``: a wrapper with the interface,
  the inputs it declares and TODOs where the model's own code goes. Its ``predict`` / ``answer`` raises until it is
  filled, so a dry run of an unfilled wrapper fails with a clear message.
- ``deepecg-bench heads`` lists the prediction heads a classifier can submit.
- ``deepecg-bench skill install`` copies the agent skill (``skills/deepecg-bench``, Agent Skills format) to the skill
  folder of a coding agent.
"""

from __future__ import annotations

import keyword
import re
import shutil
from importlib import resources
from pathlib import Path

from .checks import Report
from .spec import load_spec

SKILL_NAME = "deepecg-bench"
#: agent -> (project folder, user folder), from each agent's documentation (checked 2026-12-09).
SKILL_DIRS: dict[str, tuple[str, str]] = {
    "claude": (".claude/skills", "~/.claude/skills"),
    "copilot": (".github/skills", "~/.copilot/skills"),
    "gemini": (".gemini/skills", "~/.gemini/skills"),
    "agents": (".agents/skills", "~/.agents/skills"),  # read by GitHub Copilot and Gemini CLI
}

CLASSIFIER = '''"""DeepECG-Bench wrapper for {name}: a classifier (one score per ECG and output).

Made by `deepecg-bench new-model`.

Fill in the TODOs, then try the wrapper on synthetic data (no restricted data needed):

    deepecg-bench dry-run --model {module}:{cls}

Rules: do not train, tune, select or calibrate on the benchmark data. Preprocess exactly as in training.
Interface and inputs: docs/add-a-model.md in https://github.com/HeartWise-AI/DeepECG-Bench
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np

from deepecg_bench.inputs import ECGRecord, Needs


class {cls}:
    name = "{name}"
    # signal: ECGRecord.signal is (12, 2500) float32 in mV at 250 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6.
    # Use Needs(image=True) for ECG page images, Needs(metadata=(...)) for metadata.csv columns.
    needs = Needs(signal=True)
    batch_size = 64
    # Benchmark heads that this model scores, in the column order of predict() (`deepecg-bench heads` lists them).
    # A model with its own label names lists them here instead and maps them with a heads.csv (docs/add-a-model.md).
    outputs = ("dx:Afib", "shd")
    card: ClassVar[dict[str, Any]] = {{
        "weights": "TODO: repository@revision or file name",
        "sha256": "TODO: SHA-256 of the weights",
        "licence": "TODO",
        "data_handling": "local",  # where the ECGs go during the run; 'local' unless the model runs behind an API
    }}

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        # TODO: load the model and its weights here.

    def predict(self, batch: Sequence[ECGRecord]) -> np.ndarray:
        # TODO: preprocess as in training (resampling, filtering, normalisation), run the model, and return an array of
        # shape (len(batch), len(self.outputs)): higher means more likely; for an "lvef_pct" head, the LVEF in %.
        raise NotImplementedError("fill in predict() of {cls} in {module}.py")
'''

GENERATOR = '''"""DeepECG-Bench wrapper for {name}: a generator (free-text answers to questions).

Made by `deepecg-bench new-model`.

Fill in the TODOs, then try the wrapper on synthetic data (no restricted data needed):

    deepecg-bench dry-run --model {module}:{cls}

Rules: do not train, tune, select or calibrate on the benchmark data. If the model runs behind a cloud API, the ECGs
leave this machine: use only a service with zero data retention, no training on the data and no human review, after
the data holder has confirmed it, and say so in card["data_handling"].
Interface and inputs: docs/add-a-model.md in https://github.com/HeartWise-AI/DeepECG-Bench
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from deepecg_bench.inputs import ECGRecord, Needs, Question
from deepecg_bench.models import Answer


class {cls}:
    name = "{name}"
    # image: ECGRecord.image is the path of the ECG page (PNG); draw the pages first with `deepecg-bench render`.
    # Use Needs(signal=True) for the waveform: (12, 2500) float32 in mV at 250 Hz.
    needs = Needs(image=True)
    batch_size = 1
    card: ClassVar[dict[str, Any]] = {{
        "weights": "TODO: repository@revision, or the API model name",
        "prompt": "TODO: the system prompt and the user-turn template",
        "decoding": "TODO: e.g. temperature 0, max_new_tokens 512",
        "post_processing": "none",  # e.g. "reasoning block removed"; the untouched output goes to Answer.raw
        "data_handling": "local",  # or "api: <provider>, zero data retention confirmed by <data holder>"
    }}

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        # TODO: load the model (or create the API client) here.

    def answer(self, batch: Sequence[tuple[Question, ECGRecord]]) -> list[Answer]:
        # TODO: one Answer per (question, record): Answer(text=...); keep the untouched output in raw= when text is
        # post-processed; on a failure (e.g. an API timeout) return Answer(text="", error="...") and the question is
        # asked again on the next run.
        raise NotImplementedError("fill in answer() of {cls} in {module}.py")
'''


def _class_name(name: str) -> str:
    return "".join(part.capitalize() for part in re.split(r"[_\W]+", name) if part) or "MyModel"


def new_model(kind: str, name: str, out_dir: str | Path = ".", force: bool = False) -> Report:
    """Write ``<out_dir>/<name>.py`` with a classifier or generator wrapper to fill in."""
    report = Report("new-model")
    if kind not in {"classifier", "generator"}:
        report.add("kind", "fail", f"--kind must be classifier or generator, not {kind!r}")
        return report
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or keyword.iskeyword(name):
        report.add("name", "fail", f"{name!r}: use lower-case letters, digits and _ (it becomes the module name)")
        return report
    target = Path(out_dir) / f"{name}.py"
    if target.exists() and not force:
        report.add("file", "fail", f"{target} exists; choose another --name or add --force")
        return report
    cls = _class_name(name)
    template = CLASSIFIER if kind == "classifier" else GENERATOR
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(template.format(name=name, module=name, cls=cls))
    report.add(
        "file",
        "pass",
        f"{target}: {kind} {cls} with TODOs in __init__, card and "
        + ("predict()" if kind == "classifier" else "answer()"),
    )
    report.values.update(file=str(target), model=f"{name}:{cls}", kind=kind)
    folder = Path(out_dir).resolve()
    same_dir = folder == Path.cwd().resolve()
    report.next = [
        f"fill in the TODOs of {target}"
        + (" (`deepecg-bench heads` lists the output names)" if kind == "classifier" else ""),
        f"deepecg-bench dry-run --model {name}:{cls}" + ("" if same_dir else f"   (run it in {folder})"),
    ]
    return report


def heads() -> Report:
    """The prediction heads of the benchmark (from the packaged spec)."""
    spec = load_spec()
    report = Report("heads")
    report.values.update(
        diagnostic=list(spec.dx_heads),
        endpoints=list(spec.biomarker_heads),
        regression=list(spec.other_heads),
        aliases=dict(spec.head_aliases),
    )
    report.add("diagnostic", "info", f"{len(spec.dx_heads)} heads 'dx:<class>': higher = class more likely")
    report.add("endpoints", "info", f"{', '.join(spec.biomarker_heads)}: higher = more likely")
    report.add("regression", "info", f"{', '.join(spec.other_heads)}: LVEF in %")
    return report


def heads_text(report: Report) -> str:
    """The head names, one per line, under their group."""
    lines = []
    for group in ("diagnostic", "endpoints", "regression"):
        lines += [f"# {group}", *report.values[group], ""]
    return "\n".join(lines).rstrip()


def skill_source() -> Path:
    """The packaged skill folder."""
    return Path(str(resources.files("deepecg_bench") / "skills" / SKILL_NAME))


def install_skill(
    agent: str | None = None, user: bool = False, to: str | Path | None = None, force: bool = False
) -> Report:
    """Copy the skill to ``<to>/deepecg-bench``, or to the skill folder of ``agent`` (project or ``user`` level)."""
    report = Report("skill install")
    if to is None:
        if agent not in SKILL_DIRS:
            report.add("target", "fail", f"give --agent ({', '.join(SKILL_DIRS)}) or --to DIR")
            return report
        to = SKILL_DIRS[agent][1 if user else 0]
    target = Path(to).expanduser() / SKILL_NAME
    if target.exists() and not force:
        report.add("target", "fail", f"{target} exists; add --force to replace it")
        return report
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(skill_source(), target)
    files = sorted(str(p.relative_to(target)) for p in target.rglob("*") if p.is_file())
    report.add("skill", "pass", f"{SKILL_NAME} installed in {target} ({len(files)} files)")
    report.values.update(installed=str(target), files=files)
    report.next = ["ask the agent: evaluate my model on DeepECG-Bench (it reads the skill when the task matches)"]
    return report
