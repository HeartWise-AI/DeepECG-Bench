"""Doctor: check the installation and, when given, the dataset folder, and say what to do next.

``deepecg-bench doctor [--data DIR] [--full]`` reports the package version, the optional extras, the GPUs and, for a
dataset folder, whether it is the released benchmark: the ECG and question sets (through the hashes of the packaged
spec), the ground-truth files (through ``SHA256SUMS.txt``), a few WFDB records and the page images. It reads the tables
only to count and hash identifiers, and prints aggregates only.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as md
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .checks import Report, describe_error
from .provenance import sha256
from .release import GROUND_TRUTH_FILES
from .spec import id_set_hash, load_spec

#: extra -> (modules it installs, what it is needed for)
EXTRAS: dict[str, tuple[tuple[str, ...], str]] = {
    "run": (("wfdb",), "run a model on the WFDB records, dry-run"),
    "render": (("matplotlib", "PIL"), "ECG page images for image models"),
    "judge": (("requests",), "LLM-judge scoring of free-text answers"),
    "lexical": (("nltk", "rouge_score"), "ROUGE / BLEU-4 / METEOR of answers"),
    "labeler": (("torch", "transformers"), "report-labeler F1 of free-text interpretations"),
}
REQUIRED = (
    "record_list.csv",
    "metadata.csv",
    "labels.csv",
    "qa_pairs.parquet",
    "label_vocabulary.json",
    "SHA256SUMS.txt",
)
EXPECTED = ("README.md", "LICENSE.txt", "RECORDS", "data_dictionary.csv")


def _version(module: str) -> str | None:
    try:
        importlib.import_module(module)
    except Exception:
        return None
    name = {"PIL": "pillow", "rouge_score": "rouge-score"}.get(module, module)
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "installed"


def _gpus() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            return f"{len(names)} CUDA GPU(s) visible to torch: {', '.join(sorted(set(names)))}"
        return "torch is installed but sees no CUDA GPU"
    except ImportError:
        pass
    if shutil.which("nvidia-smi"):
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout
        n = sum(line.startswith("GPU ") for line in out.splitlines())
        return f"{n} NVIDIA GPU(s) (nvidia-smi); torch is not installed"
    return "no GPU found (torch not installed, no nvidia-smi)"


def _installation(report: Report) -> None:
    ok = sys.version_info >= (3, 10)
    report.add("python", "pass" if ok else "fail", f"Python {sys.version.split()[0]} (3.10 or newer needed)")
    report.add("package", "pass", f"deepecg-bench {__version__}")
    extras: dict[str, bool] = {}
    for extra, (modules, purpose) in EXTRAS.items():
        versions = {m: _version(m) for m in modules}
        extras[extra] = all(versions.values())
        if extras[extra]:
            shown = ", ".join(f"{m} {v}" for m, v in versions.items())
            report.add(f"extra [{extra}]", "pass", f"{shown} ({purpose})")
        else:
            report.add(f"extra [{extra}]", "info", f"not installed; needed for: {purpose}")
    if extras["render"] and _version("matplotlib") != "3.10.9":
        report.add("extra [render]", "warn", "the pages were checked pixel by pixel with matplotlib 3.10.9")
    report.values["extras"] = extras
    report.add("gpu", "info", _gpus())


def _id_hash(path: Path, column: str) -> tuple[int, str]:
    table = (
        pd.read_parquet(path, columns=[column]) if path.suffix == ".parquet" else pd.read_csv(path, usecols=[column])
    )
    ids = table[column].astype(str)
    return len(ids), id_set_hash(ids)


def _dataset(report: Report, root: Path, full: bool) -> None:
    if not root.is_dir():
        report.add("dataset", "fail", f"{root} is not a folder")
        return
    missing = [f for f in REQUIRED if not (root / f).exists()]
    if missing:
        report.add("dataset files", "fail", f"missing: {', '.join(missing)} (is this the DeepECG-Bench folder?)")
        return
    absent = [f for f in EXPECTED if not (root / f).exists()]
    report.add(
        "dataset files",
        "warn" if absent else "pass",
        f"missing: {', '.join(absent)}" if absent else "every expected file is present",
    )
    spec = load_spec()
    n_ecg, h_ecg = _id_hash(root / "record_list.csv", "ecg_id")
    released_ecgs = h_ecg == spec.ecgs.sha256
    report.add(
        "ECGs",
        "pass" if released_ecgs else "warn",
        f"{n_ecg:,} ECGs"
        + (", the released set" if released_ecgs else f"; not the released set of {spec.ecgs.count:,} ECGs"),
    )
    n_qa, h_qa = _id_hash(root / "qa_pairs.parquet", "qa_id")
    released_qa = h_qa == spec.questions.sha256
    report.add(
        "questions",
        "pass" if released_qa else "warn",
        f"{n_qa:,} questions"
        + (", the released set" if released_qa else f"; not the released set of {spec.questions.count:,}"),
    )
    sums = {}
    for line in (root / "SHA256SUMS.txt").read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip()] = digest
    bad = [f for f in GROUND_TRUTH_FILES if sums.get(f) != sha256(root / f)]
    if bad:
        report.add("ground truth", "fail", f"files differ from SHA256SUMS.txt: {', '.join(bad)}")
    else:
        gt_hash = hashlib.sha256("".join(f"{f}:{sums[f]}\n" for f in GROUND_TRUTH_FILES).encode()).hexdigest()
        same = gt_hash == spec.gt_hash
        report.add(
            "ground truth",
            "pass" if same else "warn",
            "the ground-truth files match their checksums"
            + (
                "; scores are comparable with the published results"
                if same
                else "; gt_hash differs from the published benchmark, so scores are not comparable with it"
            ),
        )
    if full:
        wrong = [f for f, h in sums.items() if not (root / f).exists() or sha256(root / f) != h]
        report.add(
            "all checksums",
            "fail" if wrong else "pass",
            f"{len(wrong)} of {len(sums):,} files differ" if wrong else f"{len(sums):,} files verified",
        )
    _records(report, root)
    pages = root / "pages"
    n_pages = sum(1 for _ in pages.rglob("*.png")) if pages.is_dir() else 0
    report.values["pages"] = n_pages
    if n_pages >= n_ecg:
        report.add("pages", "pass", f"{n_pages:,} page images in pages/ (for image models)")
    else:
        report.add(
            "pages",
            "warn" if released_ecgs else "info",
            f"{n_pages:,} of {n_ecg:,} page images in pages/ (the released folder has one per ECG, read by image "
            f"models); `deepecg-bench render --data {root} --out {pages}` draws pages from the WFDB records",
        )
    licence = root / "LICENSE.txt"
    if licence.exists():
        title = licence.read_text().splitlines()[0].strip()
        report.add(
            "licence",
            "info",
            f"{title}: do not share the data, do not try to identify anyone, and keep "
            "the data away from services that keep or train on it",
        )


def _records(report: Report, root: Path) -> None:
    try:
        import wfdb
    except ImportError:
        report.add("WFDB records", "info", "not read: install the [run] extra")
        return
    paths = pd.read_csv(root / "record_list.csv", usecols=["path"]).path.astype(str).tolist()
    sample = sorted({paths[0], paths[len(paths) // 2], paths[-1]})
    try:
        shapes = []
        for p in sample:
            rec = wfdb.rdrecord(str(root / p))
            shapes.append((rec.n_sig, rec.fs, rec.sig_len))
    except Exception as exc:
        report.add("WFDB records", "fail", describe_error(exc))
        return
    ok = all(s == (12, 250, 2500) for s in shapes)
    report.add(
        "WFDB records",
        "pass" if ok else "warn",
        f"{len(sample)} records read: " + ("12 leads, 250 Hz, 2,500 samples" if ok else str(shapes)),
    )


def doctor(data: str | Path | None = None, full: bool = False) -> Report:
    """Check the installation, and the dataset folder ``data`` when given (``full``: verify every checksum)."""
    report = Report("doctor")
    _installation(report)
    if data is None:
        report.add("dataset", "info", "no --data folder given; the dry run and validate need none")
        report.next = [
            "deepecg-bench doctor --data DATA   (DATA: the user's DeepECG-Bench folder from PhysioNet)",
            "deepecg-bench new-model --kind classifier|generator --name MY_MODEL",
            "deepecg-bench dry-run --model MY_MODEL:MyModel",
        ]
        return report
    root = Path(data)
    _dataset(report, root, full)
    report.values["data"] = str(root)
    if report.ok:
        report.next = [
            "deepecg-bench dry-run --model MODULE:Class   (before the real run)",
            f"deepecg-bench run --model MODULE:Class --data {root} --out runs/MODEL",
        ]
    else:
        report.next = ["fix the failed checks; the folder must be the DeepECG-Bench release from PhysioNet"]
    return report
