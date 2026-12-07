"""Provenance records written into every run manifest: input files by name and hash, never by absolute path."""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import platform
from pathlib import Path

from . import __version__

#: Packages whose versions can change a score (bootstrap draws, metrics, file parsing).
_PACKAGES = ("numpy", "pandas", "scikit-learn", "pyarrow", "pyyaml")


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path: str | Path | None) -> dict[str, str] | None:
    """``{"file": <name>, "sha256": <hash>}`` for an input file, or None when there is no file."""
    if path is None:
        return None
    return {"file": Path(path).name, "sha256": sha256(path)}


def environment() -> dict[str, str]:
    """Code version, Python version and the versions of the packages that can change a score."""
    env = {"deepecg_bench": __version__, "python": platform.python_version()}
    for name in _PACKAGES:
        try:
            env[name] = md.version(name)
        except md.PackageNotFoundError:
            env[name] = "not installed"
    return env
