"""Fail when a tracked file contains a server path, an internal release name or a private identifier pattern.

python tools/check_forbidden.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS = {
    "server path": re.compile(r"/volume/|/media/|/mnt/data"),
    "private folder": re.compile(r"\bprivate/"),
    "internal release name": re.compile(r"release_v\d|bench_runs_v\d|\bv3\.0\.0\b"),
    "old task name": re.compile(r"\bACCO\b"),
    "home directory": re.compile(r"/root/|/home/\w+"),
}
SKIP_SUFFIXES = {".parquet", ".npz", ".png", ".pdf"}
THIS = Path(__file__).resolve()


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout
    return [Path(p) for p in out.splitlines()]


def main() -> int:
    hits = 0
    for path in tracked_files():
        if path.suffix in SKIP_SUFFIXES or path.resolve() == THIS or not path.is_file():
            continue
        text = path.read_text(errors="ignore")
        for name, pattern in PATTERNS.items():
            for m in pattern.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                print(f"{path}:{line}: {name}: {m.group(0)!r}")
                hits += 1
    print(f"{hits} forbidden string(s)" if hits else "no forbidden strings")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
