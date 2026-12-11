#!/usr/bin/env python3
"""Content hashes for standalone experiments; no Git repository required."""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
TRUSTED = ("PROMPT.md", "CLAUDE.md", "README.md", "CORRECTNESS.md", "build.sh", "run.sh", "export.sh", ".gitignore")


def valid_name(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("invalid kernel name")
    return value


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(kernel):
    valid_name(kernel)
    paths = [ROOT / p for p in TRUSTED]
    for directory in ("harness", "tools", "tests", f"kernels/{kernel}"):
        base = ROOT / directory
        if base.is_symlink():
            raise ValueError(f"source symlinks are not allowed: {base}")
        for path in sorted(base.rglob("*")):
            if "__pycache__" in path.parts or "results" in path.relative_to(base).parts:
                continue
            if path.is_symlink():
                raise ValueError(f"source symlinks are not allowed: {path}")
            if path.is_file() and path.suffix not in (".md", ".pyc"):
                paths.append(path)
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"source symlinks are not allowed: {path}")
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def verify(kernel):
    valid_name(kernel)
    directory = ROOT / "build" / kernel
    record = json.loads((directory / "build.json").read_text())
    if record["sources"] != inventory(kernel):
        raise ValueError("source inventory changed; rebuild before running")
    if record["binary_sha256"] != digest(directory / "bench"):
        raise ValueError("binary changed; rebuild before running")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    try:
        if len(sys.argv) != 3 or sys.argv[1] != "verify":
            raise ValueError("usage: provenance.py verify KERNEL")
        verify(sys.argv[2])
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(str(exc))
