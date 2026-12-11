#!/usr/bin/env python3
"""Export only the clean task, never candidates, build products, or Git history."""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    if len(sys.argv) != 2:
        raise ValueError("usage: ./export.sh NEW_DIRECTORY")
    destination = Path(sys.argv[1]).expanduser().resolve()
    if destination == ROOT or ROOT in destination.parents:
        raise ValueError("export outside this problem directory")
    # Refuse an existing destination so old solutions cannot survive a re-export.
    files = [ROOT / name for name in
             ("README.md", "PROMPT.md", "CLAUDE.md", "CORRECTNESS.md", "build.sh", "run.sh", "export.sh", ".gitignore")]
    for name in ("harness", "tools", "tests"):
        for path in (ROOT / name).rglob("*"):
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            if path.is_symlink():
                raise ValueError(f"refusing symlink: {path}")
            if path.is_file():
                files.append(path)
    if any(p.is_symlink() for p in files):
        raise ValueError("refusing symlink in task files")
    destination.mkdir(parents=True, exist_ok=False)
    for source in files:
        target = destination / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (destination / "kernels").mkdir()
    (destination / "kernels" / ".gitkeep").touch()
    print(f"Clean task exported to {destination}")
    print("No candidate implementations, results, builds, or Git history were exported.")
    print("A directory is not a filesystem access restriction; use a fresh agent session.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
