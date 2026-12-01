#!/usr/bin/env python3
"""Собрать CPU-архив исходников без зависимостей, кэшей, логов и ПДн."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXCLUDED_DIRS = {
    ".git", ".pytest_cache", "__pycache__", "node_modules", "dist", ".tmp-ui",
    ".mypy_cache", ".ruff_cache", ".venv", "venv", "env", "eval-data",
}
EXCLUDED_NAMES = {"restricted_sources.json", ".coverage"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".log", ".zip", ".tar", ".gz", ".tgz", ".7z"}


def included(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if any(part in EXCLUDED_DIRS for part in relative.parts):
        return False
    if path.name in EXCLUDED_NAMES or path.name.startswith(".env"):
        return False
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    return path.is_file() and not path.is_symlink()


def build(output: Path) -> tuple[int, int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    files = sorted((path for path in ROOT.rglob("*") if included(path)), key=lambda path: path.as_posix())
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, Path("a-t") / path.relative_to(ROOT))
    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
        for name in names:
            parts = Path(name).parts
            if any(part in EXCLUDED_DIRS for part in parts):
                raise RuntimeError(f"В архив попал исключённый каталог: {name}")
            if Path(name).name in EXCLUDED_NAMES or Path(name).name.startswith(".env") or Path(name).suffix.lower() in EXCLUDED_SUFFIXES:
                raise RuntimeError(f"В архив попал исключённый файл: {name}")
    return len(files), output.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "a-t-cpu.zip")
    args = parser.parse_args()
    count, size = build(args.output.resolve())
    print(f"{args.output.resolve()}: {count} files, {size / 1024 / 1024:.2f} MiB")


if __name__ == "__main__":
    main()
