"""Directory names of the published dataset."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_COUNT_WORDS = {1: "one", 2: "two", 3: "three"}


def dataset_directory_name(object_count: int) -> str:
    return f"{_COUNT_WORDS.get(object_count, str(object_count))}_object"


def release_roots(
    release_root: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> tuple[Path, Path]:
    release_root = Path(release_root)
    if not release_root.is_absolute():
        release_root = project_root / release_root
    release_root = release_root.resolve(strict=False)
    return release_root / "base", release_root / "sweep"
