"""Path helpers relative to the project root."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def join_project_path(root: Path, value: str | Path) -> Path:
    """Join a project-relative path without canonicalizing either component."""

    path = Path(value)
    return path if path.is_absolute() else root / path


def resolve_project_path(root: Path, value: str | Path) -> Path:
    """Resolve an absolute path or a path relative to ``root``."""

    return join_project_path(root, value).resolve()


def project_relative_path(root: Path, path: str | Path) -> str:
    """Return a portable project-relative path."""

    root = root.resolve()
    return resolve_project_path(root, path).relative_to(root).as_posix()


def safe_scene_id(value: Any) -> str:
    """Return a scene identifier that is safe as one path component."""

    scene_id = str(value)
    if not scene_id or Path(scene_id).name != scene_id or scene_id in {".", ".."}:
        raise ValueError(f"invalid scene id: {scene_id!r}")
    return scene_id
