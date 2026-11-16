#!/usr/bin/env python3
"""Write scene metadata and the record of its simulation outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.core.json_io import read_json as load_json
from tools.core.json_io import write_json_atomic as write_json


def project_relative(root: Path, path: Path) -> str:
    return str(path.resolve().relative_to(root.resolve()))


def freeze_metadata(path: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Write the metadata and return it as read back from the file."""

    write_json(path, metadata)
    return load_json(path)


def write_simulation_record(
    *,
    root: Path,
    metadata_path: Path,
    metadata: dict[str, Any],
    trajectory_path: Path,
    audit_path: Path,
    record_path: Path,
) -> dict[str, Any]:
    """Record the metadata, trajectory and audit paths of one simulation."""

    record = {
        "scene_id": str(metadata["scene_id"]),
        "metadata": {"path": project_relative(root, metadata_path)},
        "trajectory": {"path": project_relative(root, trajectory_path)},
        "audit": {"path": project_relative(root, audit_path)},
    }
    write_json(record_path, record)
    return record


def load_simulation_record(
    *,
    root: Path,
    metadata: dict[str, Any],
) -> tuple[dict[str, Any], Path, Path]:
    """Resolve the simulation record and its trajectory and audit paths."""

    record_path = root / str(metadata["physics"]["simulation_record_path"])
    record = load_json(record_path)
    if "trajectory_path" in record:
        trajectory = project_relative(root, Path(str(record["trajectory_path"])))
        audit = project_relative(root, Path(str(record["audit_path"])))
    else:
        trajectory = str(record["trajectory"]["path"])
        audit = str(record["audit"]["path"])
    return record, root / trajectory, root / audit
