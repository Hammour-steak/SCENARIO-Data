"""Publish the source manifests of one object count."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from tools.core.json_io import read_json, write_json_atomic_sorted
from tools.core.paths import project_relative_path, resolve_project_path
from tools.core.sweep_values import sweep_target_indices


def publish_source_release(
    *,
    root: Path,
    base_manifest_path: Path,
    sweep_metadata_manifest_path: Path,
    sweep_physics_manifest_path: Path,
    output: Path,
    object_count: int,
    dataset_id: str,
    target_object_indices: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Collect the base, sweep metadata and sweep physics manifests in one release."""

    root = root.resolve()
    base_manifest_path = resolve_project_path(root, base_manifest_path)
    sweep_metadata_manifest_path = resolve_project_path(
        root, sweep_metadata_manifest_path
    )
    sweep_physics_manifest_path = resolve_project_path(
        root, sweep_physics_manifest_path
    )
    output = resolve_project_path(root, output)

    base = read_json(base_manifest_path)
    metadata_records = read_json(sweep_metadata_manifest_path)["records"]
    physics_records = read_json(sweep_physics_manifest_path)["records"]
    base_count = len(base["records"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}.", dir=output.parent
    ) as tmp:
        work = Path(tmp) / output.name
        work.mkdir()
        base_output = work / "base_manifest.json"
        metadata_output = work / "metadata_manifest.json"
        physics_output = work / "physics_manifest.json"
        write_json_atomic_sorted(base_output, {**base, "dataset_id": dataset_id})
        write_json_atomic_sorted(metadata_output, {"records": metadata_records})
        write_json_atomic_sorted(physics_output, {"records": physics_records})

        def published(path: Path) -> str:
            return project_relative_path(root, output / path.name)

        release = {
            "dataset_id": dataset_id,
            "sweep_target_object_indices": list(
                sweep_target_indices(object_count, target_object_indices)
            ),
            "base_count": base_count,
            "derived_count": len(metadata_records) - base_count,
            "base_manifest": published(base_output),
            "metadata_manifest": published(metadata_output),
            "physics_manifest": published(physics_output),
        }
        write_json_atomic_sorted(work / "manifest.json", release)
        work.replace(output)
    return release
