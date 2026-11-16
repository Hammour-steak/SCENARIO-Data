#!/usr/bin/env python3
"""Merge generic and fixture two-object scenes into one base manifest."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from tools.core.schema import schema_value
from tools.core.json_io import read_json, write_json_atomic_sorted
from tools.core.paths import resolve_project_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "scenario_two_object_base_manifest"
SPECIALIZED_FAMILIES = {
    "billiards": "scenario_billiards_scene",
    "passive_pinball": "scenario_passive_pinball_scene",
    "marble_run": "scenario_marble_run_scene",
}


def assemble_base_manifest(
    root: Path,
    generic_manifest_path: Path,
    specialized_manifest_path: Path,
) -> dict[str, Any]:
    """Merge both sampling branches without copying metadata."""

    root = root.resolve()
    source_paths = {
        "generic": resolve_project_path(root, generic_manifest_path),
        "specialized": resolve_project_path(root, specialized_manifest_path),
    }
    records: list[dict[str, Any]] = []
    for source_name, source_path in source_paths.items():
        for sample in read_json(source_path)["samples"]:
            metadata_path = resolve_project_path(root, sample["metadata_path"])
            metadata = read_json(metadata_path)
            schema = str(schema_value(metadata.get("schema_version", "")))
            family = "generic" if source_name == "generic" else str(sample.get("family", ""))
            records.append(
                {
                    "scene_id": str(sample["scene_id"]),
                    "family": family,
                    "source_schema_version": schema,
                    "metadata_path": metadata_path.relative_to(root).as_posix(),
                }
            )
    records.sort(key=lambda record: str(record["scene_id"]))
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "scenario_two_object",
        "records": records,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generic-manifest", type=Path, required=True)
    parser.add_argument("--specialized-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    output = resolve_project_path(root, args.output)
    manifest = assemble_base_manifest(
        root, args.generic_manifest, args.specialized_manifest
    )
    write_json_atomic_sorted(output, manifest)
    print(output)


if __name__ == "__main__":
    main()
