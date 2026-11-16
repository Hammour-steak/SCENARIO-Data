#!/usr/bin/env python3
"""Prepare the render manifests of every sweep group, one per scene type."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from tools.core.schema import schema_value
from tools.core.json_io import read_json as load_json
from tools.core.json_io import write_json_atomic as write_json
from tools.core.paths import resolve_project_path as project_path
from tools.dataset_contract.object_identity_contract import attach_object_identity
from tools.physics.specialized_backend_registry import specialized_by_schema

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def schema_branches(root: Path) -> dict[str, str]:
    return {
        "scenario_pybullet_rigid_metadata": "generic",
        **{
            schema: record["sweep_branch"]
            for schema, record in specialized_by_schema(root).items()
        },
    }


def relative(root: Path, path: Path) -> str:
    return str(path.resolve().relative_to(root))


def dispatched_paths(root: Path, physics: dict[str, Any]) -> dict[str, str]:
    trajectory = project_path(root, physics["trajectory_path"])
    audit = project_path(root, physics["audit_path"])
    record = trajectory.with_name("simulation_record.json")
    return {
        "trajectory_path": relative(root, trajectory),
        "audit_path": relative(root, audit),
        "simulation_record_path": relative(root, record),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-manifest", type=Path, required=True)
    parser.add_argument("--staged-base-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


@contextmanager
def preparation_directory(output_root: Path):
    """Write into a staging directory and move it into place when complete."""
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"output exists: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.preparing-", dir=output_root.parent))
    try:
        yield stage
        stage.rename(output_root)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    release_path = project_path(root, args.release_manifest)
    staged_path = project_path(root, args.staged_base_manifest)
    output_root = project_path(root, args.output_root)

    release = load_json(release_path)
    metadata_manifest = load_json(project_path(root, release["metadata_manifest"]))
    physics_manifest = load_json(project_path(root, release["physics_manifest"]))
    staged = load_json(staged_path)
    selected_parents = {
        str(record.get("metadata_path") or record.get("parent"))
        for record in staged["records"]
        if record.get("metadata_path") or record.get("parent")
    }
    selected = [
        record
        for record in metadata_manifest["records"]
        if str(record["parent"]) in selected_parents
    ]
    physics_by_scene = {
        str(record["scene_id"]): record for record in physics_manifest["records"]
    }
    branch_by_schema = schema_branches(root)

    branches: dict[
        str, list[tuple[dict[str, Any], dict[str, Any], dict[str, str]]]
    ] = {}
    for record in selected:
        physics = physics_by_scene[str(record["scene_id"])]
        branch = branch_by_schema[str(schema_value(record["source_schema_version"]))]
        branches.setdefault(branch, []).append(
            (record, physics, dispatched_paths(root, physics))
        )

    with preparation_directory(output_root) as stage:
        generic_records = []
        for _record, physics, paths in branches.get("generic", []):
            generic_records.append({**physics, **paths})
        if generic_records:
            write_json(
                stage / "generic" / "physics_manifest.json",
                {"records": generic_records},
            )

        for branch in sorted(set(branches) - {"generic"}):
            render_records = []
            partitioned_records: dict[str, list[dict[str, Any]]] = {
                "base": [],
                "derived": [],
            }
            for record, physics, paths in branches[branch]:
                source_path = project_path(root, physics["metadata_path"])
                bound = copy.deepcopy(load_json(source_path))
                bound.setdefault("physics", {}).update(paths)
                scene_id = str(record["scene_id"])
                frame_dir = output_root / branch / "frames" / scene_id
                video_path = output_root / branch / "videos" / f"{scene_id}.mp4"
                mask_path = output_root / branch / "masks" / scene_id
                bound.setdefault("render", {})["inspection_frame_dir"] = relative(
                    root, frame_dir
                )
                bound["render"]["video_path"] = relative(root, video_path)
                if schema_value(bound.get('schema_version')) in {'scenario_billiards_three_object_scene','scenario_passive_pinball_three_object_scene','scenario_marble_run_three_object_scene'}:
                    from tools.rendering.three_object_specialized_binding import bind_render_implementation
                    bind_render_implementation(bound)
                attach_object_identity(
                    bound,
                    trajectory_path=paths["trajectory_path"],
                    mask_path=relative(root, mask_path),
                )
                bound_path = output_root / branch / "metadata" / f"{scene_id}.json"
                write_json(stage / bound_path.relative_to(output_root), bound)
                render_record = {
                    "scene_id": scene_id,
                    "metadata_path": relative(root, bound_path),
                    "render_output": {
                        "video_path": relative(root, video_path),
                        "inspection_frame_dir": relative(root, frame_dir),
                    },
                }
                render_records.append(render_record)
                partitioned_records[
                    "base" if bound["sweep"]["kind"] == "base" else "derived"
                ].append(render_record)
            branch_output = relative(root, output_root / branch)
            write_json(
                stage / branch / "render_input_manifest.json",
                {"output_root": branch_output, "records": render_records},
            )
            for partition, records in partitioned_records.items():
                write_json(
                    stage / branch / f"{partition}_render_input_manifest.json",
                    {"output_root": branch_output, "records": records},
                )

        summary = {
            "branch_counts": {name: len(records) for name, records in branches.items()},
        }
        write_json(stage / "manifest.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
