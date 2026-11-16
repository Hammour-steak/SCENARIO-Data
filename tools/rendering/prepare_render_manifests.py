#!/usr/bin/env python3
"""Split a one-object base manifest into per-renderer render manifests."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from tools.core.json_io import read_json as load_json
from tools.core.json_io import write_json
from tools.core.paths import (
    project_relative_path as root_relative,
    resolve_project_path as project_path,
)
from tools.physics.specialized_backend_registry import specialized_by_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def stage_render_record(
    root: Path,
    source_record: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    record = copy.deepcopy(source_record)
    source_path = project_path(root, record["metadata_path"])
    scene_id = str(record["scene_id"])
    record["metadata_path"] = root_relative(root, source_path)
    record["render_output"] = {
        "video_path": root_relative(root, output_root / "videos" / f"{scene_id}.mp4"),
        "inspection_frame_dir": root_relative(root, output_root / "frames" / scene_id),
    }
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    source_manifest_path = project_path(root, args.manifest)
    source_manifest = load_json(source_manifest_path)
    specialized = specialized_by_pipeline(root, object_count=1)
    pipeline_order = ["generic_pybullet", *specialized]
    output_root = project_path(root, args.output_root)
    if output_root.exists():
        raise SystemExit(f"output exists: {output_root}")

    records = list(source_manifest["records"])
    selected_by_pipeline = {
        pipeline: [record for record in records if record["pipeline"] == pipeline]
        for pipeline in pipeline_order
    }

    source_generic = load_json(project_path(root, source_manifest["generic_manifest_path"]))
    selected_generic_paths = {
        str(record["metadata_path"])
        for record in selected_by_pipeline["generic_pybullet"]
    }
    generic_samples = [
        sample
        for sample in source_generic["samples"]
        if str(sample["metadata_path"]) in selected_generic_paths
    ]
    generic_source = copy.deepcopy(source_generic)
    generic_source["sample_count"] = len(generic_samples)
    generic_source["samples"] = generic_samples
    generic_source_path = output_root / "manifests" / "generic_source_manifest.json"

    source_asset = load_json(project_path(root, source_manifest["asset_proxy_manifest_path"]))
    selected_child_ids = {
        str(record["child_scene_id"])
        for record in selected_by_pipeline["asset_proxy"]
    }
    source_asset_records = {
        str(record["scene_id"]): record for record in source_asset["records"]
    }
    asset_root = output_root / "asset"
    staged_asset_records = [
        stage_render_record(root, source_asset_records[scene_id], asset_root)
        for scene_id in sorted(selected_child_ids)
    ]
    asset_manifest = {"output_root": str(asset_root), "records": staged_asset_records}
    asset_manifest_path = asset_root / "asset_render_manifest.json"

    staged_specialized: dict[str, tuple[Path, dict[str, Any]]] = {}
    for pipeline, backend in specialized.items():
        if pipeline == "asset_proxy":
            continue
        branch = str(backend["sweep_branch"])
        branch_root = output_root / branch
        branch_records = [
            stage_render_record(root, outer_record, branch_root)
            for outer_record in selected_by_pipeline[pipeline]
        ]
        branch_manifest = {
            "output_root": root_relative(root, branch_root),
            "records": branch_records,
        }
        manifest_path = branch_root / f"{branch}_manifest.json"
        staged_specialized[pipeline] = (
            manifest_path,
            branch_manifest,
        )

    plan = {
        "pipeline_counts": {
            pipeline: len(values) for pipeline, values in selected_by_pipeline.items()
        },
        "generic_source_manifest": str(generic_source_path),
        "generic_bound_manifest": str(output_root / "generic" / "bound_manifest.json"),
        "asset_render_input_manifest": str(asset_manifest_path),
    }
    for pipeline, backend in specialized.items():
        if pipeline == "asset_proxy":
            continue
        branch = str(backend["sweep_branch"])
        plan[f"{branch}_render_input_manifest"] = str(
            staged_specialized[pipeline][0]
        )
    output_root.mkdir(parents=True)
    write_json(generic_source_path, generic_source)
    write_json(asset_manifest_path, asset_manifest)
    for manifest_path, manifest in staged_specialized.values():
        write_json(manifest_path, manifest)
    write_json(output_root / "staged_manifest.json", {"records": records})
    write_json(output_root / "render_plan.json", plan)
    print(json.dumps(plan, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
