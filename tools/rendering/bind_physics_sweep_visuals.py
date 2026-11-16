#!/usr/bin/env python3
"""Bind sweep trajectories to the frozen visual binding of each base scene."""

from __future__ import annotations

import argparse
import copy
import tempfile
from pathlib import Path
from typing import Any

from tools.core.json_io import read_json as load_json
from tools.core.json_io import write_json_atomic as write_json
from tools.core.paths import (
    project_relative_path as root_relative,
    resolve_project_path as project_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def bind_one(
    root: Path,
    sweep_sample: dict[str, Any],
    base_bound_by_scene: dict[str, dict[str, Any]],
    output_root: Path,
    published_root: Path | None = None,
) -> dict[str, Any]:
    published_root = published_root or output_root
    scene_id = str(sweep_sample["scene_id"])
    sweep_path = project_path(root, str(sweep_sample["metadata_path"]))
    sweep = load_json(sweep_path)
    sweep_binding = sweep["sweep"]
    parent_scene_id = str(sweep_binding["parent_scene_id"])
    parent_bound = base_bound_by_scene[parent_scene_id]
    parent_bound_path = project_path(root, str(parent_bound["metadata_path"]))
    parent_metadata = load_json(parent_bound_path)

    trajectory_path = project_path(root, str(sweep_sample["trajectory_path"]))

    bound = copy.deepcopy(sweep)
    bound["schema_version"] = "scenario_pybullet_rigid_bound_metadata"
    bound["trajectory"] = {"path": root_relative(root, trajectory_path)}
    # Sweeps keep the camera, lights and scene of their base.
    bound["visualization"] = copy.deepcopy(parent_metadata["visualization"])
    render = bound["visualization"]["render"]
    render["video_path"] = root_relative(
        root, published_root / "videos" / f"{scene_id}.mp4"
    )
    render["inspection_frame_dir"] = root_relative(
        root, published_root / "frames" / scene_id
    )
    render["instance_mask_dir"] = root_relative(
        root, published_root / "masks" / scene_id
    )
    output_path = output_root / "metadata" / f"{scene_id}.json"
    write_json(output_path, bound)
    return {
        "scene_id": scene_id,
        "metadata_path": root_relative(
            root, published_root / "metadata" / f"{scene_id}.json"
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-manifest", type=Path, required=True)
    parser.add_argument("--base-bound-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    output_root = project_path(root, str(args.output_root))
    sweep_manifest_path = project_path(root, str(args.sweep_manifest))
    base_bound_manifest_path = project_path(root, str(args.base_bound_manifest))
    sweep_samples = load_json(sweep_manifest_path)["records"]
    base_bound_manifest = load_json(base_bound_manifest_path)
    base_bound_by_scene = {
        str(record["scene_id"]): record
        for record in base_bound_manifest["samples"]
    }
    if output_root.exists():
        raise SystemExit(f"output exists: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = tempfile.TemporaryDirectory(
        prefix=f".{output_root.name}.", dir=output_root.parent
    )
    staging = Path(temporary_output.name)
    try:
        records = [
            bind_one(root, sample, base_bound_by_scene, staging, output_root)
            for sample in sweep_samples
        ]
        manifest = {
            "output_root": root_relative(root, output_root),
            "samples": records,
        }
        write_json(staging / "bound_manifest.json", manifest)
        staging.replace(output_root)
    finally:
        temporary_output.cleanup()
    print(f"bound manifest: {output_root / 'bound_manifest.json'}")
    print(f"samples: {len(records)}")


if __name__ == "__main__":
    main()
