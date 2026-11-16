#!/usr/bin/env python3
"""Generate, render and publish the one-object dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.core.schema import schema_value
from tools.cli.dataset_generation import (
    Layout,
    generation_layout as object_generation_layout,
    publish_dataset,
    run,
    run_once,
)
from tools.core.json_io import read_json as load_json
from tools.physics.specialized_backend_registry import load_specialized_backends
from tools.release.base_release_view import PipelineSpec
from tools.release.source_release import publish_source_release


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GENERIC_SCHEMA = "scenario_pybullet_rigid_metadata"


def generation_layout(root: Path, work_id: str, release_root: Path) -> Layout:
    return object_generation_layout(
        root, work_id, release_root, object_count=1
    )


def render_base(
    *,
    root: Path,
    layout: Layout,
    workers: int,
    gpus: str,
    resume: bool,
) -> None:
    plan = load_json(layout.base_render / "render_plan.json")
    counts = {str(key): int(value) for key, value in plan["pipeline_counts"].items()}
    if counts.get("generic_pybullet", 0):
        bound = Path(plan["generic_bound_manifest"])
        run_once(
            [
                sys.executable,
                "-m",
                "tools.rendering.bind_pybullet_visuals",
                "--manifest",
                str(plan["generic_source_manifest"]),
                "--output-root",
                str(layout.base_render / "generic"),
                "--workers",
                str(min(workers, counts["generic_pybullet"])),
            ],
            completion=bound,
            resume=resume,
        )
        command = [
            sys.executable,
            "-m",
            "tools.rendering.render_pybullet_manifest",
            "--manifest",
            str(bound),
            "--workers",
            str(workers),
            "--gpus",
            gpus,
        ]
        if resume:
            command.append("--resume")
        run(command)

    for backend in load_specialized_backends(root, object_count=1):
        pipeline = str(backend["pipeline"])
        count = counts.get(pipeline, 0)
        if not count:
            continue
        branch = str(backend["sweep_branch"])
        command = [
            sys.executable,
            "-m",
            "tools.rendering.render_asset_proxy_manifest",
            "--renderer",
            str(backend["renderer_id"]),
            "--manifest",
            str(plan[f"{branch}_render_input_manifest"]),
            "--workers",
            str(workers),
            "--gpus",
            gpus,
        ]
        if resume:
            command.append("--resume")
        run(command)


def render_sweep(
    *,
    root: Path,
    layout: Layout,
    workers: int,
    gpus: str,
    resume: bool,
) -> None:
    plan = load_json(layout.sweep_render / "manifest.json")
    counts = {str(key): int(value) for key, value in plan["branch_counts"].items()}
    if counts.get("asset", 0):
        base_plan = load_json(layout.base_render / "render_plan.json")
        run(
            [
                sys.executable,
                "-m",
                "tools.rendering.freeze_asset_sweep_cameras",
                "--manifest",
                str(layout.sweep_render / "asset" / "render_input_manifest.json"),
                "--base-manifest",
                str(base_plan["asset_render_input_manifest"]),
            ],
        )
    if counts.get("generic", 0):
        bound_root = layout.sweep_render / "generic" / "bound"
        bound = bound_root / "bound_manifest.json"
        run_once(
            [
                sys.executable,
                "-m",
                "tools.rendering.bind_physics_sweep_visuals",
                "--sweep-manifest",
                str(layout.sweep_render / "generic" / "physics_manifest.json"),
                "--base-bound-manifest",
                str(layout.base_render / "generic" / "bound_manifest.json"),
                "--output-root",
                str(bound_root),
            ],
            completion=bound,
            resume=resume,
        )
        base_result = bound_root / "base_render_manifest.json"
        base_command = [
            sys.executable,
            "-m",
            "tools.rendering.render_pybullet_manifest",
            "--manifest",
            str(bound),
            "--sweep-kind",
            "base",
            "--result-manifest",
            str(base_result),
            "--workers",
            str(workers),
            "--gpus",
            gpus,
        ]
        if resume:
            base_command.append("--resume")
        run(base_command)
        result = bound_root / "derived_render_manifest.json"
        command = [
            sys.executable,
            "-m",
            "tools.rendering.render_pybullet_manifest",
            "--manifest",
            str(bound),
            "--sweep-kind",
            "sweep",
            "--result-manifest",
            str(result),
            "--workers",
            str(workers),
            "--gpus",
            gpus,
        ]
        if resume:
            command.append("--resume")
        run(command)

    for backend in load_specialized_backends(root, object_count=1):
        branch = str(backend["sweep_branch"])
        if not counts.get(branch, 0):
            continue
        base_result = layout.sweep_render / branch / "base_render_manifest.json"
        base_command = [
            sys.executable,
            "-m",
            "tools.rendering.render_asset_proxy_manifest",
            "--renderer",
            str(backend["renderer_id"]),
            "--manifest",
            str(layout.sweep_render / branch / "base_render_input_manifest.json"),
            "--result-manifest",
            str(base_result),
            "--workers",
            str(workers),
            "--gpus",
            gpus,
        ]
        if resume:
            base_command.append("--resume")
        run(base_command)
        result = layout.sweep_render / branch / "derived_render_manifest.json"
        command = [
            sys.executable,
            "-m",
            "tools.rendering.render_asset_proxy_manifest",
            "--renderer",
            str(backend["renderer_id"]),
            "--manifest",
            str(layout.sweep_render / branch / "derived_render_input_manifest.json"),
            "--result-manifest",
            str(result),
            "--workers",
            str(workers),
            "--gpus",
            gpus,
        ]
        if resume:
            command.append("--resume")
        run(command)


def release_specs(
    root: Path, layout: Layout
) -> list[PipelineSpec]:
    release = load_json(layout.source_release / "manifest.json")
    metadata = load_json(root / str(release["metadata_manifest"]))
    selected = {str(schema_value(record["source_schema_version"])) for record in metadata["records"]}
    branches = {
        GENERIC_SCHEMA: "generic",
        **{
            str(schema_value(record["source_schema_version"])): str(record["sweep_branch"])
            for record in load_specialized_backends(root, object_count=1)
        },
    }
    specs = []
    for schema in sorted(selected):
        branch = branches[schema]
        sweep_root = (
            layout.sweep_render / branch / "bound"
            if schema == GENERIC_SCHEMA
            else layout.sweep_render / branch
        )
        specs.append(PipelineSpec(branch, schema, root, sweep_root))
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-id", required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--physics-workers", type=int, default=4)
    parser.add_argument("--render-workers", type=int, default=4)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--release-root", type=Path, default=Path("outputs/one_object"))
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    layout = generation_layout(root, args.work_id, args.release_root)

    run_once(
        [
            sys.executable,
            "-m",
            "tools.sampling.sample_one_object_scene_matrix",
            "--output-dataset",
            f"{args.work_id}/base",
            "--count",
            str(args.count),
            "--seed",
            str(args.seed),
            "--physics-workers",
            str(args.physics_workers),
        ],
        completion=layout.base_manifest,
        resume=args.resume,
    )
    run_once(
        [
            sys.executable,
            "-m",
            "tools.rendering.prepare_render_manifests",
            "--manifest",
            str(layout.base_manifest),
            "--output-root",
            str(layout.base_render),
        ],
        completion=layout.base_render / "render_plan.json",
        resume=args.resume,
    )
    render_base(
        root=root,
        layout=layout,
        workers=args.render_workers,
        gpus=args.gpus,
        resume=args.resume,
    )
    run_once(
        [
            sys.executable,
            "-m",
            "tools.sampling.derive_physics_sweep",
            "--base-manifest",
            str(layout.base_manifest),
            "--output-dir",
            str(layout.sweep_metadata),
        ],
        completion=layout.sweep_metadata / "manifest.json",
        resume=args.resume,
    )
    run_once(
        [
            sys.executable,
            "-m",
            "tools.physics.run_pybullet_batch",
            "--manifest",
            str(layout.sweep_metadata / "manifest.json"),
            "--output-root",
            str(layout.sweep_physics),
            "--workers",
            str(args.physics_workers),
        ],
        completion=layout.sweep_physics / "manifest.json",
        resume=args.resume,
    )
    if not (layout.source_release / "manifest.json").is_file():
        publish_source_release(
            root=root,
            base_manifest_path=layout.base_manifest,
            sweep_metadata_manifest_path=layout.sweep_metadata / "manifest.json",
            sweep_physics_manifest_path=layout.sweep_physics / "manifest.json",
            output=layout.source_release,
            object_count=1,
            dataset_id="scenario_one_object",
        )
    elif not args.resume:
        raise FileExistsError(
            f"stage already exists; pass --resume: {layout.source_release}"
        )
    run_once(
        [
            sys.executable,
            "-m",
            "tools.rendering.prepare_sweep_render_manifests",
            "--release-manifest",
            str(layout.source_release / "manifest.json"),
            "--staged-base-manifest",
            str(layout.base_render / "staged_manifest.json"),
            "--output-root",
            str(layout.sweep_render),
        ],
        completion=layout.sweep_render / "manifest.json",
        resume=args.resume,
    )
    render_sweep(
        root=root,
        layout=layout,
        workers=args.render_workers,
        gpus=args.gpus,
        resume=args.resume,
    )
    specs = release_specs(root, layout)
    result = publish_dataset(
        expected_object_count=1,
        release_project_root=root,
        release_manifest=layout.source_release / "manifest.json",
        release_root=layout.canonical_release,
        pipeline_specs=specs,
        workers=args.render_workers,
        resume=args.resume,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
