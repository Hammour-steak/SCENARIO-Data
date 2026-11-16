#!/usr/bin/env python3
"""Generate, render and publish the two-object dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.core.schema import schema_value
from tools.cli.dataset_generation import (
    RELEASED_BASE_MANIFEST,
    SOURCE_MANIFEST,
    SOURCE_ROOT,
    Layout,
    generation_layout as object_generation_layout,
    publish_dataset,
    run,
    run_once,
)
from tools.cli.two_object_admission import (
    SWEEP_TARGET_OBJECT_INDICES,
    admit_two_object_groups,
)
from tools.core.json_io import frozen_json, read_json, write_json_atomic
from tools.core.sampling_counts import allocate_counts
from tools.release.base_release_view import PipelineSpec
from tools.release.source_release import publish_source_release
from tools.sampling.assemble_two_object_base import SPECIALIZED_FAMILIES
from tools.sampling.released_object_sources import (
    localize_marble_source_rows,
    released_generation_records,
)
from tools.sampling.two_object_sampling_request import effective_matrix


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GENERIC_SCHEMA = "scenario_pybullet_rigid_metadata"
OBJECT_COUNT = 2
MAX_ADMISSION_ATTEMPTS = 8
FAMILY_WEIGHTS = {"generic": 92.8, "billiards": 2.4, "passive_pinball": 2.4, "marble_run": 2.4}
TWO_OBJECT_MATRIX = Path("configs/two_object_sampling_matrix.json")
SAMPLING_REQUEST = Path("configs/two_object_sampling_request.json")
TWO_OBJECT_SPECIALIZED_RULES = Path("configs/two_object_specialized_scene_rules.json")
TEMPLATE_SCHEMAS = {
    "scenario_billiards_scene": "billiards",
    "scenario_passive_pinball_scene": "passive_pinball",
    "scenario_marble_run_scene": "marble_run",
}


def generation_layout(root: Path, work_id: str, release_root: Path) -> Layout:
    return object_generation_layout(
        root, work_id, release_root, object_count=OBJECT_COUNT
    )


def sampling_request(count: int, seed: int, root: Path = PROJECT_ROOT) -> dict:
    """Split the bases over the families, covering every fixture profile."""
    rules = read_json(root / TWO_OBJECT_SPECIALIZED_RULES)
    request = read_json(root / SAMPLING_REQUEST)
    minimum = {family["id"]: len(family["profiles"]) for family in rules["scene_families"]}
    if count < 1 + sum(minimum.values()):
        raise ValueError(f"two-object scenes need at least {1 + sum(minimum.values())} bases")
    counts = allocate_counts(count - sum(minimum.values()), FAMILY_WEIGHTS)
    for family, value in minimum.items():
        counts[family] += value
        variation = request["specialized_variation"][family]
        capacity = value * len(variation["separation_scales"]) * len(variation["speed_scales"])
        counts["generic"] += max(0, counts[family] - capacity)
        counts[family] = min(counts[family], capacity)
    request["family_base_counts"] = counts
    request["generic_coverage"]["seed"] = seed
    return request


def specialized_templates(root: Path, inputs: Path) -> dict[str, Path]:
    """Write one released one-object scene per fixture family as its template."""
    rows = released_generation_records(
        root=root,
        released_base_manifest_path=root / RELEASED_BASE_MANIFEST,
        source_root=root / SOURCE_ROOT,
        source_manifest_path=root / SOURCE_MANIFEST,
        family_schemas=TEMPLATE_SCHEMAS,
    )
    templates = {}
    for schema, family in TEMPLATE_SCHEMAS.items():
        row = next(row for row in rows if row["metadata"]["schema_version"] == schema)
        if family == "marble_run":
            row = localize_marble_source_rows([row], root / SOURCE_ROOT, root, inputs / "collision")[0]
        path = inputs / f"{family}_template.json"
        frozen_json(path, row["metadata"])
        templates[family] = path
    return templates


def render_sweep(
    *, root: Path, layout: Layout, workers: int, gpus: str, resume: bool
) -> None:
    """Render each admitted sample once, completing all bases before derivatives."""
    plan = read_json(layout.sweep_render / "manifest.json")
    counts = {str(key): int(value) for key, value in plan["branch_counts"].items()}

    bound_root = layout.sweep_render / "generic" / "bound"
    bound = bound_root / "bound_manifest.json"
    if counts.get("generic", 0):
        run_once(
            [
                sys.executable, "-m", "tools.rendering.bind_physics_sweep_visuals",
                "--sweep-manifest", str(layout.sweep_render / "generic" / "physics_manifest.json"),
                "--base-bound-manifest", str(layout.base_render / "generic" / "bound_manifest.json"),
                "--output-root", str(bound_root),
            ],
            completion=bound,
            resume=resume,
        )
    for kind, result_name in (
        ("base", "base_render_manifest.json"),
        ("sweep", "derived_render_manifest.json"),
    ):
        for branch in ("generic", *SPECIALIZED_FAMILIES):
            if not counts.get(branch, 0):
                continue
            render_root = bound_root if branch == "generic" else layout.sweep_render / branch
            result = render_root / result_name
            if branch == "generic":
                command = [
                    sys.executable, "-m", "tools.rendering.render_pybullet_manifest",
                    "--manifest", str(bound), "--sweep-kind", kind,
                ]
            else:
                partition = "base" if kind == "base" else "derived"
                command = [
                    sys.executable, "-m", "tools.rendering.render_asset_proxy_manifest",
                    "--renderer", "two_object_specialized",
                    "--manifest", str(render_root / f"{partition}_render_input_manifest.json"),
                ]
            command.extend([
                "--result-manifest", str(result), "--workers", str(workers), "--gpus", gpus,
            ])
            if resume:
                command.append("--resume")
            run(command)


def release_specs(root: Path, layout: Layout) -> list[PipelineSpec]:
    release = read_json(layout.source_release / "manifest.json")
    metadata = read_json(root / str(release["metadata_manifest"]))
    selected = {str(schema_value(record["source_schema_version"])) for record in metadata["records"]}
    branches = {GENERIC_SCHEMA: "generic", **{schema: family for family, schema in SPECIALIZED_FAMILIES.items()}}
    return [
        PipelineSpec(
            branches[schema],
            schema,
            root,
            (
                layout.sweep_render / "generic" / "bound"
                if schema == GENERIC_SCHEMA
                else layout.sweep_render / branches[schema]
            ),
        )
        for schema in sorted(selected)
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-id", required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--physics-workers", type=int, default=4)
    parser.add_argument("--render-workers", type=int, default=4)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--release-root", type=Path, default=Path("outputs/two_object"))
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    layout = generation_layout(root, args.work_id, args.release_root)
    inputs = layout.base_dataset.parent / "inputs"
    request = sampling_request(args.count, args.seed, root)
    request_path = inputs / "sampling_request.json"
    frozen_json(request_path, request)
    templates = specialized_templates(root, inputs)
    counts = request["family_base_counts"]
    matrix_path = inputs / "sampling_matrix.json"
    write_json_atomic(matrix_path, effective_matrix(read_json(root / TWO_OBJECT_MATRIX), request))

    generic_root = layout.base_dataset / "generic"
    run_once(
        [
            sys.executable,
            "-m",
            "tools.sampling.sample_two_object_coverage",
            "--released-base-manifest",
            str(root / RELEASED_BASE_MANIFEST),
            "--source-root",
            str(root / SOURCE_ROOT),
            "--source-manifest",
            str(root / SOURCE_MANIFEST),
            "--matrix",
            str(matrix_path),
            "--output-dir",
            str(generic_root),
            "--limit",
            str(counts["generic"]),
        ],
        completion=generic_root / "manifest.json",
        resume=args.resume,
    )
    specialized_root = layout.base_dataset / "specialized"
    run_once(
        [
            sys.executable,
            "-m",
            "tools.sampling.sample_two_object_specialized",
            "--billiards-template",
            str(templates["billiards"]),
            "--passive-pinball-template",
            str(templates["passive_pinball"]),
            "--marble-run-template",
            str(templates["marble_run"]),
            "--output-dir",
            str(specialized_root),
            "--seed",
            str(args.seed),
            "--sampling-config",
            str(request_path),
        ],
        completion=specialized_root / "manifest.json",
        resume=args.resume,
    )
    admitted = admit_two_object_groups(
        root=root,
        layout=layout,
        initial_generic_manifest=generic_root / "manifest.json",
        specialized_manifest=specialized_root / "manifest.json",
        physics_workers=args.physics_workers,
        camera_workers=args.render_workers,
        max_attempts=MAX_ADMISSION_ATTEMPTS,
        resume=args.resume,
    )
    if not (layout.source_release / "manifest.json").is_file():
        publish_source_release(
            root=root,
            base_manifest_path=admitted.base,
            sweep_metadata_manifest_path=admitted.sweep_metadata,
            sweep_physics_manifest_path=admitted.sweep_physics,
            output=layout.source_release,
            object_count=OBJECT_COUNT,
            target_object_indices=SWEEP_TARGET_OBJECT_INDICES,
            dataset_id="scenario_two_object",
        )
    run_once(
        [
            sys.executable,
            "-m",
            "tools.rendering.prepare_sweep_render_manifests",
            "--release-manifest",
            str(layout.source_release / "manifest.json"),
            "--staged-base-manifest",
            str(layout.base_manifest),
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
    result = publish_dataset(
        expected_object_count=2,
        release_project_root=root,
        release_manifest=layout.source_release / "manifest.json",
        release_root=layout.canonical_release,
        pipeline_specs=release_specs(root, layout),
        workers=args.render_workers,
        resume=args.resume,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
