#!/usr/bin/env python3
"""Publish the sweep samples of each base beside the base release."""

from __future__ import annotations

import concurrent.futures
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from tools.core.schema import schema_value
from tools.release.base_release_attribution import load_billiards_templates
from tools.core.sweep_values import (
    SWEEP_AXES,
    SWEEP_VARIANTS_PER_TARGET,
    sweep_target_indices,
)
from tools.release.base_release_schema import (
    SWEEP_SAMPLE_SCHEMA,
    materialize_sweep_sample,
    write_json,
)
from tools.release.base_release_view import (
    PipelineSpec,
    collect_sample_attribution,
    index_pipeline_specs,
    load_json,
    release_contract_fields,
    release_documents,
    render_sources,
    verify_sample_videos,
    write_pipeline_manifests,
    write_release_catalogs,
)


VIEW_SCHEMA = "scenario_sweep_release_view"
PIPELINE_SCHEMA = "scenario_sweep_pipeline_view"
GROUP_SCHEMA = "scenario_sweep_group_manifest"


def sweep_descriptor(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "target_object_id": str(record["target_object_id"]),
        "parameter": str(record["axis"]),
        "level_index": record["level_index"],
        "value": record["value"],
    }


def relative_path(path: Path, start: Path) -> str:
    return Path(os.path.relpath(path.resolve(), start.resolve())).as_posix()


def sweep_sort_key(record: dict[str, Any]) -> tuple[int, int]:
    return SWEEP_AXES.index(str(record["parameter"])), int(record["level_index"])


def load_base_groups(
    base_root: Path,
    release_parent: Path,
) -> dict[str, dict[str, Any]]:
    base_root = base_root.resolve()
    groups: dict[str, dict[str, Any]] = {}
    base_prefix = relative_path(base_root, release_parent)
    for family, binding in load_json(base_root / "manifest.json")["pipelines"].items():
        for record in load_json(base_root / str(binding["manifest"]))["records"]:
            scene_id = str(record["scene_id"])
            metadata = load_json(base_root / family / scene_id / "metadata.json")
            groups[str(metadata["group_id"])] = {
                "family": family,
                "scene_id": scene_id,
                "path": f"{base_prefix}/{family}/{scene_id}",
            }
    return groups


def materialize_record(
    *,
    work: Path,
    metadata_record: dict[str, Any],
    group_id: str,
    physics_by_id: dict[str, dict[str, Any]],
    specs: dict[str, PipelineSpec],
    billiards_templates: dict[str, dict[str, str]],
) -> dict[str, Any]:
    scene_id = str(metadata_record["scene_id"])
    spec = specs[str(schema_value(metadata_record["source_schema_version"]))]
    sample_path = work / spec.name / scene_id
    marker_path = work / ".completed" / spec.name / f"{scene_id}.json"
    if marker_path.is_file():
        return load_json(marker_path)
    if sample_path.exists() or sample_path.is_symlink():
        if sample_path.is_symlink() or not sample_path.is_dir():
            sample_path.unlink()
        else:
            shutil.rmtree(sample_path)
    sources = render_sources(spec, scene_id, physics_by_id[scene_id])
    compact, fixture_hash = materialize_sweep_sample(
        sweep=sweep_descriptor(metadata_record),
        target=sample_path,
        family=spec.name,
        group_id=group_id,
        source=sources["source_metadata"],
        source_metadata_sha256=sources["source_metadata_sha256"],
        resolved_scene=sources["resolved_scene"],
        render_record=sources["render_record"],
        trajectory_source_path=sources["trajectory"],
        video_source_path=sources["video"],
        release_root=work,
        source_project_root=spec.project_root,
        billiards_templates=billiards_templates,
        render_metadata=sources["render_metadata"],
    )
    marker = {
        "family": spec.name,
        "fixture_sha256": fixture_hash,
        "record": compact,
        "render_contract": sources["render_contract"],
    }
    write_json(marker_path, marker)
    return marker


def group_manifest(
    *,
    output_name: str,
    results: list[dict[str, Any]],
    base_groups: dict[str, dict[str, Any]],
    work: Path,
    object_count: int,
    target_object_indices: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    expected_targets = sweep_target_indices(object_count, target_object_indices)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        family = str(result["family"])
        compact = result["record"]
        scene_id = str(compact["scene_id"])
        metadata = load_json(work / family / scene_id / "metadata.json")
        descriptor = metadata["sweep"]
        object_ids = [
            str(record["object_id"])
            for record in metadata["physics"]["objects"]
        ]
        target_object_id = str(descriptor["target_object_id"])
        grouped[str(metadata["group_id"])].append(
            {
                "scene_id": scene_id,
                "path": f"{output_name}/{family}/{scene_id}",
                "target_object_id": target_object_id,
                "target_object_index": object_ids.index(target_object_id),
                "parameter": descriptor["parameter"],
                "level_index": descriptor["level_index"],
            }
        )
    records = []
    for group_id in sorted(base_groups):
        base = base_groups[group_id]
        base_record = {key: base[key] for key in ("scene_id", "path")}
        by_target: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for sweep in grouped[group_id]:
            by_target[int(sweep.pop("target_object_index"))].append(sweep)
        target_records = []
        for target_index in expected_targets:
            target_sweeps = sorted(by_target[target_index], key=sweep_sort_key)
            target_object_id = target_sweeps[0]["target_object_id"]
            for record in target_sweeps:
                record.pop("target_object_id")
            target_records.append(
                {
                    "target_object_id": target_object_id,
                    "target_object_index": target_index,
                    "sweeps": target_sweeps,
                }
            )
        records.append(
            {
                "group_id": group_id,
                "family": base["family"],
                "base": base_record,
                "targets": target_records,
            }
        )
    sweep_count = sum(
        sum(len(target["sweeps"]) for target in record["targets"])
        for record in records
    )
    return {
        "schema_version": GROUP_SCHEMA,
        "path_base": "release_parent",
        "group_count": len(records),
        "sweep_count": sweep_count,
        "records": records,
    }


def build_view(
    *,
    release_project_root: Path,
    release_manifest: Path,
    base_root: Path,
    output: Path,
    pipeline_specs: Iterable[PipelineSpec],
    workers: int,
    resume: bool,
    expected_object_count: int,
) -> dict[str, Any]:
    base_root = base_root.resolve()
    output = output.resolve()
    work = output.with_name(f".{output.name}.building")
    if work.exists() and not resume:
        raise FileExistsError(f"sweep staging already exists: {work}")
    specs = index_pipeline_specs(pipeline_specs)
    release, base, metadata, physics = release_documents(
        release_project_root, release_manifest
    )
    sweep_records = [
        record for record in metadata["records"] if record.get("kind") == "sweep"
    ]
    base_by_source = {str(record["metadata_path"]): record for record in base["records"]}
    base_groups = load_base_groups(base_root, output.parent)
    targets = sweep_target_indices(expected_object_count, release.get("sweep_target_object_indices"))
    group_by_scene = {
        str(record["scene_id"]): str(base_by_source[str(record["parent"])]["scene_id"])
        for record in sweep_records
    }
    physics_by_id = {str(record["scene_id"]): record for record in physics["records"]}

    output.parent.mkdir(parents=True, exist_ok=True)
    for directory in ("assets", "fixtures", "fixture_assets", ".completed"):
        (work / directory).mkdir(parents=True, exist_ok=True)
    for spec in specs.values():
        (work / spec.name).mkdir(exist_ok=True)
        (work / ".completed" / spec.name).mkdir(exist_ok=True)
    billiards_templates = (
        load_billiards_templates(PROJECT_ROOT)
        if any(spec.name == "billiards" for spec in specs.values())
        else {}
    )
    ordered = sorted(sweep_records, key=lambda record: str(record["scene_id"]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                materialize_record,
                work=work,
                metadata_record=record,
                group_id=group_by_scene[str(record["scene_id"])],
                physics_by_id=physics_by_id,
                specs=specs,
                billiards_templates=billiards_templates,
            )
            for record in ordered
        ]
        results = [future.result() for future in futures]

    render_contract = results[0]["render_contract"]
    fixture_usage = Counter(str(result["fixture_sha256"]) for result in results)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    used_asset_ids: set[str] = set()
    used_hdri: set[str] = set()
    for result in results:
        family = str(result["family"])
        compact = result["record"]
        grouped[family].append(compact)
        collect_sample_attribution(
            load_json(work / family / str(compact["scene_id"]) / "metadata.json"),
            used_asset_ids,
            used_hdri,
        )

    pipeline_bindings = write_pipeline_manifests(
        work=work,
        specs=specs,
        grouped=grouped,
        pipeline_schema=PIPELINE_SCHEMA,
        sample_schema=SWEEP_SAMPLE_SCHEMA,
    )
    catalogs = write_release_catalogs(
        work=work,
        fixture_usage=fixture_usage,
        used_asset_ids=used_asset_ids,
        used_hdri=used_hdri,
    )
    groups = group_manifest(
        output_name=output.name,
        results=results,
        base_groups=base_groups,
        work=work,
        object_count=expected_object_count,
        target_object_indices=targets,
    )
    write_json(work / "group_manifest.json", groups)
    manifest = {
        "schema_version": VIEW_SCHEMA,
        "dataset_id": str(release["dataset_id"]),
        "sample_kind": "sweep",
        "sample_count": int(release["derived_count"]),
        "group_count": len(base_groups),
        **release_contract_fields(
            render_contract=render_contract,
            sample_schema=SWEEP_SAMPLE_SCHEMA,
        ),
        "base_release": {
            "manifest": f"{relative_path(base_root, output.parent)}/manifest.json",
        },
        "group_index": {
            "schema_version": GROUP_SCHEMA,
            "manifest": "group_manifest.json",
            "group_count": len(base_groups),
        },
        **catalogs,
        "pipelines": pipeline_bindings,
    }
    write_json(work / "manifest.json", manifest)
    group_description = (
        f"each base and its {SWEEP_VARIANTS_PER_TARGET} one-factor variants"
        if expected_object_count == 1
        else (
            f"each base and each of its {len(targets)} selected target objects' "
            f"{SWEEP_VARIANTS_PER_TARGET} one-factor variants"
        )
    )
    (work / "README.txt").write_text(
        "Canonical SCENARIO-Data derived sweep release.\n"
        "metadata.json is the sample authority; group_manifest.json indexes "
        f"{group_description}.\n"
        "The release excludes base samples and generation-only frames, logs, and source metadata copies.\n",
        encoding="utf-8",
    )
    sample_count = verify_sample_videos(work, manifest)
    shutil.rmtree(work / ".completed")
    work.replace(output)
    return {"view": str(output), "sample_count": sample_count}
