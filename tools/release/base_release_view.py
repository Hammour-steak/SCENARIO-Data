#!/usr/bin/env python3
"""Publish the base samples and the helpers shared with the sweep release."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from tools.core.hashing import sha256_file as sha256
from tools.core.json_io import read_json as load_json
from tools.core.paths import resolve_project_path as project_path
from tools.core.schema import schema_value

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from tools.release.base_release_attribution import (
    build_attribution,
    collect_asset_ids,
    load_billiards_templates,
)
from tools.release.base_release_schema import (
    BASE_SAMPLE_SCHEMA,
    FIXTURE_SCHEMA,
    SAMPLE_LAYOUT_CONTRACT,
    TRAJECTORY_SCHEMA,
    materialize_base_sample,
    write_json,
)
from tools.release.layout import dataset_directory_name
from tools.rendering.video_encoding import require_video_contract


VIEW_SCHEMA = "scenario_base_release_view"
PIPELINE_SCHEMA = "scenario_base_pipeline_view"
FIXTURE_CATALOG_SCHEMA = "scenario_static_fixture_catalog"
VIDEO_ENCODING_FIELDS = (
    "codec",
    "constant_rate_factor",
    "container",
    "fps",
    "gop_size_frames",
    "preset",
    "profile_version",
)


COORDINATE_CONTRACT = {
    "units": {
        "length": "meter",
        "time": "second",
        "angle_default": "radian",
        "explicit_field_suffix_overrides_default": True,
    },
    "world_frame": {"handedness": "right_handed", "up_axis": "+Z"},
    "camera_pose": {
        "method": "look_at",
        "world_up": [0.0, 0.0, 1.0],
    },
    "camera_frame": {
        "right_axis": "+X",
        "up_axis": "+Y",
        "view_axis": "-Z",
    },
    "image": {
        "origin": "top_left",
        "horizontal_axis": "right",
        "vertical_axis": "down",
        "pixel_center": "integer_plus_half",
    },
}

CAMERA_PROJECTION_CONTRACT = {
    "model": "perspective_pinhole",
    "focal_length_source": "metadata.visual.camera.focal_length_mm",
    "sensor_width_source": "metadata.visual.camera.sensor_width_mm",
    "blender_sensor_fit": "AUTO",
    "effective_sensor_fit": "HORIZONTAL",
    "principal_point": "image_center",
    "camera_shift_xy": [0.0, 0.0],
    "pixel_aspect_xy": [1.0, 1.0],
}

TEMPORAL_CONTRACT = {
    "interval": "closed_[0,duration_s]",
    "frame_count_rule": "round(duration_s*output_fps)+1",
    "trajectory_time_rule": "time_s[k]=k/output_fps",
    "trajectory_video_alignment": "trajectory_index_k_equals_zero_based_video_frame_k",
}

TRAJECTORY_CONTRACT = {
    "frame_axis": 0,
    "object_axis": 1,
    "object_axis_ids": "trajectory.npz:object_ids",
    "object_metadata_binding": "metadata.physics.objects[].object_id",
    "reference_frame": "world",
    "float_dtype": "float64",
    "contact_count_dtype": "int32",
    "contact_count": "adapter_normalized_total_contact_points_involving_the_object",
    "quaternion": {
        "component_order": "wxyz",
        "equivalence": "q_and_neg_q_represent_the_same_rotation",
        "stored_sign": "frame_zero_matches_canonical_initial_sign_then_adjacent_dot_nonnegative",
    },
}

TEXT_CONTRACT = {
    "language": "en",
    "caption": "metadata.text.caption",
    "object_mentions": "metadata.text.object_mentions",
    "mention_identity": "object_id",
    "span_field": "char_span",
    "span_indexing": "zero_based_unicode_code_point_offsets",
    "span_interval": "half_open_[start,end)",
    "surface_text_rule": "caption[char_span[0]:char_span[1]]",
    "internal_asset_ids_in_caption": "forbidden",
    "valid_object_mention_coverage": "at_least_one_mention_per_object_valid_true_object",
    "mention_surface_label_binding": (
        "caption[char_span[0]:char_span[1]]_equals_the_plus_"
        "metadata.semantics.objects[object_id].semantic_label"
    ),
}

COLLISION_PROXY_CONTRACT = {
    "tag_field": "type",
    "sphere": {"radius_m": "radius"},
    "cuboid": {"size_m": "full_edge_lengths_xyz"},
    "cylinder": {
        "size_m": "diameter_x_diameter_y_height",
        "radius_rule": "max(size_m[0],size_m[1])/2",
    },
    "compound": {
        "colliders": "ordered_local_colliders",
        "collider_tag_field": "shape",
        "size_m": "full_local_dimensions_xyz",
        "box_size_m": "full_edge_lengths_xyz",
        "sphere_size_m": "repeated_diameter_xyz",
        "cylinder_size_m": "diameter_x_diameter_y_height",
        "position_m": "object_local_translation",
        "rotation_euler_degrees": {
            "input_order": "xyz",
            "active_rotation_matrix": "Rz@Ry@Rx",
        },
    },
    "inertia_diagonal_kg_m2": {
        "frame": "object_body_frame",
        "center_of_mass": "object_body_origin",
    },
}

OBJECT_VISUAL_CONTRACT = {
    "path": "metadata.physics.objects[].visual",
    "optional": True,
    "appearance_source_union": {
        "embedded_asset": "metadata.physics.objects[].asset_id",
        "explicit_base_color": "metadata.physics.objects[].visual.base_color_srgb_rgba",
        "fixture_material_template": "metadata.physics.objects[].visual.material_template",
    },
    "base_color_field": "base_color_srgb_rgba",
    "material_template_fields": ["source_fixture_asset_id", "source_object_name"],
    "one_effective_source_required": True,
    "top_level_dynamic_object_material": "forbidden",
}

OBJECT_DYNAMICS_CONTRACT = {
    "contact_processing_threshold": "metadata.physics.objects[].material.contact_processing_threshold_m",
    "ccd_swept_sphere_radius": "metadata.physics.objects[].ccd_swept_sphere_radius_m",
    "ccd_optional": True,
    "generic_rigid_ccd_rule": "0.22*min(source_generation_metadata.simulation.objects[].geometry.size_m)",
}

FIXTURE_BINDING_CONTRACT = {
    "content_hash": "metadata.physics.fixture.sha256",
    "path_template": "fixtures/{sha256}.json",
    "catalog_path_in_sample_metadata": "forbidden",
}

OBJECT_SEMANTICS_CONTRACT = {
    "path": "metadata.semantics.objects[]",
    "canonical_key": "object_id",
    "required_fields": ["object_id", "semantic_label"],
    "coverage": "exactly_one_semantic_record_per_metadata.physics.objects[]_object_id",
    "order": "same_as_metadata.physics.objects[]",
    "family_specific_annotations": "optional_fields_on_the_corresponding_semantic_object",
    "physics_object_semantic_label": "forbidden",
}

OBJECT_IDENTITY_CONTRACT = {
    "canonical_key": "object_id",
    "array_position": "not_a_cross_modal_identity",
    "numeric_instance_ids": "not_used",
    "trajectory_binding": "trajectory.npz:object_ids",
    "semantics_binding": "metadata.semantics.objects[].object_id",
    "text_binding": "metadata.text.object_mentions[].object_id_and_char_span",
    "validity_binding": "metadata.physics.objects[].object_valid",
    "validity_semantics": "true_means_the_object_slot_is_present_and_all_cross_modal_bindings_are_defined",
    "dataset_object_axis": "variable_length_O_of_present_objects",
    "dataset_object_count": "1_to_3",
    "release_object_valid_policy": "every_listed_object_is_true",
    "training_object_axis": "fixed_length_3_created_by_downstream_compiler",
    "training_padding_policy": "missing_slots_have_object_valid_false",
}


def expected_video_frame_count(time: Mapping[str, Any]) -> int:
    return int(round(float(time["duration_s"]) * int(time["output_fps"]))) + 1


def verify_sample_videos(output: Path, manifest: Mapping[str, Any]) -> int:
    """Decode every published video and check its size, frame count and timestamps."""

    resolution = manifest["render_contract"]["resolution"]
    count = 0
    for family, binding in manifest["pipelines"].items():
        for record in load_json(output / str(binding["manifest"]))["records"]:
            sample = output / family / str(record["scene_id"])
            time = load_json(sample / "metadata.json")["physics"]["time"]
            require_video_contract(
                sample / "video.mp4",
                expected_video_frame_count(time),
                resolution=resolution,
                fps=int(time["output_fps"]),
            )
            count += 1
    return count


@dataclass(frozen=True)
class PipelineSpec:
    name: str
    source_schema_version: str
    project_root: Path
    render_root: Path


def write_pipeline_manifests(
    *,
    work: Path,
    specs: Mapping[str, PipelineSpec],
    grouped: Mapping[str, list[dict[str, Any]]],
    pipeline_schema: str,
    sample_schema: str,
) -> dict[str, dict[str, str]]:
    bindings: dict[str, dict[str, str]] = {}
    for spec in sorted(specs.values(), key=lambda value: value.name):
        records = sorted(grouped[spec.name], key=lambda record: record["scene_id"])
        path = work / spec.name / "manifest.json"
        write_json(
            path,
            {
                "schema_version": pipeline_schema,
                "pipeline": spec.name,
                "source_schema_version": spec.source_schema_version,
                "sample_schema_version": sample_schema,
                "sample_count": len(records),
                "records": records,
            },
        )
        bindings[spec.name] = {"manifest": f"{spec.name}/manifest.json"}
    return bindings


def collect_sample_attribution(
    metadata: Mapping[str, Any],
    used_asset_ids: set[str],
    used_hdri: set[str],
) -> None:
    collect_asset_ids(metadata, used_asset_ids)
    environment = metadata.get("visual", {}).get("environment")
    if isinstance(environment, dict):
        used_hdri.add(str(environment["name"]))


def write_release_catalogs(
    *,
    work: Path,
    fixture_usage: Mapping[str, int],
    used_asset_ids: set[str],
    used_hdri: set[str],
) -> dict[str, dict[str, Any]]:
    fixture_records = [
        {"sha256": digest, "usage_count": count}
        for digest, count in sorted(fixture_usage.items())
    ]
    fixture_path = work / "fixtures" / "manifest.json"
    write_json(
        fixture_path,
        {
            "schema_version": FIXTURE_CATALOG_SCHEMA,
            "entry_count": len(fixture_records),
            "records": fixture_records,
        },
    )
    for path in (work / "fixtures").glob("*.json"):
        if path != fixture_path:
            collect_asset_ids(load_json(path), used_asset_ids)
    attribution = build_attribution(PROJECT_ROOT, used_asset_ids, used_hdri)
    attribution_path = work / "assets" / "attribution_manifest.json"
    write_json(attribution_path, attribution)
    return {
        "fixture_catalog": {
            "schema_version": FIXTURE_CATALOG_SCHEMA,
            "manifest": "fixtures/manifest.json",
            "entry_count": len(fixture_records),
        },
        "asset_attribution": {
            "manifest": "assets/attribution_manifest.json",
            "record_count": int(attribution["record_count"]),
        },
    }


def release_contract_fields(
    *, render_contract: Mapping[str, Any], sample_schema: str
) -> dict[str, Any]:
    return {
        "storage_mode": (
            "materialized_compact_portable_release_with_content_addressed_fixtures"
        ),
        "render_contract": dict(render_contract),
        "coordinate_contract": COORDINATE_CONTRACT,
        "camera_projection_contract": CAMERA_PROJECTION_CONTRACT,
        "temporal_contract": TEMPORAL_CONTRACT,
        "trajectory_contract": TRAJECTORY_CONTRACT,
        "sample_layout_contract": SAMPLE_LAYOUT_CONTRACT,
        "text_contract": TEXT_CONTRACT,
        "collision_proxy_contract": COLLISION_PROXY_CONTRACT,
        "object_visual_contract": OBJECT_VISUAL_CONTRACT,
        "object_dynamics_contract": OBJECT_DYNAMICS_CONTRACT,
        "fixture_binding_contract": FIXTURE_BINDING_CONTRACT,
        "object_identity_contract": OBJECT_IDENTITY_CONTRACT,
        "object_semantics_contract": OBJECT_SEMANTICS_CONTRACT,
        "sample_schema_version": sample_schema,
        "trajectory_schema_version": TRAJECTORY_SCHEMA,
        "fixture_schema_version": FIXTURE_SCHEMA,
    }


def release_documents(
    release_project_root: Path,
    release_manifest: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    root = release_project_root.resolve()
    release = load_json(project_path(root, release_manifest))
    return (
        release,
        load_json(project_path(root, str(release["base_manifest"]))),
        load_json(project_path(root, str(release["metadata_manifest"]))),
        load_json(project_path(root, str(release["physics_manifest"]))),
    )


def index_pipeline_specs(
    specs: Iterable[PipelineSpec],
) -> dict[str, PipelineSpec]:
    by_schema: dict[str, PipelineSpec] = {}
    for raw in specs:
        spec = PipelineSpec(
            name=raw.name,
            source_schema_version=str(schema_value(raw.source_schema_version)),
            project_root=raw.project_root.resolve(),
            render_root=(
                raw.render_root.resolve()
                if raw.render_root.is_absolute()
                else (raw.project_root / raw.render_root).resolve()
            ),
        )
        by_schema[spec.source_schema_version] = spec
    return by_schema


def render_sources(
    spec: PipelineSpec,
    scene_id: str,
    physics_record: dict[str, Any],
) -> dict[str, Any]:
    def project_file(value: Any) -> Path:
        return project_path(spec.project_root, str(value))

    render_record = load_json(
        spec.render_root / "frames" / scene_id / "render_record.json"
    )
    # Only the camera is read from the render metadata, so load it only for
    # render records that do not store their camera.
    render_metadata = (
        None
        if render_record.get("camera")
        else load_json(project_file(render_record["metadata_path"]))
    )
    source_path = project_file(physics_record["metadata_path"])
    source_metadata = load_json(source_path)
    render_config = source_metadata.get("render_request") or source_metadata.get(
        "render"
    )
    video_encoding = render_record["video_encoding"]
    render_contract = {
        "engine": render_record.get("render_engine") or render_config.get("engine"),
        "resolution": [int(value) for value in render_config["resolution"]],
        "video_encoding": {
            key: video_encoding[key] for key in VIDEO_ENCODING_FIELDS
        },
    }
    return {
        "source_metadata": source_metadata,
        "source_metadata_sha256": sha256(source_path),
        "trajectory": project_file(physics_record["trajectory_path"]),
        "resolved_scene": load_json(project_file(physics_record["resolved_scene_path"])),
        "render_record": render_record,
        "render_metadata": render_metadata,
        "video": project_file(render_record["video_path"]),
        "render_contract": render_contract,
    }


def build_view(
    *,
    release_project_root: Path,
    release_manifest: Path,
    output: Path,
    pipeline_specs: Iterable[PipelineSpec],
    expected_object_count: int,
) -> dict[str, Any]:
    output = output.resolve()
    dataset_name = dataset_directory_name(expected_object_count)
    specs = index_pipeline_specs(pipeline_specs)
    release, base, metadata, physics = release_documents(
        release_project_root, release_manifest
    )
    base_records = [
        record for record in metadata["records"] if record.get("kind") == "base"
    ]
    base_by_source = {str(record["metadata_path"]): record for record in base["records"]}
    physics_by_id = {str(record["scene_id"]): record for record in physics["records"]}

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{dataset_name}.", dir=output.parent.parent
    ) as temporary:
        work = Path(temporary) / dataset_name / output.name
        work.mkdir(parents=True)
        (work / "assets").mkdir()
        (work / "fixtures").mkdir()
        (work / "fixture_assets").mkdir()
        grouped: dict[str, list[dict[str, Any]]] = {
            spec.name: [] for spec in specs.values()
        }
        fixture_usage: dict[str, int] = {}
        used_asset_ids: set[str] = set()
        used_hdri: set[str] = set()
        billiards_templates = (
            load_billiards_templates(PROJECT_ROOT)
            if any(spec.name == "billiards" for spec in specs.values())
            else {}
        )
        render_contract: dict[str, Any] | None = None
        for metadata_record in sorted(base_records, key=lambda item: item["scene_id"]):
            scene_id = str(metadata_record["scene_id"])
            group_id = str(base_by_source[str(metadata_record["parent"])]["scene_id"])
            spec = specs[str(schema_value(metadata_record["source_schema_version"]))]
            sources = render_sources(spec, scene_id, physics_by_id[scene_id])
            if render_contract is None:
                render_contract = sources["render_contract"]
            compact, fixture_hash = materialize_base_sample(
                target=work / spec.name / scene_id,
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
            grouped[spec.name].append(compact)
            fixture_usage[fixture_hash] = fixture_usage.get(fixture_hash, 0) + 1
            collect_sample_attribution(
                load_json(work / spec.name / scene_id / "metadata.json"),
                used_asset_ids,
                used_hdri,
            )

        pipeline_bindings = write_pipeline_manifests(
            work=work,
            specs=specs,
            grouped=grouped,
            pipeline_schema=PIPELINE_SCHEMA,
            sample_schema=BASE_SAMPLE_SCHEMA,
        )
        catalogs = write_release_catalogs(
            work=work,
            fixture_usage=fixture_usage,
            used_asset_ids=used_asset_ids,
            used_hdri=used_hdri,
        )

        manifest = {
            "schema_version": VIEW_SCHEMA,
            "dataset_id": str(release["dataset_id"]),
            "sample_count": int(release["base_count"]),
            **release_contract_fields(
                render_contract=render_contract,
                sample_schema=BASE_SAMPLE_SCHEMA,
            ),
            **catalogs,
            "pipelines": pipeline_bindings,
        }
        write_json(work / "manifest.json", manifest)
        (work / "README.txt").write_text(
            "Canonical SCENARIO-Data base release.\n"
            "metadata.json is the sample authority; object_id is the only cross-modal identity.\n"
            "physics.objects[] stores physical and appearance state; semantics.objects[] stores object labels and annotations.\n"
            "Both object arrays bind by object_id and use the same present-object order.\n"
            "The release stores variable-length O=1..3 present objects; fixed three-slot padding belongs to downstream training compilation.\n"
            "Every listed release object has object_valid=true; downstream padding slots use false.\n"
            "All families share one sample layout and one sample schema.\n"
            "Sample lineage retains the generation metadata hash.\n"
            "trajectory.npz uses [frame, object, ...] arrays with sign-continuous wxyz quaternions.\n"
            "fixtures/ contains content-addressed static collision context.\n"
            "assets/attribution_manifest.json records asset sources and licenses.\n",
            encoding="utf-8",
        )
        sample_count = verify_sample_videos(work, manifest)
        work.replace(output)
    return {"view": str(output), "sample_count": sample_count}
