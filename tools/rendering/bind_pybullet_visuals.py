#!/usr/bin/env python3
"""Bind the camera, lighting and render paths of each simulated scene."""

from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from tools.core.json_io import read_json as load_json
from tools.core.json_io import write_json_atomic as write_json
from tools.dataset_contract.object_identity_contract import attach_object_identity
from tools.dataset_contract.trajectory_contract import object_trajectory_view
from tools.rendering.camera_solver import solve_camera


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ACTIVE_RULES_PATH = PROJECT_ROOT / "configs/one_object_sampling_rules.json"
_MAXIMUM_BINDING_ERROR_CHARACTERS = 2400


def shadow_readable_lighting(metadata: dict[str, Any]) -> dict[str, Any]:
    objects = metadata["simulation"]["objects"]
    object_sizes = [
        np.asarray(obj["geometry"]["size_m"], dtype=np.float64)
        for obj in objects
    ]
    footprint_m = max(float(max(size[0], size[1])) for size in object_sizes)
    thickness_m = min(float(min(size)) for size in object_sizes)
    key_size_m = float(np.clip(4.5 * footprint_m, 0.95, 1.60))
    key_energy_w = min(460.0, 160.0 * key_size_m**2)
    fill_energy_w = min(55.0, 0.18 * key_energy_w)
    contact_shadow_bias_m = float(np.clip(0.05 * thickness_m, 0.0005, 0.004))
    contact_shadow_distance_m = float(np.clip(2.0 * footprint_m, 0.20, 0.60))
    return {
        "key_size_m": round(key_size_m, 6),
        "key_energy_w": round(key_energy_w, 6),
        "fill_energy_w": round(fill_energy_w, 6),
        "contact_shadow_bias_m": round(contact_shadow_bias_m, 6),
        "contact_shadow_distance_m": round(contact_shadow_distance_m, 6),
        "contact_shadow_thickness": 0.05,
    }


def frozen_environment_binding(
    metadata: dict[str, Any], camera: dict[str, Any]
) -> dict[str, Any]:
    """Place the key and fill lights around the scene seen by the camera."""

    binding = metadata["environment_binding"]
    scene_anchor = np.asarray(
        camera.get("diagnostics", {}).get("motion_target_m", camera["target_m"]),
        dtype=np.float64,
    )
    camera_position = np.asarray(camera["position_m"], dtype=np.float64)
    outward = camera_position[:2] - scene_anchor[:2]
    outward /= np.linalg.norm(outward)
    lateral = np.asarray([-outward[1], outward[0]])
    key_xy = scene_anchor[:2] + outward * 1.10 + lateral * 1.35
    fill_xy = scene_anchor[:2] + outward * 0.65 - lateral * 1.25
    lighting = shadow_readable_lighting(metadata)
    return {
        "static_background_objects": copy.deepcopy(binding["visual_objects"]),
        "key_light": {
            "type": "AREA",
            "position_m": [
                float(key_xy[0]),
                float(key_xy[1]),
                float(scene_anchor[2] + 2.5),
            ],
            "target_m": [float(value) for value in scene_anchor],
            "energy_w": lighting["key_energy_w"],
            "size_m": lighting["key_size_m"],
            "cast_shadow": True,
            "contact_shadow": True,
            "contact_shadow_bias_m": lighting["contact_shadow_bias_m"],
            "contact_shadow_distance_m": lighting["contact_shadow_distance_m"],
            "contact_shadow_thickness": lighting["contact_shadow_thickness"],
        },
        "fill_light": {
            "type": "AREA",
            "position_m": [
                float(fill_xy[0]),
                float(fill_xy[1]),
                float(scene_anchor[2] + 1.65),
            ],
            "target_m": [float(value) for value in scene_anchor],
            "energy_w": lighting["fill_energy_w"],
            "size_m": 3.0,
            "cast_shadow": False,
            "contact_shadow": False,
        },
    }


def resolve_render_request(
    metadata: dict[str, Any],
    resolution: tuple[int, int] | None,
    samples: int | None,
) -> tuple[tuple[int, int], int]:
    render_request = metadata["render_request"]
    resolved_resolution = (
        resolution
        if resolution is not None
        else tuple(int(value) for value in render_request["resolution"])
    )
    resolved_samples = int(
        samples if samples is not None else render_request["samples"]
    )
    return (int(resolved_resolution[0]), int(resolved_resolution[1])), resolved_samples


def bind_scene(
    root: Path,
    metadata_path: Path,
    simulation_record_path: Path,
    trajectory_path: Path,
    output_root: Path,
    rules: dict[str, Any],
    resolution: tuple[int, int] | None,
    samples: int | None,
) -> dict[str, Any]:
    metadata = load_json(metadata_path)
    resolution, samples = resolve_render_request(metadata, resolution, samples)
    scene_id = str(metadata["scene_id"])
    audit_path = Path(load_json(simulation_record_path)["audit_path"])
    with np.load(trajectory_path) as source:
        trajectory = {key: source[key] for key in source.files}
    trajectory = object_trajectory_view(metadata, trajectory)
    camera = solve_camera(metadata, trajectory, rules, root=root)
    environment = frozen_environment_binding(metadata, camera)
    support_static_objects = copy.deepcopy(
        metadata["simulation"]["support"]["colliders"]
    )
    support_visual = metadata["appearance"].get(
        "support_visual",
        {
            "id": "procedural_support_proxy",
            "visual_type": "procedural_proxy",
        },
    )
    support = metadata["simulation"]["support"]
    scene_composition = metadata["appearance"]["scene_visual"].get(
        "composition"
    )
    integrated_ground = (
        isinstance(scene_composition, dict)
        and str(scene_composition.get("composition_mode")) == "integrated_ground"
    )
    if integrated_ground:
        scene_class = str(support["scene_class"])
        hidden_roles = (
            {"primary_support", "environment_floor"}
            if scene_class == "ground_flat"
            else {"environment_floor"}
        )
        for record in support_static_objects:
            if str(record["role"]) in hidden_roles:
                record["visible"] = False
    visual_geometry = support.get("visual_geometry")
    if (
        str(support_visual["visual_type"]) == "procedural_proxy"
        and isinstance(visual_geometry, dict)
        and str(visual_geometry.get("primitive")) == "solid_wedge"
    ):
        for record in support_static_objects:
            if bool(record.get("render_replaced_by_solid_wedge", False)):
                record["visible"] = False
        support_static_objects.append(
            {
                "id": "solid_ramp_wedge",
                "primitive": "solid_wedge",
                "role": "render_only_support",
                "material_role": "support_surface",
                "structure_material_role": "support_structure",
                "size_xy_m": [
                    float(value) for value in visual_geometry["size_xy_m"]
                ],
                "base_z_m": float(visual_geometry["base_z_m"]),
                "high_top_z_m": float(visual_geometry["high_top_z_m"]),
                "slope_axis": str(visual_geometry["slope_axis"]),
                "visible": True,
                "collision_enabled": False,
            }
        )
    if str(support_visual["visual_type"]) == "mesh_support":
        binding = support["exact_static_binding"]
        for record in support_static_objects:
            if str(record["role"]) in {
                "primary_support",
                "support_structure",
            }:
                record["visible"] = False
        support_static_objects.append(
            {
                "id": "support_visual_mesh",
                "primitive": "exact_support_visual",
                "role": "authoritative_support_visual",
                "material_role": "support_surface",
                "binding": copy.deepcopy(binding),
                "material_policy": str(support_visual["material_policy"]),
                "requires_image_texture": bool(
                    support_visual["requires_image_texture"]
                ),
                "license": str(support_visual["license"]),
                "visible": True,
                "collision_enabled": False,
                "occludes_camera": False,
            }
        )
    frame_count = int(metadata["simulation"]["time"]["frame_count"])
    inspection_frames = sorted({1, max(1, (frame_count + 1) // 2), frame_count})
    is_three = len(metadata['simulation']['objects']) == 3
    if is_three:
        from tools.rendering.three_object_visuals import event_inspection_frames
        inspection_frames = event_inspection_frames(load_json(audit_path)['adapter_audit']['contact_events'],
                                                    metadata['simulation']['time'])
    bound = copy.deepcopy(metadata)
    attach_object_identity(
        bound,
        trajectory_path=str(trajectory_path.relative_to(root)),
        mask_path=str((output_root / "masks" / scene_id).relative_to(root)),
    )
    bound["schema_version"] = "scenario_pybullet_rigid_bound_metadata"
    bound["trajectory"] = {"path": str(trajectory_path.relative_to(root))}
    bound["visualization"] = {
        "camera": camera,
        "materials": metadata["appearance"]["materials"],
        "hdri": metadata["appearance"]["hdri"],
        "static_objects": support_static_objects,
        "environment": environment,
        "render": {
            "engine": "BLENDER_EEVEE",
            "resolution_x": int(resolution[0]),
            "resolution_y": int(resolution[1]),
            "resolution_percentage": 100,
            "samples": int(samples),
            "fps": int(metadata["simulation"]["time"]["output_fps"]),
            "frame_start": 1,
            "frame_end": frame_count,
            "video_path": str((output_root / "videos" / f"{scene_id}.mp4").relative_to(root)),
            "inspection_frame_dir": str((output_root / "frames" / scene_id).relative_to(root)),
            "instance_mask_dir": str((output_root / "masks" / scene_id).relative_to(root)),
            "inspection_frames": inspection_frames,
            "color_management": {
                "view_transform": "Filmic",
                "look": "Medium High Contrast",
                "exposure": 0.0,
                "gamma": 1.0,
            },
        },
    }
    output_path = output_root / "metadata" / f"{scene_id}.json"
    write_json(output_path, bound)
    return {
        "scene_id": scene_id,
        "metadata_path": str(output_path.relative_to(root)),
        "trajectory_path": str(trajectory_path.relative_to(root)),
    }


def bind_scene_outcome(
    scene_id: str, *job: Any
) -> dict[str, Any]:
    """Run one binding job without discarding other jobs after a failure."""

    try:
        return {"ok": True, "sample": bind_scene(*job)}
    except Exception as error:
        message = " ".join(str(error).split())
        if len(message) > _MAXIMUM_BINDING_ERROR_CHARACTERS:
            message = (
                message[: _MAXIMUM_BINDING_ERROR_CHARACTERS - 3] + "..."
            )
        return {
            "ok": False,
            "scene_id": str(scene_id),
            "error_type": type(error).__name__,
            "error": message,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def manifest_rules_path(root: Path, manifest: dict[str, Any]) -> Path:
    declared = manifest.get("rules_path")
    path = root / str(declared) if declared else ACTIVE_RULES_PATH
    return path.resolve()


def binding_samples(
    root: Path, manifest: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Resolve a sampled manifest or a simulation manifest into binding jobs."""

    samples = manifest.get("samples")
    if isinstance(samples, list):
        return manifest, list(samples)
    source_value = Path(str(manifest.get("source_manifest", "")))
    source_path = source_value if source_value.is_absolute() else root / source_value
    source = load_json(source_path.resolve())
    records_by_id = {str(record["scene_id"]): record for record in manifest["records"]}
    result = []
    for sample in source["samples"]:
        scene_id = str(sample["scene_id"])
        record = records_by_id[scene_id]
        record_metadata = Path(str(record["metadata_path"])).resolve()
        trajectory_path = Path(str(record["trajectory_path"])).resolve()
        result.append(
            {
                **sample,
                "metadata_path": str(record_metadata),
                "simulation_record_path": str(
                    trajectory_path.with_name("simulation_record.json")
                ),
                "trajectory_path": str(trajectory_path),
            }
        )
    return source, result


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    manifest = load_json(args.manifest.resolve())
    source_manifest, samples = binding_samples(root, manifest)
    rules_path = manifest_rules_path(root, source_manifest)
    rules = load_json(rules_path)
    output_root = args.output_root.resolve()

    def sample_path(sample: dict[str, Any], key: str, fallback: Path) -> Path:
        value = sample.get(key)
        if value is None:
            return fallback
        path = Path(str(value))
        return path if path.is_absolute() else root / path

    jobs = [
        (
            root,
            (metadata_path := root / str(sample["metadata_path"])),
            sample_path(
                sample,
                "simulation_record_path",
                metadata_path.parent / "physics" / "simulation_record.json",
            ),
            sample_path(
                sample,
                "trajectory_path",
                metadata_path.parent / "physics" / "trajectory.npz",
            ),
            output_root,
            rules,
            None,
            None,
        )
        for sample in samples
    ]
    if args.workers < 1:
        raise ValueError("workers must be positive")
    scene_ids = [str(sample["scene_id"]) for sample in samples]
    if args.workers == 1:
        outcomes = [
            bind_scene_outcome(scene_id, *job)
            for scene_id, job in zip(scene_ids, jobs, strict=True)
        ]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            outcomes = list(
                executor.map(bind_scene_outcome, scene_ids, *zip(*jobs))
            )
    records = [outcome["sample"] for outcome in outcomes if outcome["ok"]]
    failures = [outcome for outcome in outcomes if not outcome["ok"]]
    if failures:
        failure_manifest = {
            "schema_version": "scenario_pybullet_binding_failure_manifest",
            "source_manifest": str(args.manifest.resolve()),
            "output_root": str(output_root),
            "sample_count": len(outcomes),
            "succeeded_count": len(records),
            "failed_count": len(failures),
            "succeeded_samples": records,
            "failures": failures,
        }
        failure_path = output_root / "failure_manifest.json"
        write_json(failure_path, failure_manifest)
        print(f"binding failure manifest: {failure_path}")
        print(
            f"succeeded={len(records)} failed={len(failures)} "
            f"sample_count={len(outcomes)}"
        )
        raise RuntimeError(f"visual binding failed: {failure_path}")
    bound_manifest = {
        "output_root": str(output_root),
        "samples": records,
    }
    write_json(output_root / "bound_manifest.json", bound_manifest)
    print(f"bound manifest: {output_root / 'bound_manifest.json'}")
    print(f"samples: {len(records)}")


if __name__ == "__main__":
    main()
