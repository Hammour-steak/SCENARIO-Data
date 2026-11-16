#!/usr/bin/env python3
"""Bind two-object motions to the billiards, pinball and marble-run fixtures."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

from tools.assets.billiards_template import refresh_billiards_fixture

from tools.assets.visual_environment_binding import (
    resolve_specialized_environment_binding,
)
from tools.core.json_io import read_json, write_json_atomic
from tools.dataset_contract.object_identity_contract import attach_object_identity
from tools.motion_rules.two_object.specialized import (
    family_index,
    load_two_object_specialized_rules,
    resolve_billiards_initial_states,
    resolve_marble_run_initial_states,
    resolve_pinball_initial_states,
    resolve_specialized_camera_binding,
)
from tools.sampling.two_object_sampling_request import varied_profiles


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "scenario_two_object_specialized_base_manifest"


def _output_paths(
    root: Path,
    physics_output: Path,
    render_output: Path,
    scene_id: str,
) -> dict[str, str]:
    def relative(path: Path) -> str:
        return path.resolve().relative_to(root.resolve()).as_posix()

    return {
        "trajectory": relative(physics_output / "trajectory.npz"),
        "audit": relative(physics_output / "trajectory_audit.json"),
        "simulation_record": relative(physics_output / "simulation_record.json"),
        "inspection_frames": relative(render_output / "inspection_frames"),
        "video": relative(render_output / f"{scene_id}.mp4"),
        "masks": relative(render_output / "masks"),
    }


def _template_object(template: dict[str, Any]) -> dict[str, Any]:
    return template["simulation"]["objects"][0]


def _sphere_objects(
    template: dict[str, Any], profile: dict[str, Any], states: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    source = _template_object(template)
    result = []
    for declared, state in zip(profile["objects"], states):
        record = copy.deepcopy(source)
        record["object_id"] = str(declared["object_id"])
        record["semantic_type"] = str(declared["semantic_label"])
        record["initial_state"] = copy.deepcopy(state)
        record["initial_state"].pop("object_id", None)
        result.append(record)
    return result


def prepare_specialized_templates(
    root: Path, templates: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Refresh the billiards fixture binding from the current proxy catalog."""
    prepared = copy.deepcopy(templates)
    prepared["billiards"] = refresh_billiards_fixture(root, prepared["billiards"])
    return prepared


def build_specialized_scene(
    root: Path,
    dataset_root: Path,
    template: dict[str, Any],
    contract: dict[str, Any],
    family: dict[str, Any],
    profile: dict[str, Any],
    *,
    seed: int,
    variation: dict[str, Any],
) -> dict[str, Any]:
    """Create one two-object fixture scene; the fixture physics stay unchanged."""

    family_id = str(family["id"])
    scene = copy.deepcopy(template)
    scene.pop("sweep", None)
    scene.pop("admission", None)
    scene_id = (
        f"scenario2scene_{profile['id']}_{variation['variant_index']:03d}_"
        f"{variation['initial_profile_sha256'][:12]}"
    )
    paths = _output_paths(
        root,
        dataset_root / "physics" / scene_id,
        dataset_root / "render" / family_id / scene_id,
        scene_id,
    )
    scene["scene_id"] = scene_id
    scene["seed"] = int(seed)
    scene["dataset_id"] = "scenario_two_object"
    scene["dataset_stage"] = "two_object_specialized_base"
    scene['two_object_sampling'] = copy.deepcopy(variation)
    scene["semantics"]["scene_family"] = family_id
    scene["semantics"]["dynamic_object_count"] = 2
    scene["semantics"]["motion_profile"] = str(profile["id"])
    scene["semantics"]["description"] = str(profile["description"])
    scene.setdefault("simulation", {})["interaction"] = {
        "motion_pattern": str(profile["id"]),
        "interaction_class": "interacting",
        "contact_requirement": "must_contact",
    }

    if family_id == "billiards":
        physics = scene["physics"]
        radius = float(physics["ball_radius_m"])
        bed_z = float(
            physics["static_support_binding"]["target_support_frame"]
            ["safe_surface"]["z_m"]
        )
        states = resolve_billiards_initial_states(
            profile, bed_z_m=bed_z, ball_radius_m=radius
        )
        for declared, state in zip(profile["objects"], states):
            state["semantic_type"] = str(declared["semantic_label"])
            state["velocity_m_s"] = state.pop("linear_velocity_m_s")
            state.pop("orientation_quaternion_xyzw")
            state.pop("angular_velocity_rad_s")
        physics["initial_states"] = states
        anchor = [0.0, 0.0, bed_z]
    elif family_id == "passive_pinball":
        source = _template_object(scene)
        radius = float(source["collision_proxy"]["radius_m"])
        states = resolve_pinball_initial_states(
            profile,
            fixture_source=scene["physics"]["fixture_source"],
            fixture_frame=scene["physics"]["fixture"]["frame"],
            ball_radius_m=radius,
        )
        scene["simulation"]["objects"] = _sphere_objects(scene, profile, states)
        anchor = [float(value) for value in scene["camera"]["target_m"]]
    else:
        source = _template_object(scene)
        states = resolve_marble_run_initial_states(
            profile,
            base_initial_state=source["initial_state"],
        )
        scene["simulation"]["objects"] = _sphere_objects(scene, profile, states)
        anchor = [float(value) for value in scene["camera"]["target_m"]]

    scene["physics"]["two_object_quality"] = copy.deepcopy(profile["quality"])
    if family.get("sweep_domains"):
        scene["physics"]["sweep_domains"] = copy.deepcopy(
            family["sweep_domains"]
        )
    scene["physics"]["trajectory_path"] = paths["trajectory"]
    scene["physics"]["audit_path"] = paths["audit"]
    scene["physics"]["simulation_record_path"] = paths["simulation_record"]
    scene["camera"] = resolve_specialized_camera_binding(
        family, profile, scene["camera"]
    )
    scene["render"]["inspection_frame_dir"] = paths["inspection_frames"]
    scene["render"]["video_path"] = paths["video"]
    scene["render"]["environment"] = resolve_specialized_environment_binding(
        root,
        contract,
        family,
        profile,
        scene["camera"],
        scene_anchor_m=anchor,
        seed=int(seed),
    )
    attach_object_identity(
        scene,
        trajectory_path=paths["trajectory"],
        mask_path=paths["masks"],
    )
    return scene


def build_specialized_scenes(
    root: Path,
    output_root: Path,
    templates: dict[str, dict[str, Any]],
    contract: dict[str, Any],
    *,
    seed: int,
    sampling_request: dict[str, Any],
) -> list[tuple[Path, dict[str, Any]]]:
    templates = prepare_specialized_templates(root, templates)
    families = family_index(contract)
    result = []
    index = 0
    for family_id in ("billiards", "passive_pinball", "marble_run"):
        family = families[family_id]
        profiles = varied_profiles(
            family, sampling_request['family_base_counts'][family_id],
            sampling_request['specialized_variation'][family_id], seed,
        )
        for profile, variation in profiles:
            index += 1
            scene = build_specialized_scene(
                root, output_root, templates[family_id], contract, family, profile,
                seed=int(seed) + index, variation=variation,
            )
            metadata_path = (
                output_root
                / "scenes"
                / family_id
                / scene['scene_id']
                / "metadata.json"
            )
            result.append(
                (
                    metadata_path,
                    scene,
                )
            )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--billiards-template", type=Path, required=True)
    parser.add_argument("--passive-pinball-template", type=Path, required=True)
    parser.add_argument("--marble-run-template", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument('--sampling-config', type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    output = (root / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir.resolve()
    template_paths = {
        "billiards": args.billiards_template.resolve(),
        "passive_pinball": args.passive_pinball_template.resolve(),
        "marble_run": args.marble_run_template.resolve(),
    }
    contract = load_two_object_specialized_rules()
    scenes = build_specialized_scenes(
        root,
        output,
        {family: read_json(path) for family, path in template_paths.items()},
        contract,
        seed=int(args.seed),
        sampling_request=read_json((root / args.sampling_config).resolve()),
    )
    samples = []
    for metadata_path, scene in scenes:
        write_json_atomic(metadata_path, scene)
        samples.append(
            {
                "scene_id": scene["scene_id"],
                "family": scene["semantics"]["scene_family"],
                "metadata_path": metadata_path.relative_to(root).as_posix(),
            }
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "scenario_two_object",
        "samples": samples,
    }
    manifest_path = output / "manifest.json"
    write_json_atomic(manifest_path, manifest)
    print(manifest_path)


if __name__ == "__main__":
    main()
