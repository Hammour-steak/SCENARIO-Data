#!/usr/bin/env python3
"""Derive one-factor sweep metadata from base scenes."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

from tools.core.schema import schema_value
from tools.core.json_io import read_json as load_json
from tools.core.json_io import write_json
from tools.core.sweep_values import (
    allowed_sweep_domain,
    resolve_sweep_domain,
    round_sweep_value,
    sweep_values,
)
from tools.dataset_contract.object_identity_contract import attach_object_identity

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/physics_sweep.json"


def load_sweep_config(path: Path) -> dict[str, Any]:
    """Load sweep rules, or a two/three-object mass overlay on the shared rules."""
    overlay = load_json(path)
    if "base_config" not in overlay:
        return overlay
    config = load_json(path.parent / overlay["base_config"]["path"])
    multipliers = overlay["mass_intervention_multipliers"]
    for new, existing in overlay.get("source_schema_aliases", {}).items():
        for axis in config['axes'].values():
            domains = axis.get('schema_domains', {})
            if existing in domains:
                domains[new] = copy.deepcopy(domains[existing])
    config["axes"]["mass_kg"].update(
        domain_policy="counterfactual_relative_mass",
        range_policy={"mode": "global"},
        level_multipliers=multipliers,
    )
    return config


def _objects(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    return metadata.get("simulation", {}).get("objects", [])


def _schema(metadata: dict[str, Any]) -> str:
    return str(schema_value(metadata.get("schema_version", "")))


def _dynamic_objects(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    objects = _objects(metadata)
    if objects:
        return objects
    records = metadata.get("object_identity", {}).get("objects", [])
    return [record for record in records if record.get("role") == "dynamic"]


def _target_object_indices(
    metadata: dict[str, Any],
    target_object_indices: list[int] | None = None,
) -> list[int]:
    objects = _dynamic_objects(metadata)
    if target_object_indices:
        return list(dict.fromkeys(target_object_indices))
    return list(range(len(objects)))


def _asset_id(metadata: dict[str, Any], object_index: int) -> str | None:
    objects = _dynamic_objects(metadata)
    obj = objects[object_index]
    for value in (
        obj.get("asset_id"),
        obj.get("visual_profile", {}).get("asset_id"),
        metadata.get("assets", {}).get("dynamic_asset_id"),
    ):
        if value:
            return str(value)
    return None


def _runtime_material(
    metadata: dict[str, Any],
    root: Path,
    registry: dict[str, Any],
    object_index: int,
) -> dict[str, float]:
    schema = _schema(metadata)
    objects = _objects(metadata)
    if objects:
        material = objects[object_index].get("material", {})
        return {
            "mass_kg": float(material["mass_kg"]),
            "contact_friction": float(material["contact_friction"]),
            "contact_restitution": float(material["contact_restitution"]),
        }
    if schema == "scenario_asset_proxy_scene":
        record = registry[str(_asset_id(metadata, object_index))]
        material = record.get("proxy", {}).get("material", {})
        return {
            "mass_kg": float(metadata["physics"]["mass_kg"]),
            "contact_friction": float(material["friction"]),
            "contact_restitution": float(material["restitution"]),
        }
    backend = load_json(root / str(metadata["physics"]["backend_config"]["path"]))
    dynamics = backend["billiards_rules"]["ball_dynamics"]
    return {
        "mass_kg": float(metadata["physics"]["ball_mass_kg"]),
        "contact_friction": float(dynamics["lateral_friction"]),
        "contact_restitution": float(dynamics["restitution"]),
    }


def _set_runtime_material(
    metadata: dict[str, Any],
    object_index: int,
    material: dict[str, float],
) -> str:
    schema = _schema(metadata)
    objects = _objects(metadata)
    if objects:
        obj = objects[object_index]
        obj["material"].update(material)
        return f"simulation.objects[{object_index}].material"
    physics = metadata.setdefault("physics", {})
    physics["runtime_material"] = copy.deepcopy(material)
    if schema == "scenario_asset_proxy_scene":
        physics["mass_kg"] = material["mass_kg"]
    else:
        physics["ball_mass_kg"] = material["mass_kg"]
    return "physics.runtime_material"


def _clear_parent_outputs(metadata: dict[str, Any]) -> None:
    """Remove parent outputs that the sweep recomputes."""
    physics = metadata.get("physics")
    if isinstance(physics, dict):
        for key in ("trajectory_path", "audit_path", "simulation_record_path"):
            physics.pop(key, None)
    render = metadata.get("render")
    if isinstance(render, dict):
        for key in ("video_path", "inspection_frame_dir"):
            render.pop(key, None)


def _record_ids(metadata: dict[str, Any], object_index: int) -> list[str]:
    obj = _dynamic_objects(metadata)[object_index]
    visual = obj.get("visual_profile", {})
    candidates = (
        obj.get("asset_id"),
        visual.get("asset_id"),
        visual.get("id"),
        obj.get("semantic_type"),
    )
    return list(dict.fromkeys(str(value) for value in candidates if value))


def _load_prior_indexes(root: Path, config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    profiles_path = root / str(config["prior_sources"]["physassets_profiles"])
    registry_path = root / str(config["prior_sources"]["asset_proxy_registry"])
    profiles: dict[str, Any] = {}
    registry: dict[str, Any] = {}
    if profiles_path.exists():
        document = load_json(profiles_path)
        profiles = {str(item["id"]): item for item in document.get("profiles", [])}
    if registry_path.exists():
        document = load_json(registry_path)
        registry = {str(item["asset_id"]): item for item in document.get("records", [])}
    return profiles, registry


def _mass_bounds(
    metadata: dict[str, Any],
    profiles: dict[str, Any],
    registry: dict[str, Any],
    object_index: int,
) -> list[float] | None:
    objects = _objects(metadata)
    if objects:
        bounds = objects[object_index].get("material", {}).get("mass_range_kg")
        if bounds and len(bounds) == 2:
            return [float(bounds[0]), float(bounds[1])]
    for asset_id in _record_ids(metadata, object_index):
        profile = profiles.get(asset_id)
        if profile:
            bounds = profile.get("physics", {}).get("mass_range_kg")
            if bounds and len(bounds) == 2:
                return [float(bounds[0]), float(bounds[1])]
        record = registry.get(asset_id)
        if record:
            bounds = record.get("proxy", {}).get("mass_range_kg")
            if bounds and len(bounds) == 2:
                return [float(bounds[0]), float(bounds[1])]
    return None


def _friction_domain(
    metadata: dict[str, Any],
    axis_rules: dict[str, Any],
    base_value: float,
    axis: str,
    object_index: int,
) -> list[float] | None:
    if axis != "contact_friction":
        return None
    if _schema(metadata) != "scenario_pybullet_rigid_metadata":
        return None
    if len(_dynamic_objects(metadata)) in (2, 3):
        # Multi-object counterfactuals need not reproduce base contact events.
        return None
    obj = _objects(metadata)[object_index]
    expected = obj.get("expected_motion", {})
    motion = str(expected.get("motion_family", ""))
    motion_family = motion.rsplit("_", 1)[0] if motion.endswith("obj") else motion
    event_requiring_motion = {
        "slide_push",
        "roll_or_slide",
        "ramp_to_flat",
        "slope_slide_down",
        "slope_slide_up",
        "wall_impact",
        "edge_fall",
    }
    if motion_family not in event_requiring_motion:
        return None
    support_frame = metadata["simulation"]["support"]["surface_frame"]
    normal = [float(value) for value in support_frame["normal"]]
    gravity = [float(value) for value in metadata["simulation"]["world"]["gravity_m_s2"]]
    velocity = [float(value) for value in obj["initial_state"]["linear_velocity_m_s"]]
    minimum_distance = float(
        expected.get(
            "minimum_uphill_displacement_m",
            expected["minimum_displacement_m"],
        )
    )
    normal_length = math.sqrt(sum(value * value for value in normal))
    normal = [value / normal_length for value in normal]
    normal_velocity = sum(v * n for v, n in zip(velocity, normal))
    tangent_velocity = [
        v - normal_velocity * n for v, n in zip(velocity, normal)
    ]
    speed = math.sqrt(sum(value * value for value in tangent_velocity))
    gravity_tangent = [
        g - sum(g2 * n for g2, n in zip(gravity, normal)) * n
        for g, n in zip(gravity, normal)
    ]
    normal_acceleration = math.sqrt(
        sum((g - gt) ** 2 for g, gt in zip(gravity, gravity_tangent))
    )
    slope_angle = math.radians(
        abs(float(support_frame.get("slope_angle_degrees", 0.0)))
    )
    slope_transition_limit = math.tan(slope_angle)
    if speed <= 1.0e-6:
        theoretical_max = slope_transition_limit
    else:
        direction = [value / speed for value in tangent_velocity]
        gravity_tangent_component = sum(
            g * d for g, d in zip(gravity, direction)
        )
        theoretical_max = (
            speed * speed / (2.0 * minimum_distance) + gravity_tangent_component
        ) / normal_acceleration
    static_hold_limit = (
        slope_transition_limit
        if bool(expected.get("must_reverse_downhill"))
        else 0.0
    )
    configured_low, configured_high = [
        float(value) for value in axis_rules["domain"]
    ]
    if "transition_margin" in axis_rules:
        # The high-friction endpoint may cross the motion transition.
        transition_threshold = theoretical_max
        if static_hold_limit > 1.0e-6:
            transition_threshold = max(transition_threshold, static_hold_limit)
        margin = float(axis_rules["transition_margin"])
        feasible_high = max(base_value, transition_threshold * margin)
    else:
        if static_hold_limit > 1.0e-6:
            theoretical_max = min(theoretical_max, static_hold_limit)
        safety = float(axis_rules.get("motion_feasibility_safety", 0.85))
        feasible_high = max(base_value, theoretical_max * safety)
    # Widen the high endpoint when the motion bound would put the base at the edge.
    range_policy = axis_rules.get("range_policy", {})
    if (
        range_policy.get("mode") == "relative_multipliers"
        and feasible_high <= base_value
    ):
        requested_high = base_value * float(range_policy["upper_multiplier"])
        feasible_high = max(feasible_high, requested_high)
    return [configured_low, min(configured_high, feasible_high)]


def derive_one(
    base: dict[str, Any],
    base_path: Path,
    root: Path,
    config: dict[str, Any],
    config_path: Path,
    axis: str,
    level_index: int,
    profiles: dict[str, Any],
    registry: dict[str, Any],
    *,
    target_object_index: int,
) -> dict[str, Any]:
    target_object_id = str(_dynamic_objects(base)[target_object_index]["object_id"])
    axis_rules = config["axes"][axis]
    runtime_material = _runtime_material(
        base, root, registry, target_object_index
    )
    base_value = float(runtime_material[axis])
    mass_bounds = _mass_bounds(base, profiles, registry, target_object_index)
    domain_override = _friction_domain(
        base, axis_rules, base_value, axis, target_object_index
    )
    schema_domain = axis_rules.get("schema_domains", {}).get(_schema(base))
    if schema_domain is not None:
        domain_override = [float(value) for value in schema_domain]
    metadata_domain = base.get("physics", {}).get("sweep_domains", {}).get(axis)
    if metadata_domain is not None:
        domain_override = [float(value) for value in metadata_domain]
    allowed_domain = allowed_sweep_domain(
        base_value,
        axis_rules,
        mass_bounds,
        axis,
        domain_override,
    )
    resolved_domain = resolve_sweep_domain(
        base_value,
        axis_rules,
        allowed_domain,
    )
    values = sweep_values(
        base_value,
        axis_rules,
        mass_bounds,
        axis,
        domain_override=domain_override,
        endpoint_policy=config["endpoint_policy"],
    )
    rounded_base = round_sweep_value(base_value)
    base_level_index = values.index(rounded_base)
    requested_base_policy = str(config["endpoint_policy"]["base_value_policy"])

    derived = copy.deepcopy(base)
    _clear_parent_outputs(derived)
    derived["scene_id"] = (
        f"{base['scene_id']}__sweep_{target_object_id}_{axis}_{level_index:02d}"
    )
    derived["dataset_stage"] = "object_physics_sweep"
    resolved_material = copy.deepcopy(runtime_material)
    resolved_material[axis] = values[level_index]
    material_path = _set_runtime_material(
        derived, target_object_index, resolved_material
    )
    object_field = str(config["axes"][axis]["object_field"])
    field = f"{material_path}.{axis}"
    resolved_object_physics = [
        {
            "object_id": str(obj["object_id"]),
            "object_index": index,
            "material": (
                copy.deepcopy(resolved_material)
                if index == target_object_index
                else _runtime_material(base, root, registry, index)
            ),
        }
        for index, obj in enumerate(_dynamic_objects(derived))
    ]
    derived["sweep"] = {
        "schema_version": schema_value(config["version"]),
        "kind": "sweep",
        "mode": "one_factor",
        "parent_scene_id": str(base["scene_id"]),
        "parent_metadata_path": str(base_path.relative_to(root)),
        "target_object_id": target_object_id,
        "target_object_index": target_object_index,
        "parameter": axis,
        "axis": axis,
        "level_index": level_index,
        "level_count": len(values),
        "value": values[level_index],
        "base_value": rounded_base,
        "base_level_index": base_level_index,
        "base_value_policy_applied": requested_base_policy,
        "domain": [round_sweep_value(value) for value in resolved_domain],
        "allowed_domain": [round_sweep_value(value) for value in allowed_domain],
        "object_field": object_field,
        "overridden_field": field,
        "source_schema_version": _schema(base),
        "resolved_object_physics": resolved_object_physics,
        "resolved_state_policy": "all_dynamic_objects_serialized_in_metadata",
        "config_path": str(config_path.relative_to(root)),
        "initial_state_policy": "copied_from_base_unchanged",
        "visual_policy": "copied_from_base_unchanged",
        "endpoint_policy": copy.deepcopy(config["endpoint_policy"]),
    }
    attach_object_identity(derived)
    return derived


def normalize_canonical_base(derived: dict[str, Any]) -> dict[str, Any]:
    """Turn the middle level of one axis into the base sample of the group."""
    result = copy.deepcopy(derived)
    sweep = result["sweep"]
    parent_scene_id = str(sweep["parent_scene_id"])
    result["scene_id"] = f"{parent_scene_id}__base"
    result["dataset_stage"] = "object_physics_base"
    result["sweep"] = {
        "schema_version": schema_value(sweep["schema_version"]),
        "kind": "base",
        "mode": "one_factor_reference",
        "parent_scene_id": parent_scene_id,
        "parent_metadata_path": sweep["parent_metadata_path"],
        "target_object_id": None,
        "target_object_index": None,
        "parameter": None,
        "value": None,
        "source_schema_version": schema_value(sweep["source_schema_version"]),
        "resolved_object_physics": copy.deepcopy(sweep["resolved_object_physics"]),
        "resolved_state_policy": sweep["resolved_state_policy"],
        "config_path": sweep["config_path"],
        "initial_state_policy": sweep["initial_state_policy"],
        "visual_policy": sweep["visual_policy"],
    }
    attach_object_identity(result)
    return result


def collect_inputs(root: Path, base_manifest: Path) -> list[Path]:
    base_manifest = base_manifest if base_manifest.is_absolute() else root / base_manifest
    records = load_json(base_manifest)["records"]
    return sorted({(root / str(record["metadata_path"])).resolve() for record in records})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--target-object-index",
        action="append",
        type=int,
        help="Restrict derivation to object indices; defaults to every object.",
    )
    args = parser.parse_args()

    root = PROJECT_ROOT
    config_path = (
        args.config.resolve()
        if args.config.is_absolute()
        else (root / args.config).resolve()
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir.is_absolute()
        else (root / args.output_dir).resolve()
    )
    config = load_sweep_config(config_path)
    axes = list(config["axes"])
    canonical_base_axis = str(config["canonical_base_axis"])
    inputs = collect_inputs(root, args.base_manifest)
    if not inputs:
        raise ValueError("no base metadata inputs were provided")
    profiles, registry = _load_prior_indexes(root, config)

    records: list[dict[str, Any]] = []
    for base_path in inputs:
        base = load_json(base_path)
        target_indices = _target_object_indices(
            base,
            target_object_indices=args.target_object_index,
        )
        canonical_emitted = False
        for target_object_index in target_indices:
            for axis in axes:
                for level_index in range(int(config["axes"][axis]["level_count"])):
                    derived = derive_one(
                        base,
                        base_path,
                        root,
                        config,
                        config_path,
                        axis,
                        level_index,
                        profiles,
                        registry,
                        target_object_index=target_object_index,
                    )
                    is_base_level = level_index == int(
                        derived["sweep"]["base_level_index"]
                    )
                    if is_base_level:
                        if axis != canonical_base_axis or canonical_emitted:
                            continue
                        derived = normalize_canonical_base(derived)
                        canonical_emitted = True
                    relative_base = base_path.relative_to(root)
                    target = (
                        output_dir
                        / str(base["scene_id"])
                        / derived["scene_id"]
                        / "metadata.json"
                    )
                    write_json(target, derived)
                    records.append(
                        {
                            "path": str(target.relative_to(root)),
                            "parent": str(relative_base),
                            "scene_id": derived["scene_id"],
                            "target_object_id": derived["sweep"]["target_object_id"],
                            "target_object_index": derived["sweep"][
                                "target_object_index"
                            ],
                            "source_schema_version": schema_value(derived["sweep"][
                                "source_schema_version"
                            ]),
                            "kind": derived["sweep"]["kind"],
                            "axis": derived["sweep"].get("axis"),
                            "level_index": derived["sweep"].get("level_index"),
                            "value": derived["sweep"].get("value"),
                        }
                    )

    manifest = {
        "schema_version": "scenario_physics_sweep_manifest",
        "dataset_id": output_dir.parent.name if output_dir.name == "metadata" else output_dir.name,
        "records": records,
    }
    write_json(output_dir / "manifest.json", manifest)
    print(json.dumps({"base_count": len(inputs), "derived_count": len(records)}, indent=2))


if __name__ == "__main__":
    main()
