"""Compile the object, scene-kit and environment profiles into one sampling bundle."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from tools.core.schema import schema_value
from tools.core.json_io import read_json as load_json
from tools.assets.physical_proxy_catalog import load_catalog


TOPOLOGY_TO_SUPPORT_SHAPE = {
    "flat_surface": "rectangular_slab",
    "inclined_ramp": "inclined_ramp",
    "tray": "tray_surface",
    "pedestal": "pedestal_block",
    "pocketed_table": "pocketed_table",
}


def compile_object_profile(
    profile: dict[str, Any], mesh_alignment_coordinate_frame: str = "raw_gltf_z_up"
) -> dict[str, Any]:
    variants = copy.deepcopy(profile.get("visual_variants", [profile.get("visual")]))
    collision = copy.deepcopy(profile["collision"])
    physics = copy.deepcopy(profile["physics"])
    collision_type = str(collision["type"])
    dimensions = [float(value) for value in collision["dimensions_m"]]
    for visual in variants:
        if visual["type"] == "mesh":
            visual.setdefault(
                "alignment_coordinate_frame", mesh_alignment_coordinate_frame
            )
    primitive = next((variant for variant in variants if variant["type"] == "primitive"), None)
    fallback_visual = primitive or variants[0]
    return {
        "label": str(profile["id"]),
        "semantic_category": str(profile["semantic_category"]),
        "shape": collision_type,
        "pose_profile": str(profile.get("pose_profile", "support_normal")),
        "excluded_motion_families": [
            str(value) for value in profile.get("excluded_motion_families", [])
        ],
        "size": dimensions,
        "hint": str(fallback_visual["material_hint"]),
        "color": [float(value) for value in fallback_visual["color"]],
        "friction": float(physics["friction"]),
        "restitution": float(physics["restitution"]),
        "mass": [float(value) for value in physics["mass_range_kg"]],
        "visual_profile": fallback_visual,
        "visual_variants": variants,
        "collision_profile": collision,
    }


def compile_scene_kit(kit: dict[str, Any]) -> dict[str, Any]:
    topology = str(kit["topology"])
    structure = copy.deepcopy(kit.get("structure", {}))
    style = str(structure.get("style", "none"))
    placement: dict[str, Any] = {
        "support_shape": TOPOLOGY_TO_SUPPORT_SHAPE[topology],
        "structure_style": style,
        "show_table_legs": style == "legs",
        "ground_surface": style in {"ground", "corridor"},
    }
    key_map = {
        "thickness_m": "thickness",
        "family": "structure_family",
        "rail_height_m": "rail_height_m",
        "rail_width_m": "rail_width_m",
        "side_rail_height_m": "side_rail_height_m",
        "side_rail_width_m": "side_rail_width_m",
        "landing_length_m": "landing_length_m",
        "anchor_low_edge_to_floor": "anchor_low_edge_to_floor",
        "base_platform_top_z_m": "base_platform_top_z_m",
        "base_platform_margin_m": "base_platform_margin_m",
        "base_platform_thickness_m": "base_platform_thickness_m",
        "pocket_radius_m": "pocket_radius_m",
        "slope_axis": "slope_axis",
        "slope_rise_m": "slope_rise_m",
        "motion_axis": "motion_axis",
        "maximum_planar_trajectory_distance_m": "maximum_planar_trajectory_distance_m",
        "corridor_wall_height_m": "corridor_wall_height_m",
        "corridor_wall_thickness_m": "corridor_wall_thickness_m",
        "camera_clearance_m": "camera_clearance_m",
    }
    for source, target in key_map.items():
        if source in structure:
            placement[target] = structure[source]
    material_indices = kit.get("material_indices", {})
    record = {
        "label": str(kit["id"]),
        "scene_class": str(kit["scene_class"]),
        "topology": topology,
        "theme": str(kit["theme"]),
        "size": [float(value) for value in kit["dimensions_m"]],
        "top_z": float(kit["surface_z_m"]),
        "surface_index": int(material_indices.get("surface", 0)),
        "wall_index": int(material_indices.get("wall", 0)),
        "overrides": {"placement": placement},
    }
    if "visual" in kit:
        record["visual_profile"] = copy.deepcopy(kit["visual"])
    if "allowed_motions" in kit:
        record["allowed_motions"] = [str(value) for value in kit["allowed_motions"]]
    if "environment_categories" in kit:
        record["environment_categories"] = [
            str(value) for value in kit["environment_categories"]
        ]
    variants = kit.get("geometry_variants", [])
    if variants:
        compiled_variants = []
        for variant in variants:
            resolved_kit = copy.deepcopy(kit)
            resolved_kit.pop("geometry_variants", None)
            for field in ("dimensions_m", "surface_z_m"):
                if field in variant:
                    resolved_kit[field] = copy.deepcopy(variant[field])
            resolved_structure = copy.deepcopy(resolved_kit.get("structure", {}))
            resolved_structure.update(copy.deepcopy(variant.get("structure", {})))
            resolved_kit["structure"] = resolved_structure
            compiled = compile_scene_kit(resolved_kit)
            compiled_variants.append(
                {
                    "id": str(variant["id"]),
                    "size": compiled["size"],
                    "top_z": compiled["top_z"],
                    "overrides": compiled["overrides"],
                }
            )
        record["geometry_variants"] = compiled_variants
    return record


def bind_environment_compositions(
    composition_source: dict[str, Any],
    mesh_profiles: list[dict[str, Any]],
) -> None:
    by_profile = {
        str(record["profile_id"]): record for record in composition_source["records"]
    }
    for profile in mesh_profiles:
        profile["composition"] = copy.deepcopy(by_profile[str(profile["id"])])


def load_sampling_bundle(root: Path, bundle_path: Path) -> dict[str, Any]:
    bundle = load_json(bundle_path)
    base = load_json(root / bundle["base_rules"])
    object_source = load_json(root / bundle["object_profiles"])
    scene_source = load_json(root / bundle["scene_kits"])
    compatibility = load_json(root / bundle["compatibility"])
    scene_visual_profiles = load_json(root / bundle["scene_visual_profiles"])
    scene_mesh_profiles = load_json(root / bundle["scene_mesh_profiles"])
    environment_composition = load_json(root / bundle["environment_composition"])
    support_mesh_profiles = load_json(root / bundle["support_mesh_profiles"])
    asset_proxy_registry = load_json(root / bundle["asset_proxy_registry"])
    physical_proxy_manifest, physical_proxy_records = load_catalog(
        root, root / bundle["physical_proxy_catalog"]
    )
    procedural_profiles = copy.deepcopy(scene_visual_profiles["profiles"])
    for profile in procedural_profiles:
        profile.setdefault("visual_type", "procedural_room")
    mesh_profiles = copy.deepcopy(scene_mesh_profiles["profiles"])
    bind_environment_compositions(environment_composition, mesh_profiles)
    all_scene_visual_profiles = procedural_profiles + mesh_profiles

    result = copy.deepcopy(base)
    mesh_alignment_coordinate_frame = str(
        object_source["policy"]["mesh_alignment_coordinate_frame"]
    )
    result["axes"]["object_axis"] = [
        compile_object_profile(profile, mesh_alignment_coordinate_frame)
        for profile in object_source["profiles"]
    ]
    collision_motion_exclusions = object_source["policy"].get(
        "collision_motion_exclusions", {}
    )
    for obj in result["axes"]["object_axis"]:
        obj["excluded_motion_families"] = sorted(
            set(obj["excluded_motion_families"])
            | {
                str(motion)
                for motion in collision_motion_exclusions.get(obj["shape"], [])
            }
        )
    result["axes"]["support_axis"] = [
        compile_scene_kit(kit)
        for kit in scene_source["kits"]
        if bool(kit.get("sampling_enabled", True))
    ]
    result["architecture"] = {
        "bundle_version": str(schema_value(bundle["version"])),
        "compatibility": compatibility,
        "visual_sampling": copy.deepcopy(
            object_source.get("visual_sampling", {"target_mesh_fraction": 0.0})
        ),
        "scene_visual_profiles": {
            "version": (
                f"{schema_value(scene_visual_profiles['version'])}+{schema_value(scene_mesh_profiles['version'])}"
            ),
            "sampling": copy.deepcopy(scene_mesh_profiles["sampling"]),
            "profiles": all_scene_visual_profiles,
        },
        "support_mesh_profiles": copy.deepcopy(support_mesh_profiles),
        "asset_proxy_registry": copy.deepcopy(asset_proxy_registry),
        "physical_proxy_catalog": {
            "version": str(schema_value(physical_proxy_manifest["version"])),
            "manifest_path": str(bundle["physical_proxy_catalog"]),
            "counts": copy.deepcopy(physical_proxy_manifest["counts"]),
            "active_records": [
                copy.deepcopy(record)
                for record in physical_proxy_records
                if bool(record["admission"]["active_matrix_selected"])
            ],
        },
    }
    return result
