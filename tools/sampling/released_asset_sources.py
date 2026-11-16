"""Convert released one-object real-asset objects into multi-object sources."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np

from tools.core.json_io import read_json
from tools.sampling.released_object_sources import declared_within


def asset_scale_bin(size: np.ndarray, eligibility: dict[str, Any]) -> str:
    extent = float(np.max(size))
    for scale_bin, maximum in eligibility[
        "asset_scale_bin_maximum_extent_m"
    ].items():
        if maximum is None or extent <= float(maximum) + 1.0e-12:
            return str(scale_bin)


def asset_proxy_definition(
    colliders: list[dict[str, Any]], eligibility: dict[str, Any]
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    """Return the layout envelope and exact admitted collision declaration."""
    canonical = [
        {
            "shape": str(collider["shape"]),
            "size_m": np.asarray(collider["size_m"], dtype=np.float64).tolist(),
            "position_m": np.asarray(collider["position_m"], dtype=np.float64).tolist(),
            "rotation_euler_degrees": np.asarray(
                collider["rotation_euler_degrees"], dtype=np.float64
            ).tolist(),
        }
        for collider in colliders
    ]

    if len(canonical) == 1:
        collider = canonical[0]
        if not np.allclose(collider["position_m"], 0.0, atol=1.0e-8, rtol=0.0):
            return None, None, "offset_primitive_proxy"
        if not np.allclose(
            collider["rotation_euler_degrees"], 0.0, atol=1.0e-8, rtol=0.0
        ):
            return None, None, "rotated_primitive_proxy"
        shape = {"box": "cuboid"}.get(collider["shape"], collider["shape"])
        geometry = {"type": shape, "size_m": collider["size_m"]}
        return geometry, copy.deepcopy(geometry), "eligible"

    if any(collider["shape"] != "cylinder" for collider in canonical):
        return None, None, "non_axisymmetric_compound_proxy"
    if any(
        not np.allclose(
            collider["rotation_euler_degrees"], 0.0, atol=1.0e-8, rtol=0.0
        )
        for collider in canonical
    ):
        return None, None, "rotated_compound_proxy"
    if any(
        not np.allclose(collider["position_m"][:2], 0.0, atol=1.0e-8, rtol=0.0)
        for collider in canonical
    ):
        return None, None, "off_axis_compound_proxy"
    z_intervals = sorted(
        (
            collider["position_m"][2] - collider["size_m"][2] * 0.5,
            collider["position_m"][2] + collider["size_m"][2] * 0.5,
        )
        for collider in canonical
    )
    connected_upper = z_intervals[0][1]
    for lower, upper in z_intervals[1:]:
        if lower > connected_upper + 1.0e-8:
            return None, None, "disconnected_compound_proxy"
        connected_upper = max(connected_upper, upper)
    lower_z = z_intervals[0][0]
    upper_z = connected_upper
    center_offset = abs((lower_z + upper_z) * 0.5)
    if center_offset > float(
        eligibility["asset_proxy_maximum_aabb_center_offset_m"]
    ) + 1.0e-12:
        return None, None, "off_center_compound_proxy"
    diameter = max(float(collider["size_m"][0]) for collider in canonical)
    geometry = {
        "type": "cylinder",
        "size_m": [diameter, diameter, upper_z - lower_z],
    }
    return geometry, {"type": "compound", "colliders": canonical}, "eligible"


def asset_object_template(
    *,
    source_root: Path,
    generation_metadata: dict[str, Any],
    release_metadata: dict[str, Any],
    eligibility: dict[str, Any],
    registry_cache: dict[str, dict[str, dict[str, Any]]],
    include_compound_inertia_reference: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    registry_path = declared_within(
        source_root, Path(str(generation_metadata["registry"]["path"]))
    )
    cache_key = str(registry_path)
    if cache_key not in registry_cache:
        registry_cache[cache_key] = {
            str(record["asset_id"]): record for record in read_json(registry_path)["records"]
        }
    asset_id = str(generation_metadata["assets"]["dynamic_asset_id"])
    dynamic = registry_cache[cache_key][asset_id]
    geometry, collision, reason = asset_proxy_definition(
        dynamic["proxy"]["colliders"], eligibility
    )
    if geometry is None or collision is None:
        return None, reason
    size = np.asarray(geometry["size_m"], dtype=np.float64)
    visual = dynamic["visual"]
    canonical_extent = np.asarray(visual["canonical_extent_m"], dtype=np.float64)
    alignment = np.asarray(visual["alignment_euler_degrees"], dtype=np.float64)
    ratios = size / canonical_extent
    uniform_ratio = float(np.median(ratios))
    relative_error = np.abs(canonical_extent * uniform_ratio - size) / size
    if float(np.max(relative_error)) > 0.06:
        return None, "visual_proxy_extent_mismatch"
    release_object = release_metadata["physics"]["objects"][0]
    material = copy.deepcopy(release_object["material"])
    if collision["type"] == "compound" and include_compound_inertia_reference:
        collision["inertia_reference"] = {
            "schema_version": "scenario_compound_inertia_reference",
            "method": "released_base_runtime",
            "reference_mass_kg": float(material["mass_kg"]),
            "diagonal_kg_m2": np.asarray(
                release_object["inertia_diagonal_kg_m2"], dtype=np.float64
            ).tolist(),
        }
    semantic_label = str(
        release_metadata["semantics"]["objects"][0].get("semantic_label", "")
    ).strip()
    template = {
        "schema_version": "scenario_pybullet_rigid_metadata",
        "scene_id": str(generation_metadata["scene_id"]),
        "sweep": {"kind": "base"},
        "simulation": {
            "objects": [
                {
                    "object_id": "object_a",
                    "body_model": eligibility["body_model"],
                    "semantic_type": semantic_label,
                    "geometry": geometry,
                    "collision_profile": collision,
                    "material": material,
                    "initial_state": {
                        "pose_profile": eligibility["required_pose_profile"],
                        "position_m": [0.0, 0.0, 0.0],
                        "orientation_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                        "linear_velocity_m_s": [0.0, 0.0, 0.0],
                        "angular_velocity_rad_s": [0.0, 0.0, 0.0],
                    },
                    "visual_profile": {
                        "id": asset_id,
                        "type": "mesh",
                        "asset_id": asset_id,
                        "path": str(visual["path"]),
                        "alignment_coordinate_frame": "blender_imported_z_up",
                        "alignment_euler_degrees": alignment.tolist(),
                        "material_policy": "source_or_bound_fallback",
                    },
                }
            ]
        },
        "semantic_sampling": {
            "five_dimensions": {
                "foreground_object": {
                    "semantic_category": semantic_label,
                    "scale_bin": asset_scale_bin(size, eligibility),
                    "uniform_scale": 1.0,
                }
            }
        },
        "appearance": {"materials": {}},
    }
    return template, "eligible"
