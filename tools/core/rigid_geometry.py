#!/usr/bin/env python3
"""Backend-neutral geometry helpers for the SCENARIO-Data rigid pipeline."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any


PROXY_SHAPE_CODE = {"box": 1, "cuboid": 1, "sphere": 2, "cylinder": 3}


@dataclass(frozen=True)
class SupportGeometryPolicy:
    """Object-count-neutral scene features requested by a motion rule."""

    layout_hint: str | None = None
    transition_type: str | None = None
    add_landing_surface: bool = False
    add_impact_wall: bool = False


def finite_vector(value: Any, length: int, label: str) -> list[float]:
    """Return a fixed-length vector whose components are all finite."""

    result = [float(item) for item in value]
    if len(result) != length or not all(math.isfinite(item) for item in result):
        raise ValueError(f"invalid {label}: {value}")
    return result


def positive_vector(value: Any, length: int, label: str) -> list[float]:
    """Return a fixed-length vector whose components are strictly positive."""

    result = [float(item) for item in value]
    if len(result) != length or not all(
        math.isfinite(item) and item > 0.0 for item in result
    ):
        raise ValueError(f"invalid {label}: {value}")
    return result


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, float(value)))


def normalize(values: list[float] | tuple[float, ...]) -> list[float]:
    length = math.sqrt(sum(float(value) ** 2 for value in values))
    if length <= 1.0e-12:
        raise ValueError("cannot normalize a zero vector")
    return [float(value) / length for value in values]


def cross(left: list[float], right: list[float]) -> list[float]:
    return [
        float(left[1]) * float(right[2]) - float(left[2]) * float(right[1]),
        float(left[2]) * float(right[0]) - float(left[0]) * float(right[2]),
        float(left[0]) * float(right[1]) - float(left[1]) * float(right[0]),
    ]


def quaternion_wxyz_from_euler_degrees(euler_degrees: list[float]) -> list[float]:
    """Return a Blender-order quaternion for intrinsic XYZ Euler angles."""

    roll, pitch, yaw = [math.radians(float(value)) / 2.0 for value in euler_degrees]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def quaternion_xyzw_from_wxyz(value: list[float]) -> list[float]:
    return [float(value[1]), float(value[2]), float(value[3]), float(value[0])]


def declared_collision_descriptors(record: dict[str, Any]) -> dict[str, list[Any]]:
    """Normalize the collision geometry that the rigid backend must create."""

    geometry = record["geometry"]
    profile = record["collision_profile"]
    profile_type = str(profile.get("type", ""))
    if profile_type == "compound":
        colliders = profile.get("colliders")
        if not isinstance(colliders, list) or len(colliders) < 2:
            raise ValueError("compound collision profile requires multiple colliders")
    else:
        geometry_type = str(geometry.get("type", ""))
        if (
            geometry_type not in {"sphere", "cuboid", "cylinder"}
            or profile_type != geometry_type
        ):
            raise ValueError("primitive collision profile type must match geometry")
        colliders = [
            {
                "shape": "box" if geometry_type == "cuboid" else geometry_type,
                "size_m": geometry["size_m"],
                "position_m": [0.0, 0.0, 0.0],
                "rotation_euler_degrees": [0.0, 0.0, 0.0],
            }
        ]
    shape_codes: list[int] = []
    dimensions: list[list[float]] = []
    positions: list[list[float]] = []
    quaternions: list[list[float]] = []
    for collider in colliders:
        shape = str(collider["shape"])
        if shape not in {"box", "sphere", "cylinder"}:
            raise ValueError(f"unsupported collision collider: {shape}")
        size = positive_vector(collider["size_m"], 3, "collision dimensions")
        if shape == "sphere" and max(size) - min(size) > 1.0e-8:
            raise ValueError("sphere collision dimensions must be equal")
        if shape == "cylinder" and abs(size[0] - size[1]) > 1.0e-8:
            raise ValueError("cylinder collision radial dimensions must be equal")
        position = finite_vector(collider["position_m"], 3, "collision position")
        rotation = finite_vector(
            collider["rotation_euler_degrees"], 3, "collision rotation"
        )
        shape_codes.append(PROXY_SHAPE_CODE[shape])
        dimensions.append(size)
        positions.append(position)
        quaternions.append(
            quaternion_xyzw_from_wxyz(
                quaternion_wxyz_from_euler_degrees(rotation)
            )
        )
    return {
        "shape_codes": shape_codes,
        "dimensions_m": dimensions,
        "positions_m": positions,
        "quaternions_xyzw": quaternions,
    }


def generic_collision_proxy(record: dict[str, Any]) -> dict[str, Any]:
    """Return the collision shape actually created by the generic simulator.

    Geometry is only the envelope for compound assets. The child shapes and
    their local transforms are authoritative for collisions.
    """
    profile = record["collision_profile"]
    if profile["type"] == "compound":
        return {"type": "compound", "colliders": copy.deepcopy(profile["colliders"])}
    return copy.deepcopy(record["geometry"])


def quaternion_matrix_wxyz(value: Any) -> list[list[float]]:
    """Return a normalized 3x3 rotation matrix for a wxyz quaternion."""

    w, x, y, z = normalize(finite_vector(value, 4, "quaternion"))
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def quaternion_wxyz_from_basis(
    local_x: list[float], local_y: list[float], local_z: list[float]
) -> list[float]:
    matrix = [
        [local_x[0], local_y[0], local_z[0]],
        [local_x[1], local_y[1], local_z[1]],
        [local_x[2], local_y[2], local_z[2]],
    ]
    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = [
            0.25 * scale,
            (matrix[2][1] - matrix[1][2]) / scale,
            (matrix[0][2] - matrix[2][0]) / scale,
            (matrix[1][0] - matrix[0][1]) / scale,
        ]
    else:
        diagonal = [matrix[0][0], matrix[1][1], matrix[2][2]]
        index = max(range(3), key=diagonal.__getitem__)
        if index == 0:
            scale = math.sqrt(1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2]) * 2.0
            quaternion = [
                (matrix[2][1] - matrix[1][2]) / scale,
                0.25 * scale,
                (matrix[0][1] + matrix[1][0]) / scale,
                (matrix[0][2] + matrix[2][0]) / scale,
            ]
        elif index == 1:
            scale = math.sqrt(1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2]) * 2.0
            quaternion = [
                (matrix[0][2] - matrix[2][0]) / scale,
                (matrix[0][1] + matrix[1][0]) / scale,
                0.25 * scale,
                (matrix[1][2] + matrix[2][1]) / scale,
            ]
        else:
            scale = math.sqrt(1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1]) * 2.0
            quaternion = [
                (matrix[1][0] - matrix[0][1]) / scale,
                (matrix[0][2] + matrix[2][0]) / scale,
                (matrix[1][2] + matrix[2][1]) / scale,
                0.25 * scale,
            ]
    return normalize(quaternion)


def euler_degrees_from_quaternion_wxyz(value: list[float]) -> list[float]:
    w, x, y, z = normalize(value)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch_term = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(pitch_term)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


def direction_unit(angle_degrees: float) -> list[float]:
    angle = math.radians(float(angle_degrees))
    return [math.cos(angle), math.sin(angle), 0.0]


def object_contact_offset_m(shape: str, size_m: list[float]) -> float:
    if shape == "sphere":
        return float(size_m[0]) / 2.0
    if shape in {"cuboid", "cylinder"}:
        return float(size_m[2]) / 2.0
    raise ValueError(f"unsupported rigid shape: {shape}")


def upright_footprint_half_extents_m(
    shape: str, size_m: list[float]
) -> tuple[float, float]:
    """Return axis-aligned support-plane half extents for an upright primitive."""

    x, y, _ = (float(value) for value in size_m)
    if shape in {"sphere", "cylinder"}:
        return 0.5 * x, 0.5 * x
    if shape == "cuboid":
        return 0.5 * x, 0.5 * y
    raise ValueError(f"unsupported rigid shape: {shape}")


def primitive_support_radius_m(
    shape: str, size_m: list[float], direction_local: list[float]
) -> float:
    """Return the centered primitive extent along a local-space direction."""

    x, y, z = (float(value) for value in size_m)
    direction = normalize(direction_local)
    if shape == "sphere":
        return 0.5 * x
    if shape == "cuboid":
        return 0.5 * (
            abs(direction[0]) * x
            + abs(direction[1]) * y
            + abs(direction[2]) * z
        )
    if shape == "cylinder":
        radial = 0.5 * x * math.hypot(direction[0], direction[1])
        axial = 0.5 * z * abs(direction[2])
        return radial + axial
    raise ValueError(f"unsupported rigid shape: {shape}")


def upright_pair_center_distance_m(
    shape_a: str,
    size_a_m: list[float],
    shape_b: str,
    size_b_m: list[float],
    direction_xy: list[float],
) -> float:
    """Return exact planar contact distance for two upright primitives."""

    direction = normalize(direction_xy)
    extents_a = upright_footprint_half_extents_m(shape_a, size_a_m)
    extents_b = upright_footprint_half_extents_m(shape_b, size_b_m)
    round_a = shape_a in {"sphere", "cylinder"}
    round_b = shape_b in {"sphere", "cylinder"}
    if round_a and round_b:
        return extents_a[0] + extents_b[0]
    if not round_a and not round_b:
        combined = [
            extents_a[index] + extents_b[index] for index in range(2)
        ]
        candidates = [
            combined[index] / abs(direction[index])
            for index in range(2)
            if abs(direction[index]) > 1.0e-12
        ]
        return min(candidates)

    box = extents_b if round_a else extents_a
    radius = extents_a[0] if round_a else extents_b[0]
    lower = 0.0
    upper = math.hypot(*box) + radius
    for _ in range(64):
        midpoint = 0.5 * (lower + upper)
        point = [midpoint * value for value in direction]
        distance_to_box = math.hypot(
            max(abs(point[0]) - box[0], 0.0),
            max(abs(point[1]) - box[1], 0.0),
        )
        if distance_to_box < radius:
            lower = midpoint
        else:
            upper = midpoint
    return upper


def sphere_primitive_center_distance_m(
    sphere_size_m: list[float],
    target_shape: str,
    target_size_m: list[float],
    direction_xyz: list[float],
) -> float:
    """Return exact contact distance from a sphere to an axis-aligned primitive."""

    sphere_radius = 0.5 * float(sphere_size_m[0])
    target_size = [float(value) for value in target_size_m]
    direction = normalize(direction_xyz)
    if target_shape == "sphere":
        return sphere_radius + 0.5 * target_size[0]
    if target_shape == "cuboid":
        half = [0.5 * value for value in target_size]

        def distance_to_target(point: list[float]) -> float:
            return math.sqrt(
                sum(
                    max(abs(point[index]) - half[index], 0.0) ** 2
                    for index in range(3)
                )
            )

        target_radius = math.sqrt(sum(value**2 for value in half))
    elif target_shape == "cylinder":
        radius = 0.5 * target_size[0]
        half_height = 0.5 * target_size[2]

        def distance_to_target(point: list[float]) -> float:
            radial_excess = max(math.hypot(point[0], point[1]) - radius, 0.0)
            axial_excess = max(abs(point[2]) - half_height, 0.0)
            return math.hypot(radial_excess, axial_excess)

        target_radius = math.hypot(radius, half_height)
    else:
        raise ValueError(f"unsupported rigid shape: {target_shape}")

    lower = 0.0
    upper = target_radius + sphere_radius
    for _ in range(64):
        midpoint = 0.5 * (lower + upper)
        point = [midpoint * value for value in direction]
        if distance_to_target(point) < sphere_radius:
            lower = midpoint
        else:
            upper = midpoint
    return upper


def _layout_for_support(
    support: dict[str, Any],
    policy: SupportGeometryPolicy,
    subtype: dict[str, Any],
) -> str:
    placement = support.get("overrides", {}).get("placement", {})
    support_shape = str(placement.get("support_shape", "rectangular_slab"))
    subtype_label = str(subtype["label"])
    if support_shape == "inclined_ramp":
        return str(placement.get("structure_family", "straight_standard"))
    if support_shape == "tray_surface":
        return "tray_surface"
    if support_shape == "pedestal_block":
        return "raised_platform"
    if bool(placement.get("ground_surface", False)):
        return "floor_patch"
    if policy.layout_hint is not None:
        return policy.layout_hint
    if "short" in subtype_label:
        return "narrow_flat"
    if "long" in subtype_label or "fast" in subtype_label:
        return "wide_flat"
    return "standard_flat"


def _static_box(
    collider_id: str,
    size_m: list[float],
    position_m: list[float],
    *,
    role: str,
    material_role: str,
    rotation_euler_degrees: list[float] | None = None,
    visible: bool = True,
    occludes_camera: bool = False,
) -> dict[str, Any]:
    return {
        "id": collider_id,
        "primitive": "box",
        "role": role,
        "material_role": material_role,
        "size_m": [round(float(value), 6) for value in size_m],
        "position_m": [round(float(value), 6) for value in position_m],
        "rotation_euler_degrees": [
            round(float(value), 6)
            for value in (rotation_euler_degrees or [0.0, 0.0, 0.0])
        ],
        "visible": bool(visible),
        "collision_enabled": True,
        "occludes_camera": bool(occludes_camera),
    }


def _support_transition_contract(
    transition_type: str | None,
    support_size_m: list[float],
    surface_top_z_m: float,
    colliders: list[dict[str, Any]],
    motion_direction: list[float],
) -> dict[str, Any] | None:
    if transition_type is None:
        return None
    source = next(
        collider for collider in colliders if collider["role"] == "primary_support"
    )
    destination_role_order = (
        ["environment_floor"]
        if transition_type == "raised_edge_to_floor"
        else ["landing_surface", "environment_floor"]
    )
    destination = next(
        collider
        for role in destination_role_order
        for collider in colliders
        if collider["role"] == role
    )
    destination_top_z = float(destination["position_m"][2]) + 0.5 * float(
        destination["size_m"][2]
    )
    direction = [float(motion_direction[0]), float(motion_direction[1])]
    norm = math.hypot(*direction)
    direction = [value / norm for value in direction]
    if transition_type == "incline_to_horizontal":
        boundary_xy = [0.0, -support_size_m[1] / 2.0]
        boundary_z = destination_top_z
        intermediate_phase = "continuous_contact"
    else:
        half_size = [float(value) / 2.0 for value in support_size_m[:2]]
        distance = min(
            half_size[axis] / abs(direction[axis])
            for axis in range(2)
            if abs(direction[axis]) > 1.0e-8
        )
        boundary_xy = [value * distance for value in direction]
        boundary_z = float(surface_top_z_m)
        intermediate_phase = "airborne"
    return {
        "version": "scenario_support_transition",
        "type": transition_type,
        "source_collider_id": str(source["id"]),
        "destination_collider_id": str(destination["id"]),
        "boundary_point_m": [
            round(float(boundary_xy[0]), 6),
            round(float(boundary_xy[1]), 6),
            round(boundary_z, 6),
        ],
        "outward_direction_xy": [
            round(float(direction[0]), 9),
            round(float(direction[1]), 9),
        ],
        "source_boundary_height_m": round(boundary_z, 6),
        "destination_surface_height_m": round(destination_top_z, 6),
        "height_drop_m": round(
            max(0.0, boundary_z - destination_top_z), 6
        ),
        "intermediate_phase": intermediate_phase,
        "required_contact_sequence": ["source", "destination"],
        "allow_source_recontact_after_destination": False,
    }


def _compile_support_geometry(
    support: dict[str, Any],
    policy: SupportGeometryPolicy,
    subtype: dict[str, Any],
    motion_direction: list[float] | None = None,
) -> dict[str, Any]:
    """Compile one semantic support record into explicit rigid colliders."""

    placement = dict(support.get("overrides", {}).get("placement", {}))
    support_shape = str(placement.get("support_shape", "rectangular_slab"))
    scene_class = str(support["scene_class"])
    ground_surface = bool(placement.get("ground_surface", False))
    structure_style = str(placement.get("structure_style", "none"))
    layout = _layout_for_support(support, policy, subtype)
    size = [float(value) for value in support["size"]]
    direction = normalize(motion_direction or [0.0, 1.0, 0.0])
    direction = normalize([direction[0], direction[1], 0.0])
    if layout == "wide_flat":
        size[0] *= 1.16
        size[1] *= 1.10
    elif layout == "narrow_flat":
        size[0] *= 0.92
        size[1] *= 0.78
    elif layout == "floor_patch":
        size[0] *= 1.10
        size[1] *= 1.10
    top_z = float(support["top_z"])
    thickness = float(placement.get("thickness", 0.08))
    if ground_surface:
        thickness = 0.10
    if support_shape == "pedestal_block":
        thickness = float(placement.get("thickness", top_z))
    colliders: list[dict[str, Any]] = []
    visual_geometry: dict[str, Any] | None = None

    slope_angle = 0.0
    if support_shape == "inclined_ramp":
        rise = float(placement.get("slope_rise_m", 0.30))
        slope_angle = math.atan2(rise, size[1])
        slope_angle_degrees = math.degrees(slope_angle)
        anchor_to_floor = bool(placement.get("anchor_low_edge_to_floor", False))
        platform_top = placement.get("base_platform_top_z_m")
        low_edge_offset = (
            rise * math.cos(slope_angle) / 2.0
            + thickness * math.sin(slope_angle) ** 2
            / (2.0 * math.cos(slope_angle))
        )
        if anchor_to_floor:
            top_z = low_edge_offset
        elif platform_top is not None:
            platform_top = float(platform_top)
            top_z = platform_top + low_edge_offset
        center_z = top_z - thickness / (2.0 * math.cos(slope_angle))
        colliders.append(
            _static_box(
                "support",
                [size[0], size[1], thickness],
                [0.0, 0.0, center_z],
                role="primary_support",
                material_role="support_surface",
                rotation_euler_degrees=[math.degrees(slope_angle), 0.0, 0.0],
                occludes_camera=True,
            )
        )
        if platform_top is not None:
            margin = [float(value) for value in placement["base_platform_margin_m"]]
            platform_thickness = float(placement["base_platform_thickness_m"])
            platform_size = [size[0] + margin[0], size[1] + margin[1]]
            colliders.append(
                _static_box(
                    "ramp_base_platform",
                    [platform_size[0], platform_size[1], platform_thickness],
                    [0.0, 0.0, platform_top - platform_thickness / 2.0],
                    role="support_platform",
                    material_role="support_structure",
                    occludes_camera=True,
                )
            )
            leg_height = platform_top - platform_thickness
            leg_size = 0.10
            for x_sign in (-1.0, 1.0):
                for y_sign in (-1.0, 1.0):
                    colliders.append(
                        _static_box(
                            f"ramp_platform_leg_{int(x_sign):+d}_{int(y_sign):+d}",
                            [leg_size, leg_size, leg_height],
                            [
                                x_sign * (platform_size[0] / 2.0 - 0.20),
                                y_sign * (platform_size[1] / 2.0 - 0.16),
                                leg_height / 2.0,
                            ],
                            role="support_structure",
                            material_role="support_structure",
                            occludes_camera=True,
                        )
                    )
        support_base_z = float(platform_top) if platform_top is not None else 0.0
        visual_geometry = {
            "primitive": "solid_wedge",
            "size_xy_m": [round(size[0], 6), round(size[1], 6)],
            "base_z_m": round(top_z - rise / 2.0, 6),
            "high_top_z_m": round(top_z + rise / 2.0, 6),
            "slope_axis": "y",
        }
        colliders[0]["render_replaced_by_solid_wedge"] = True
        for name, y in (
            ("ramp_base_low", -size[1] * 0.38),
            ("ramp_base_high", size[1] * 0.38),
        ):
            ramp_bottom_z = (
                center_z
                + y * math.sin(slope_angle)
                - thickness * math.cos(slope_angle) / 2.0
            )
            height = ramp_bottom_z - support_base_z
            if height <= 0.025:
                continue
            colliders.append(
                _static_box(
                    name,
                    [size[0] * 0.72, 0.12, height],
                    [0.0, y, support_base_z + height / 2.0],
                    role="support_structure",
                    material_role="support_structure",
                    occludes_camera=True,
                )
            )
            colliders[-1]["render_replaced_by_solid_wedge"] = True
        rail_height = float(placement.get("side_rail_height_m", 0.0))
        rail_width = float(placement.get("side_rail_width_m", 0.0))
        has_side_rails = rail_height > 0.0 or rail_width > 0.0
        if has_side_rails:
            normal = [0.0, -math.sin(slope_angle), math.cos(slope_angle)]
            rail_center_z = center_z + normal[2] * (thickness + rail_height) / 2.0
            rail_center_y = normal[1] * (thickness + rail_height) / 2.0
            for sign in (-1.0, 1.0):
                colliders.append(
                    _static_box(
                        f"ramp_side_rail_{int(sign):+d}",
                        [rail_width, size[1], rail_height],
                        [
                            sign * (size[0] / 2.0 - rail_width / 2.0),
                            rail_center_y,
                            rail_center_z,
                        ],
                        role="support_rail",
                        material_role="support_structure",
                        rotation_euler_degrees=[slope_angle_degrees, 0.0, 0.0],
                        occludes_camera=True,
                    )
                )
        if policy.add_landing_surface:
            landing_length = float(placement["landing_length_m"])
            landing_top = (
                center_z
                - size[1] * math.sin(slope_angle) / 2.0
                + thickness * math.cos(slope_angle) / 2.0
            )
            if landing_top > 0.025:
                colliders.append(
                    _static_box(
                        "landing_surface",
                        [size[0], landing_length, landing_top],
                        [0.0, -size[1] / 2.0 - landing_length / 2.0, landing_top / 2.0],
                        role="landing_surface",
                        material_role="support_surface",
                        occludes_camera=True,
                    )
                )
    else:
        support_size = [8.0, 8.0, thickness] if ground_surface else [size[0], size[1], thickness]
        colliders.append(
            _static_box(
                "support",
                support_size,
                [0.0, 0.0, top_z - thickness / 2.0],
                role="primary_support",
                material_role="support_surface",
                occludes_camera=not ground_surface,
            )
        )
        if structure_style == "corridor":
            wall_height = float(placement["corridor_wall_height_m"])
            wall_thickness = float(placement["corridor_wall_thickness_m"])
            for sign in (-1.0, 1.0):
                colliders.append(
                    _static_box(
                        f"corridor_wall_{int(sign):+d}",
                        [size[0], wall_thickness, wall_height],
                        [
                            0.0,
                            sign * (size[1] / 2.0 - wall_thickness / 2.0),
                            wall_height / 2.0,
                        ],
                        role="support_structure",
                        material_role="back_wall",
                        occludes_camera=True,
                    )
                )
        if policy.add_impact_wall:
            wall_offset = 0.46
            wall_height = 0.48
            wall_yaw = math.degrees(math.atan2(direction[1], direction[0]))
            colliders.append(
                _static_box(
                    "impact_wall",
                    [0.06, 0.92, wall_height],
                    [
                        direction[0] * wall_offset,
                        direction[1] * wall_offset,
                        top_z + wall_height / 2.0,
                    ],
                    role="impact_wall",
                    material_role="support_structure",
                    rotation_euler_degrees=[0.0, 0.0, wall_yaw],
                    occludes_camera=True,
                )
            )

        rail_height = float(placement.get("rail_height_m", 0.0))
        rail_width = float(placement.get("rail_width_m", 0.0))
        if support_shape == "tray_surface":
            for sign in (-1.0, 1.0):
                colliders.append(
                    _static_box(
                        f"rail_y_{int(sign):+d}",
                        [size[0], rail_width, rail_height],
                        [0.0, sign * (size[1] / 2.0 - rail_width / 2.0), top_z + rail_height / 2.0],
                        role="support_rail",
                        material_role="support_structure",
                        occludes_camera=True,
                    )
                )
            if support_shape == "tray_surface":
                for sign in (-1.0, 1.0):
                    colliders.append(
                        _static_box(
                            f"rail_x_{int(sign):+d}",
                            [rail_width, size[1] - 2.0 * rail_width, rail_height],
                            [sign * (size[0] / 2.0 - rail_width / 2.0), 0.0, top_z + rail_height / 2.0],
                            role="support_rail",
                            material_role="support_structure",
                            occludes_camera=True,
                        )
                    )

        structural_height = top_z - thickness
        if bool(placement.get("show_table_legs", False)) and structural_height > 0.12:
            leg_size = 0.10
            for x_sign in (-1.0, 1.0):
                for y_sign in (-1.0, 1.0):
                    colliders.append(
                        _static_box(
                            f"table_leg_{int(x_sign):+d}_{int(y_sign):+d}",
                            [leg_size, leg_size, structural_height],
                            [
                                x_sign * (size[0] / 2.0 - 0.22),
                                y_sign * (size[1] / 2.0 - 0.16),
                                structural_height / 2.0,
                            ],
                            role="support_structure",
                            material_role="support_structure",
                            occludes_camera=True,
                        )
                    )
        elif structure_style == "cabinet" and structural_height > 0.12:
            colliders.append(
                _static_box(
                    "counter_cabinet",
                    [size[0] * 0.90, size[1] * 0.86, structural_height],
                    [0.0, 0.03, structural_height / 2.0],
                    role="support_structure",
                    material_role="support_structure",
                    occludes_camera=True,
                )
            )

    if not ground_surface:
        recovery_top = 0.0
        colliders.append(
            _static_box(
                "environment_floor",
                [20.0, 20.0, 0.10],
                [0.0, 0.0, recovery_top - 0.05],
                role="environment_floor",
                material_role="room_floor",
                visible=True,
            )
        )

    angle_degrees = math.degrees(slope_angle)
    normal = [0.0, -math.sin(slope_angle), math.cos(slope_angle)]
    tangent_uphill = [0.0, math.cos(slope_angle), math.sin(slope_angle)]
    safe_margin = {
        "tray_surface": 0.055,
        "inclined_ramp": 0.085,
    }.get(support_shape, 0.08)
    result = {
        "semantic_type": str(support["label"]),
        "scene_class": scene_class,
        "layout": layout,
        "structure_family": str(placement.get("structure_family", layout)),
        "structure_anchor": (
            "floor_flush_low_edge"
            if bool(placement.get("anchor_low_edge_to_floor", False))
            else (
                "raised_platform_flush_low_edge"
                if placement.get("base_platform_top_z_m") is not None
                else "free_standing"
            )
        ),
        "support_shape": support_shape,
        "size_m": [round(value, 6) for value in size],
        "surface_center_z_m": round(top_z, 6),
        "surface_frame": {
            "slope_angle_degrees": round(angle_degrees, 6),
            "normal": [round(value, 9) for value in normal],
            "tangent_uphill": [round(value, 9) for value in tangent_uphill],
            "tangent_cross": [1.0, 0.0, 0.0],
        },
        "safe_surface_bounds": {
            "x": [round(-size[0] / 2.0 + safe_margin, 6), round(size[0] / 2.0 - safe_margin, 6)],
            "y": [round(-size[1] / 2.0 + safe_margin, 6), round(size[1] / 2.0 - safe_margin, 6)],
        },
        "colliders": colliders,
    }
    transition_contract = _support_transition_contract(
        policy.transition_type,
        size,
        top_z,
        colliders,
        motion_direction or [0.0, -1.0, 0.0],
    )
    if transition_contract is not None:
        result["transition_contract"] = transition_contract
    if "motion_axis" in placement:
        result["motion_axis"] = str(placement["motion_axis"])
    if structure_style == "corridor":
        side_walls = [
            collider
            for collider in colliders
            if collider["role"] == "support_structure"
            and collider["material_role"] == "back_wall"
        ]
        result["camera_envelope"] = {
            "type": "paired_parallel_walls",
            "motion_axis": str(placement["motion_axis"]),
            "collider_ids": [str(collider["id"]) for collider in side_walls],
            "clearance_m": round(float(placement["camera_clearance_m"]), 6),
        }
    if visual_geometry is not None:
        result["visual_geometry"] = visual_geometry
    if "landing_length_m" in placement:
        result["landing_length_m"] = round(
            float(placement["landing_length_m"]), 6
        )
    if "maximum_planar_trajectory_distance_m" in placement:
        maximum_distance = float(placement["maximum_planar_trajectory_distance_m"])
        result["maximum_planar_trajectory_distance_m"] = round(
            maximum_distance, 6
        )
    return result


SUPPORT_BUILDERS = {
    "flat_surface": _compile_support_geometry,
    "inclined_ramp": _compile_support_geometry,
    "tray": _compile_support_geometry,
    "pedestal": _compile_support_geometry,
}

SUPPORT_SHAPE_TO_TOPOLOGY = {
    "rectangular_slab": "flat_surface",
    "inclined_ramp": "inclined_ramp",
    "tray_surface": "tray",
    "pedestal_block": "pedestal",
    "pocketed_table": "pocketed_table",
}


def build_support_geometry(
    support: dict[str, Any],
    policy: SupportGeometryPolicy,
    subtype: dict[str, Any],
    motion_direction: list[float] | None = None,
) -> dict[str, Any]:
    """Dispatch a scene kit by topology, never by a concrete scene id."""

    placement = support.get("overrides", {}).get("placement", {})
    support_shape = str(placement.get("support_shape", "rectangular_slab"))
    topology = str(support.get("topology", SUPPORT_SHAPE_TO_TOPOLOGY.get(support_shape, "")))
    geometry = SUPPORT_BUILDERS[topology](support, policy, subtype, motion_direction)
    geometry["topology"] = topology
    return geometry


def support_surface_height_m(support_geometry: dict[str, Any], x: float, y: float) -> float:
    del x
    frame = support_geometry["surface_frame"]
    angle = math.radians(float(frame["slope_angle_degrees"]))
    return float(support_geometry["surface_center_z_m"]) + float(y) * math.tan(angle)


def pose_on_support(
    support_geometry: dict[str, Any],
    shape: str,
    size_m: list[float],
    x: float,
    y: float,
    yaw_degrees: float,
    clearance_m: float,
    pose_profile: str = "support_normal",
    motion_direction: list[float] | None = None,
) -> dict[str, Any]:
    frame = support_geometry["surface_frame"]
    normal = [float(value) for value in frame["normal"]]
    if pose_profile == "support_normal":
        offset = object_contact_offset_m(shape, size_m) + float(clearance_m)
        euler = [float(frame["slope_angle_degrees"]), 0.0, float(yaw_degrees)]
        quaternion = quaternion_wxyz_from_euler_degrees(euler)
    elif pose_profile == "side_on_motion":
        direction = [float(value) for value in motion_direction]
        tangent = normalize(
            [
                direction[index]
                - normal[index]
                * sum(direction[axis] * normal[axis] for axis in range(3))
                for index in range(3)
            ]
        )
        cylinder_axis = normalize(cross(normal, tangent))
        local_y = normal
        local_x = normalize(cross(local_y, cylinder_axis))
        quaternion = quaternion_wxyz_from_basis(local_x, local_y, cylinder_axis)
        euler = euler_degrees_from_quaternion_wxyz(quaternion)
        offset = float(size_m[0]) / 2.0 + float(clearance_m)
    else:
        raise ValueError(f"unsupported pose profile: {pose_profile}")
    contact_z = support_surface_height_m(support_geometry, x, y)
    contact = [float(x), float(y), contact_z]
    center = [contact[index] + normal[index] * offset for index in range(3)]
    return {
        "contact_point_m": [round(value, 6) for value in contact],
        "position_m": [round(value, 6) for value in center],
        "orientation_euler_degrees": [round(value, 6) for value in euler],
        "orientation_quaternion_wxyz": [
            round(value, 9) for value in quaternion
        ],
    }


def slope_tangent_velocity(support_geometry: dict[str, Any], speed_m_s: float, uphill: bool) -> list[float]:
    tangent = [float(value) for value in support_geometry["surface_frame"]["tangent_uphill"]]
    sign = 1.0 if uphill else -1.0
    return [round(sign * tangent[index] * float(speed_m_s), 6) for index in range(3)]
