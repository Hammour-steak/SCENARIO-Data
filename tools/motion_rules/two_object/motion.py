"""Initial states of the two-object motions."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from tools.core.rigid_geometry import (
    object_contact_offset_m,
    pose_on_support,
    sphere_primitive_center_distance_m,
    upright_footprint_half_extents_m,
    upright_pair_center_distance_m,
)


_NUMERICAL_EPSILON = 1.0e-8
_SUPPORT_EDGE_MARGIN_M = 0.02


def _object_geometry(
    objects: list[dict[str, Any]], shape_contract: dict[str, Any]
) -> list[dict[str, Any]]:
    by_geometry = {
        str(record["geometry_type"]): record
        for record in shape_contract["families"]
    }
    result = []
    for obj in objects:
        geometry = obj["geometry"]
        shape = str(geometry["type"])
        family = by_geometry[shape]
        dimensions = [float(value) for value in geometry["size_m"]]
        result.append(
            {
                "shape": shape,
                "size_m": dimensions,
                "support_offset_m": object_contact_offset_m(shape, dimensions),
                "footprint_half_extents_m": upright_footprint_half_extents_m(
                    shape, dimensions
                ),
                "stable_pose_profile": str(family["stable_pose_profile"]),
                "supported_motion_mode": str(family["supported_motion_mode"]),
            }
        )
    return result


def _support_center(bounds: dict[str, Any]) -> np.ndarray:
    """Return the placement center of the safe support region."""

    return np.asarray(
        [
            0.5 * (float(bounds["x"][0]) + float(bounds["x"][1])),
            0.5 * (float(bounds["y"][0]) + float(bounds["y"][1])),
        ],
        dtype=np.float64,
    )


def _support_frame(
    support: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the topology's longitudinal, lateral, and normal motion frame."""

    frame = support["surface_frame"]
    tangent_cross = np.asarray(frame["tangent_cross"], dtype=np.float64)
    tangent_uphill = np.asarray(frame["tangent_uphill"], dtype=np.float64)
    normal = np.asarray(frame["normal"], dtype=np.float64)
    if str(support.get("support_shape")) == "inclined_ramp":
        # Longitudinal two-object motion follows the slope axis. Negating
        # the cross-slope tangent keeps the motion frame right-handed.
        return tangent_uphill, -tangent_cross, normal
    return tangent_cross, tangent_uphill, normal


def _world_vectors(
    local_vectors: np.ndarray,
    support_frame: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Map [longitudinal, lateral, normal] components into world space."""

    basis = np.stack(support_frame, axis=1)
    return np.asarray(local_vectors, dtype=np.float64) @ basis.T


def interaction_approach_axis(
    intent: dict[str, Any], support: dict[str, Any]
) -> np.ndarray:
    """Return the world-space approach axis of an interaction."""

    layout = str(intent["layout"])
    local_velocities = np.asarray(intent["linear_velocity_m_s"], dtype=np.float64)
    support_frame = _support_frame(support)
    if layout == "planned_supported_contact":
        relative = local_velocities[0, :2] - local_velocities[1, :2]
        speed = float(np.linalg.norm(relative))
        angle = math.asin(float(intent["impact_offset_ratio"]))
        central = relative / speed
        contact = np.asarray(
            [
                math.cos(angle) * central[0]
                - math.sin(angle) * central[1],
                math.sin(angle) * central[0]
                + math.cos(angle) * central[1],
                0.0,
            ],
            dtype=np.float64,
        )
        return _world_vectors(contact[None, :], support_frame)[0]
    if layout == "ballistic_airborne_contact":
        elevation = math.radians(float(intent["contact_elevation_degrees"]))
        return np.asarray(
            [math.cos(elevation), 0.0, -math.sin(elevation)],
            dtype=np.float64,
        )
    velocities = _world_vectors(local_velocities, support_frame)
    relative = velocities[0] - velocities[1]
    return relative / float(np.linalg.norm(relative))


def _motion_xy_from_support_xy(
    support_xy: np.ndarray, support: dict[str, Any]
) -> np.ndarray:
    """Convert canonical support x/y into longitudinal/lateral coordinates."""

    values = np.asarray(support_xy, dtype=np.float64)
    if str(support.get("support_shape")) != "inclined_ramp":
        return values.copy()
    longitudinal, lateral, _ = _support_frame(support)
    horizontal_basis = np.stack(
        [longitudinal[:2], lateral[:2]], axis=1
    )
    return values @ np.linalg.inv(horizontal_basis).T


def _support_xy_from_motion_xy(
    motion_xy: np.ndarray, support: dict[str, Any]
) -> np.ndarray:
    """Convert longitudinal/lateral coordinates into canonical support x/y."""

    values = np.asarray(motion_xy, dtype=np.float64)
    if str(support.get("support_shape")) != "inclined_ramp":
        return values.copy()
    longitudinal, lateral, _ = _support_frame(support)
    horizontal_basis = np.stack(
        [longitudinal[:2], lateral[:2]], axis=1
    )
    return values @ horizontal_basis.T


def _supported_poses(
    support: dict[str, Any],
    geometry: list[dict[str, Any]],
    positions_xy: np.ndarray,
    clearance_m: float,
) -> tuple[np.ndarray, list[list[float]]]:
    """Place upright primitives on the declared finite support surface."""

    if abs(float(support["surface_frame"]["slope_angle_degrees"])) <= 1.0e-8:
        surface_z = float(support["surface_center_z_m"])
        positions = np.asarray(
            [
                [
                    float(position[0]),
                    float(position[1]),
                    surface_z + float(record["support_offset_m"]) + clearance_m,
                ]
                for record, position in zip(geometry, positions_xy, strict=True)
            ],
            dtype=np.float64,
        )
        return positions, [[1.0, 0.0, 0.0, 0.0] for _ in geometry]
    poses = [
        pose_on_support(
            support,
            str(record["shape"]),
            list(record["size_m"]),
            float(position[0]),
            float(position[1]),
            0.0,
            clearance_m,
            pose_profile=str(record["stable_pose_profile"]),
        )
        for record, position in zip(geometry, positions_xy, strict=True)
    ]
    return (
        np.asarray([pose["position_m"] for pose in poses], dtype=np.float64),
        [list(pose["orientation_quaternion_wxyz"]) for pose in poses],
    )


def _flat_supported_positions_z(
    support: dict[str, Any], geometry: list[dict[str, Any]], clearance_m: float
) -> list[float]:
    """Return supported center heights on flat supports."""

    surface_z = float(support["surface_center_z_m"])
    return [
        surface_z + float(record["support_offset_m"]) + clearance_m
        for record in geometry
    ]


def _planned_supported_contact(
    center: np.ndarray,
    geometry: list[dict[str, Any]],
    velocities: np.ndarray,
    intent: dict[str, Any],
    deceleration_m_s2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    contact_time = float(intent["contact_time_s"])
    relative_approach = velocities[0, :2] - velocities[1, :2]
    approach_speed = float(np.linalg.norm(relative_approach))
    central_normal = relative_approach / approach_speed
    angle = math.asin(float(intent["impact_offset_ratio"]))
    rotation = np.asarray(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
        dtype=np.float64,
    )
    contact_normal = rotation @ central_normal
    center_distance = upright_pair_center_distance_m(
        str(geometry[0]["shape"]),
        list(geometry[0]["size_m"]),
        str(geometry[1]["shape"]),
        list(geometry[1]["size_m"]),
        contact_normal.tolist(),
    )
    displacements = _supported_displacements(
        velocities[:, :2], contact_time, deceleration_m_s2
    )
    initial_delta = center_distance * contact_normal + (
        displacements[0] - displacements[1]
    )
    positions_xy = np.stack(
        [center - 0.5 * initial_delta, center + 0.5 * initial_delta]
    )
    return (
        positions_xy,
        np.asarray(
            [contact_normal[0], contact_normal[1], 0.0], dtype=np.float64
        ),
        displacements,
    )


def _supported_displacements(
    velocities_xy: np.ndarray,
    duration_s: float,
    deceleration_m_s2: float,
) -> np.ndarray:
    """Predict free supported travel under the declared Coulomb friction."""

    result = np.zeros_like(velocities_xy, dtype=np.float64)
    for index, velocity in enumerate(velocities_xy):
        speed = float(np.linalg.norm(velocity))
        if speed <= _NUMERICAL_EPSILON:
            continue
        if deceleration_m_s2 <= _NUMERICAL_EPSILON:
            travel = speed * duration_s
        else:
            travel_time = min(duration_s, speed / deceleration_m_s2)
            travel = (
                speed * travel_time
                - 0.5 * deceleration_m_s2 * travel_time**2
            )
        result[index] = velocity * (travel / speed)
    return result


def _ballistic_airborne_contact(
    scene: dict[str, Any],
    center: np.ndarray,
    support_z: list[float],
    geometry: list[dict[str, Any]],
    velocities: np.ndarray,
    intent: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    contact_time = float(intent["contact_time_s"])
    elevation = math.radians(float(intent["contact_elevation_degrees"]))
    contact_normal = np.asarray(
        [math.cos(elevation), 0.0, -math.sin(elevation)],
        dtype=np.float64,
    )
    object_b_initial = np.asarray(
        [center[0], center[1], support_z[1]], dtype=np.float64
    )
    object_b_contact = object_b_initial + velocities[1] * contact_time
    center_distance = sphere_primitive_center_distance_m(
        list(geometry[0]["size_m"]),
        str(geometry[1]["shape"]),
        list(geometry[1]["size_m"]),
        contact_normal.tolist(),
    )
    object_a_contact = object_b_contact - center_distance * contact_normal
    gravity = np.asarray(
        scene["simulation"]["world"]["gravity_m_s2"], dtype=np.float64
    )
    object_a_initial = (
        object_a_contact
        - velocities[0] * contact_time
        - 0.5 * gravity * contact_time**2
    )
    positions = np.stack([object_a_initial, object_b_initial])
    return positions, contact_normal


def _ballistic_airborne_pair_contact(
    scene: dict[str, Any],
    center: np.ndarray,
    geometry: list[dict[str, Any]],
    velocities: np.ndarray,
    intent: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    contact_time = float(intent["contact_time_s"])
    contact_height = float(intent["contact_center_height_above_support_m"])
    relative_approach = velocities[0] - velocities[1]
    approach_speed = float(np.linalg.norm(relative_approach))
    contact_normal = relative_approach / approach_speed
    center_distance = sphere_primitive_center_distance_m(
        list(geometry[0]["size_m"]),
        "sphere",
        list(geometry[1]["size_m"]),
        contact_normal.tolist(),
    )
    support_surface_z = float(
        scene["simulation"]["support"]["surface_center_z_m"]
    )
    contact_center = np.asarray(
        [center[0], center[1], support_surface_z + contact_height],
        dtype=np.float64,
    )
    contact_positions = np.stack(
        [
            contact_center - 0.5 * center_distance * contact_normal,
            contact_center + 0.5 * center_distance * contact_normal,
        ]
    )
    gravity = np.asarray(
        scene["simulation"]["world"]["gravity_m_s2"], dtype=np.float64
    )
    initial_positions = (
        contact_positions
        - velocities * contact_time
        - 0.5 * gravity[None, :] * contact_time**2
    )
    return initial_positions, contact_normal


def _parallel_supported_independent(
    center: np.ndarray,
    support_z: list[float],
    geometry: list[dict[str, Any]],
    intent: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    offsets_x = [float(value) for value in intent["initial_x_offset_m"]]
    clearance = float(intent["lateral_clearance_m"])
    separation_y = sum(
        float(record["footprint_half_extents_m"][1]) for record in geometry
    ) + clearance
    positions = np.asarray(
        [
            [center[0] + offsets_x[0], center[1] - 0.5 * separation_y, support_z[0]],
            [center[0] + offsets_x[1], center[1] + 0.5 * separation_y, support_z[1]],
        ],
        dtype=np.float64,
    )
    return positions, np.asarray([1.0, 0.0, 0.0], dtype=np.float64)


def _separated_airborne_supported_independent(
    center: np.ndarray,
    support_z: list[float],
    geometry: list[dict[str, Any]],
    intent: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    height = float(intent["airborne_surface_gap_m"])
    clearance = float(intent["lateral_clearance_m"])
    separation_y = sum(
        float(record["footprint_half_extents_m"][1]) for record in geometry
    ) + clearance
    positions = np.asarray(
        [
            [center[0], center[1] - 0.5 * separation_y, support_z[0] + height],
            [center[0], center[1] + 0.5 * separation_y, support_z[1]],
        ],
        dtype=np.float64,
    )
    return positions, np.asarray([0.0, 1.0, 0.0], dtype=np.float64)


def _inside_support(
    positions: np.ndarray,
    geometry: list[dict[str, Any]],
    bounds: dict[str, Any],
) -> None:
    for index, position in enumerate(positions):
        half_x, half_y = geometry[index]["footprint_half_extents_m"]
        if (
            position[0]
            < float(bounds["x"][0]) + half_x + _SUPPORT_EDGE_MARGIN_M
            or position[0]
            > float(bounds["x"][1]) - half_x - _SUPPORT_EDGE_MARGIN_M
            or position[1]
            < float(bounds["y"][0]) + half_y + _SUPPORT_EDGE_MARGIN_M
            or position[1]
            > float(bounds["y"][1]) - half_y - _SUPPORT_EDGE_MARGIN_M
        ):
            raise ValueError("host support is too small for the two-object layout")


def _trajectory_angle_degrees(velocities: np.ndarray) -> float | None:
    speeds = np.linalg.norm(velocities[:, :2], axis=1)
    if bool(np.any(speeds <= _NUMERICAL_EPSILON)):
        return None
    cosine = float(
        np.clip(
            velocities[0, :2] @ velocities[1, :2] / (speeds[0] * speeds[1]),
            -1.0,
            1.0,
        )
    )
    return round(math.degrees(math.acos(cosine)), 6)


def apply_two_object_motion(
    pair_scene: dict[str, Any],
    shape_contract: dict[str, Any],
    shared: dict[str, Any],
    observation: dict[str, Any],
    view_family: dict[str, Any],
    intent: dict[str, Any],
) -> dict[str, Any]:
    """Apply one declared initial-state intent without prescribing its outcome."""

    layout = str(intent["layout"])
    scene = copy.deepcopy(pair_scene)
    objects = scene["simulation"]["objects"]
    object_ids = [str(obj["object_id"]) for obj in objects]
    geometry = _object_geometry(objects, shape_contract)
    support = scene["simulation"]["support"]
    support_frame = _support_frame(support)
    bounds = support["safe_surface_bounds"]
    support_center = _support_center(bounds)
    motion_center = _motion_xy_from_support_xy(support_center, support)
    support_clearance = float(shared["initial_support_clearance_m"])
    local_velocities = np.asarray(intent["linear_velocity_m_s"], dtype=np.float64)
    object_motions = [str(value) for value in intent["object_motions"]]
    velocities = _world_vectors(local_velocities, support_frame)
    orientations = [[1.0, 0.0, 0.0, 0.0] for _ in objects]

    if layout == "planned_supported_contact":
        gravity_magnitude = float(
            np.linalg.norm(scene["simulation"]["world"]["gravity_m_s2"])
        )
        supported_deceleration = (
            float(shared["contact_friction"]) * gravity_magnitude
        )
        positions_xy, approach_axis, supported_displacements = (
            _planned_supported_contact(
                motion_center,
                geometry,
                local_velocities,
                intent,
                supported_deceleration,
            )
        )
        planned_contact_xy = positions_xy + supported_displacements
        path_xy = np.vstack([positions_xy, planned_contact_xy])
        envelope_center = 0.5 * (path_xy.min(axis=0) + path_xy.max(axis=0))
        translation = motion_center - envelope_center
        positions_xy += translation
        planned_contact_xy += translation
        support_positions_xy = _support_xy_from_motion_xy(positions_xy, support)
        support_contact_xy = _support_xy_from_motion_xy(
            planned_contact_xy, support
        )
        _inside_support(support_positions_xy, geometry, bounds)
        _inside_support(support_contact_xy, geometry, bounds)
        positions, orientations = _supported_poses(
            support, geometry, support_positions_xy, support_clearance
        )
        approach_axis = _world_vectors(approach_axis[None, :], support_frame)[0]
    elif layout == "ballistic_airborne_contact":
        support_z = _flat_supported_positions_z(
            support, geometry, support_clearance
        )
        positions, approach_axis = _ballistic_airborne_contact(
            scene, support_center, support_z, geometry, velocities, intent
        )
    elif layout == "ballistic_airborne_pair_contact":
        positions, approach_axis = _ballistic_airborne_pair_contact(
            scene, support_center, geometry, velocities, intent
        )
    elif layout == "parallel_supported_independent":
        support_z = [0.0, 0.0]
        positions_xy3, approach_axis = _parallel_supported_independent(
            motion_center, support_z, geometry, intent
        )
        positions_xy = positions_xy3[:, :2]
        support_positions_xy = _support_xy_from_motion_xy(positions_xy, support)
        _inside_support(support_positions_xy, geometry, bounds)
        positions, orientations = _supported_poses(
            support, geometry, support_positions_xy, support_clearance
        )
        approach_axis = _world_vectors(approach_axis[None, :], support_frame)[0]
    else:
        support_z = _flat_supported_positions_z(
            support, geometry, support_clearance
        )
        positions, approach_axis = _separated_airborne_supported_independent(
            support_center, support_z, geometry, intent
        )
    if layout in {"ballistic_airborne_contact", "ballistic_airborne_pair_contact"}:
        contact_time = float(intent["contact_time_s"])
        planned_contact_positions = positions + velocities * contact_time
        if layout == "ballistic_airborne_contact":
            gravity = np.asarray(
                scene["simulation"]["world"]["gravity_m_s2"],
                dtype=np.float64,
            )
            planned_contact_positions[0] += 0.5 * gravity * contact_time**2
        elif layout == "ballistic_airborne_pair_contact":
            gravity = np.asarray(
                scene["simulation"]["world"]["gravity_m_s2"],
                dtype=np.float64,
            )
            planned_contact_positions += 0.5 * gravity[None, :] * contact_time**2
        path_xy = np.vstack(
            [positions[:, :2], planned_contact_positions[:, :2]]
        )
        envelope_center = 0.5 * (path_xy.min(axis=0) + path_xy.max(axis=0))
        translation = support_center - envelope_center
        positions[:, :2] += translation
        planned_contact_positions[:, :2] += translation
        _inside_support(positions, geometry, bounds)
        _inside_support(planned_contact_positions, geometry, bounds)
    elif layout == "separated_airborne_supported_independent":
        _inside_support(positions, geometry, bounds)

    if str(intent["interaction_class"]) == "interacting":
        approach_axis = interaction_approach_axis(intent, support)

    contact_friction = float(shared["contact_friction"])
    contact_restitution = float(shared["contact_restitution"])
    minimum_support_fraction = float(shared["minimum_support_contact_fraction"])
    minimum_displacements = [float(value) for value in intent["minimum_displacement_m"]]
    supported_by_regime = {
        "supported_supported": [True, True],
        "airborne_supported": [False, True],
        "airborne_airborne": [False, False],
    }
    supported = supported_by_regime[str(intent["kinematic_regime"])]

    interaction_class = str(intent["interaction_class"])
    contact_requirement = (
        "must_contact" if interaction_class == "interacting" else "must_not_contact"
    )
    for index, obj in enumerate(objects):
        material = copy.deepcopy(obj["material"])
        material["contact_friction"] = contact_friction
        material["contact_restitution"] = contact_restitution
        obj["material"] = material
        velocity = velocities[index]
        rolling = (
            supported[index]
            and geometry[index]["supported_motion_mode"] == "rolling"
        )
        angular = (
            np.cross(support_frame[2], velocity)
            / float(geometry[index]["support_offset_m"])
            if rolling
            else np.zeros(3, dtype=np.float64)
        )
        obj["initial_state"] = {
            "pose_profile": (
                str(geometry[index]["stable_pose_profile"])
                if supported[index]
                else "airborne"
            ),
            "position_m": positions[index].tolist(),
            "orientation_quaternion_wxyz": orientations[index],
            "linear_velocity_m_s": velocity.tolist(),
            "angular_velocity_rad_s": angular.tolist(),
        }
        expected = {
            "motion_family": object_motions[index],
            "contact_mode": (
                "supported_pair_motion" if supported[index] else "airborne_pair_motion"
            ),
            "must_contact_primary_support": supported[index],
            "minimum_displacement_m": minimum_displacements[index],
            "minimum_support_contact_fraction": (
                minimum_support_fraction
                if supported[index] and interaction_class == "independent"
                else 0.0
            ),
        }
        relation_key = (
            "required_object_contact_id"
            if interaction_class == "interacting"
            else "forbidden_object_contact_id"
        )
        expected[relation_key] = object_ids[1 - index]
        obj["expected_motion"] = expected

    motion_id = str(intent["id"])
    scene["scene_id"] = f"{scene['scene_id']}__{motion_id}"
    scene["semantic_sampling"]["five_dimensions"]["motion"] = {
        "family": motion_id,
        "subtype": layout,
        "interaction_class": interaction_class,
        "kinematic_regime": str(intent["kinematic_regime"]),
        "object_motions": dict(zip(object_ids, object_motions)),
        "trajectory_angle_degrees": _trajectory_angle_degrees(velocities),
        "impact_offset_ratio": float(intent.get("impact_offset_ratio", 0.0)),
    }
    observation_fields = copy.deepcopy(observation)
    observation_fields.pop("schema_version")
    fallback_views = observation_fields.pop("fallback_view_families", [])
    scene["simulation"]["interaction"] = {
        "schema_version": "scenario_two_object_interaction",
        "type": (
            "pairwise_collision"
            if interaction_class == "interacting"
            else "pairwise_independent"
        ),
        "interaction_class": interaction_class,
        "motion_pattern": motion_id,
        "kinematic_regime": str(intent["kinematic_regime"]),
        "contact_requirement": contact_requirement,
        "object_ids": object_ids,
        "approach_axis_xyz": approach_axis.tolist(),
        "impact_offset_ratio": float(intent.get("impact_offset_ratio", 0.0)),
        "camera_view_family_id": str(view_family["id"]),
        "camera_relative_azimuth_degrees": float(
            view_family["relative_azimuth_degrees"]
        ),
        "preferred_camera_elevation_degrees": float(
            view_family["preferred_elevation_degrees"]
        ),
        "minimum_camera_elevation_degrees": float(
            view_family["minimum_elevation_degrees"]
        ),
        "maximum_camera_elevation_degrees": float(
            view_family["maximum_elevation_degrees"]
        ),
        **copy.deepcopy(shared["interaction_audit"]),
        **observation_fields,
    }
    envelope_margin = float(observation["full_motion_envelope_margin_ndc"])
    maximum_envelope_span = 1.0 - 2.0 * envelope_margin
    structure_context = {
        "inclined_ramp": "inclined_surface",
        "rectangular_slab": "horizontal_surface",
    }[str(support.get("support_shape"))]
    scene["camera_request"] = {
        "schema_version": "scenario_two_object_camera_request",
        "profile": str(observation["solver_profile_template_id"]),
        "observation": {
            "version": "scenario_two_object_camera_observation_request",
            "intent": "joint_full_motion_envelope",
            "focus_event": {"type": "fraction", "fraction": 1.0},
            "structure_context": structure_context,
            "preferred_object_span_ndc": float(
                observation["preferred_full_motion_envelope_span_ndc"]
            ),
            "minimum_median_object_span_ndc": float(
                observation["minimum_per_object_median_span_ndc"]
            ),
            "minimum_anchor_visible_fraction": float(
                observation["minimum_support_anchor_visible_fraction"]
            ),
            "minimum_anchor_unoccluded_fraction": float(
                observation["minimum_support_anchor_unoccluded_fraction"]
            ),
        },
        "focal_length_mm": float(observation["focal_length_mm"]),
        "minimum_full_trajectory_center_visible_fraction": float(
            observation["minimum_full_motion_center_visible_fraction"]
        ),
        "minimum_primary_trajectory_center_visible_fraction": 1.0,
        "full_trajectory_camera_target_blend": 1.0,
        "minimum_initial_object_span_ndc": float(
            observation["minimum_per_object_median_span_ndc"]
        ),
        "minimum_initial_object_visible_fraction": 1.0,
        "initial_object_center_margin_ndc": envelope_margin,
        "initial_object_corner_margin_ndc": envelope_margin,
        "maximum_initial_object_span_ndc": maximum_envelope_span,
        "minimum_support_context_visible_fraction": float(
            observation["minimum_support_context_visible_fraction"]
        ),
        "minimum_primary_trajectory_unoccluded_fraction": 0.0,
        "minimum_full_trajectory_unoccluded_fraction": 0.0,
        "minimum_camera_distance_floor_m": float(
            observation["minimum_camera_distance_m"]
        ),
        "minimum_camera_distance_offset_m": 0.0,
        "minimum_camera_distance_support_diagonal_scale": 0.0,
        "preferred_camera_distance_offset_m": 0.20,
        "camera_distance_penalty_weight": 0.08,
        "maximum_camera_distance_above_minimum_m": float(
            observation["maximum_camera_distance_above_minimum_m"]
        ),
        "minimum_camera_elevation_degrees": float(
            view_family["minimum_elevation_degrees"]
        ),
        "maximum_camera_elevation_degrees": float(
            view_family["maximum_elevation_degrees"]
        ),
        "soft_maximum_focus_span_ndc": float(
            observation["preferred_full_motion_envelope_span_ndc"]
        ),
        "maximum_focus_span_ndc": maximum_envelope_span,
        "focus_span_penalty_weight": 0.12,
        "maximum_camera_distance_m": float(
            observation["maximum_camera_distance_m"]
        ),
    }
    if fallback_views:
        scene["camera_request"]["fallback_view_families"] = fallback_views
    request = scene["camera_request"]
    scene["semantic_sampling"]["five_dimensions"]["camera_observation"] = {
        "camera_profile": request["profile"],
        "observation_intent": request["observation"]["intent"],
        "structure_context": request["observation"]["structure_context"],
    }
    return scene
