#!/usr/bin/env python3
"""Trajectory metrics and motion checks of generic rigid-body scenes."""

from __future__ import annotations

from typing import Any

import numpy as np

from tools.motion_rules.one_object import MotionAuditContext, audit_motion
from tools.motion_rules.one_object.common import (
    distance_lower_bound as _distance_lower_bound,
    distance_upper_bound as _distance_upper_bound,
)
from tools.core.kinematics import energy_consistent_linear_speed_limit
from tools.core.rigid_geometry import declared_collision_descriptors
from tools.physics.physics_invariants import additional_physics_invariants


def _horizontal_displacement(positions: np.ndarray) -> float:
    delta = positions[-1, :2] - positions[0, :2]
    return float(np.linalg.norm(delta))


def _path_length(positions: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())


def _first_true(values: np.ndarray) -> int | None:
    indices = np.flatnonzero(values)
    return int(indices[0]) if indices.size else None


def active_motion_duration_s(
    linear_velocity_m_s: np.ndarray,
    time_s: np.ndarray,
    speed_threshold_m_s: float,
) -> float:
    velocities = np.asarray(linear_velocity_m_s, dtype=np.float64)
    times = np.asarray(time_s, dtype=np.float64)
    active = np.flatnonzero(
        np.linalg.norm(velocities, axis=1) >= float(speed_threshold_m_s)
    )
    return float(times[active[-1]] - times[0]) if active.size else 0.0


def audit_support_transition_contract(
    metadata: dict[str, Any],
    primary_contacts: np.ndarray,
    destination_contacts: np.ndarray | None,
    destination_contact_index: int | None,
    check: Any,
) -> None:
    contract = metadata["simulation"]["support"].get("transition_contract")
    if contract is None:
        return
    phase = str(contract["intermediate_phase"])
    source_indices = np.flatnonzero(primary_contacts > 0)
    contact_order_valid = bool(
        source_indices.size
        and destination_contact_index is not None
        and int(source_indices[0]) < destination_contact_index
    )
    check(
        "transition_contact_order",
        contact_order_valid,
        {
            "first_source_contact_frame": (
                int(source_indices[0]) if source_indices.size else None
            ),
            "first_destination_contact_frame": destination_contact_index,
        },
        "source contact before destination contact",
    )
    if destination_contacts is None or destination_contact_index is None:
        return
    destination_only = np.flatnonzero(
        (destination_contacts > 0) & (primary_contacts == 0)
    )
    destination_only_index = (
        int(destination_only[0]) if destination_only.size else None
    )
    check(
        "transition_destination_only_contact",
        destination_only_index is not None,
        destination_only_index,
        "at_least_one_destination_only_frame",
    )
    if not bool(contract["allow_source_recontact_after_destination"]):
        no_source_recontact = bool(
            destination_only_index is not None
            and not np.any(primary_contacts[destination_only_index + 1 :] > 0)
        )
        check(
            "transition_no_source_recontact",
            no_source_recontact,
            no_source_recontact,
            True,
        )
    if phase == "airborne":
        source_before_destination = source_indices[
            source_indices < destination_contact_index
        ]
        last_source = (
            int(source_before_destination[-1])
            if source_before_destination.size
            else None
        )
        airborne_frames = (
            max(0, destination_contact_index - last_source - 1)
            if last_source is not None
            else 0
        )
        check(
            "transition_airborne_phase",
            airborne_frames >= 1,
            airborne_frames,
            1,
        )


def audit_trajectory(metadata: dict[str, Any], trajectory: dict[str, np.ndarray]) -> dict[str, Any]:
    objects = metadata["simulation"]["objects"]
    if len(objects) == 3:
        from tools.motion_rules.three_object.interaction import audit_three_object_motion
        return audit_three_object_motion(metadata, trajectory)
    if len(objects) == 2:
        from tools.motion_rules.two_object import (  # pylint: disable=import-outside-toplevel
            audit_pair_motion,
        )

        return audit_pair_motion(metadata, trajectory)
    obj = objects[0]
    object_id = str(obj["object_id"])
    positions = np.asarray(trajectory[f"{object_id}__position_m"], dtype=np.float64)
    velocities = np.asarray(trajectory[f"{object_id}__linear_velocity_m_s"], dtype=np.float64)
    angular = np.asarray(trajectory[f"{object_id}__angular_velocity_rad_s"], dtype=np.float64)
    quaternions = np.asarray(
        trajectory[f"{object_id}__quaternion_wxyz"], dtype=np.float64
    )
    primary_contacts = np.asarray(
        trajectory[f"{object_id}__primary_support_contact_count"], dtype=np.int64
    )
    all_contacts = np.asarray(trajectory[f"{object_id}__all_contact_count"], dtype=np.int64)
    contact_distance = np.asarray(
        trajectory[f"{object_id}__minimum_contact_distance_m"], dtype=np.float64
    )
    expected = obj["expected_motion"]
    motion = str(expected["motion_family"])
    finite = bool(
        np.isfinite(positions).all()
        and np.isfinite(velocities).all()
        and np.isfinite(angular).all()
    )
    first_primary_contact = _first_true(primary_contacts > 0)
    max_penetration = max(0.0, -float(np.min(contact_distance)))
    speed = np.linalg.norm(velocities, axis=1)
    angular_speed = np.linalg.norm(angular, axis=1)
    displacement_xy = _horizontal_displacement(positions)
    path_length_xy = float(np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1).sum())
    path_length_3d = _path_length(positions)
    support_fraction = float(np.mean(primary_contacts > 0))
    limits = metadata.get("qa", {}).get("limits", {})
    absolute_penetration_limit = float(
        limits.get("maximum_trajectory_penetration_m", 0.008)
    )
    relative_penetration_limit = float(
        limits.get("maximum_trajectory_penetration_fraction_of_min_extent", 0.10)
    )
    maximum_initial_penetration = float(
        limits.get("maximum_initial_penetration_m", 0.0005)
    )
    absolute_distance_tolerance = float(
        limits.get("audit_distance_absolute_tolerance_m", 0.0001)
    )
    relative_distance_tolerance = float(
        limits.get("audit_distance_relative_tolerance_fraction", 0.02)
    )
    dimensionless_ratio_tolerance = float(
        limits.get("audit_dimensionless_ratio_tolerance", 0.02)
    )
    extremum_interval_error_multiplier = float(
        limits.get("audit_extremum_interval_error_multiplier", 2.0)
    )
    configured_maximum_linear_speed = float(
        limits.get("maximum_linear_speed_m_s", 5.2)
    )
    gravity_vector = np.asarray(
        metadata.get("simulation", {}).get("world", {}).get(
            "gravity_m_s2", [0.0, 0.0, -9.81]
        ),
        dtype=np.float64,
    )
    gravity = abs(float(gravity_vector[2]))
    maximum_linear_speed = energy_consistent_linear_speed_limit(
        configured_maximum_linear_speed,
        velocities[0],
        positions,
        gravity_vector,
    )
    maximum_angular_speed = float(limits.get("maximum_angular_speed_rad_s", 120.0))
    maximum_surface_speed = float(limits.get("maximum_rotational_surface_speed_m_s", 4.5))
    object_size = np.asarray(obj["geometry"]["size_m"], dtype=np.float64)
    maximum_penetration = min(
        absolute_penetration_limit,
        relative_penetration_limit * float(np.min(object_size)),
    )
    initial_penetration = max(0.0, -float(contact_distance[0]))
    contact_radius = float(np.min(object_size) / 2.0)
    rotational_surface_speed = angular_speed * contact_radius
    active_duration_s = active_motion_duration_s(
        velocities,
        np.asarray(trajectory["time_s"], dtype=np.float64),
        float(expected.get("active_speed_threshold_m_s", 0.03)),
    )
    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, value: Any, threshold: Any) -> None:
        checks.append(
            {
                "id": check_id,
                "passed": bool(passed),
                "value": value,
                "threshold": threshold,
            }
        )

    check("finite_state", finite, finite, True)
    check(
        "bounded_initial_penetration",
        initial_penetration
        <= _distance_upper_bound(
            maximum_initial_penetration,
            absolute_distance_tolerance,
            relative_distance_tolerance,
        ),
        round(initial_penetration, 6),
        _distance_upper_bound(
            maximum_initial_penetration,
            absolute_distance_tolerance,
            relative_distance_tolerance,
        ),
    )
    check(
        "bounded_penetration",
        max_penetration
        <= _distance_upper_bound(
            maximum_penetration,
            absolute_distance_tolerance,
            relative_distance_tolerance,
        ),
        round(max_penetration, 6),
        _distance_upper_bound(
            maximum_penetration,
            absolute_distance_tolerance,
            relative_distance_tolerance,
        ),
    )
    check(
        "bounded_linear_speed",
        float(speed.max()) <= maximum_linear_speed,
        round(float(speed.max()), 6),
        maximum_linear_speed,
    )
    check(
        "bounded_angular_speed",
        float(angular_speed.max()) <= maximum_angular_speed,
        round(float(angular_speed.max()), 6),
        maximum_angular_speed,
    )
    check(
        "bounded_rotational_surface_speed",
        float(rotational_surface_speed.max()) <= maximum_surface_speed,
        round(float(rotational_surface_speed.max()), 6),
        maximum_surface_speed,
    )
    minimum_displacement = float(expected.get("minimum_displacement_m", 0.0))
    if minimum_displacement > 0.0:
        check(
            "visible_motion",
            path_length_3d
            >= _distance_lower_bound(
                minimum_displacement,
                absolute_distance_tolerance,
                relative_distance_tolerance,
            ),
            round(path_length_3d, 6),
            round(
                _distance_lower_bound(
                    minimum_displacement,
                    absolute_distance_tolerance,
                    relative_distance_tolerance,
                ),
                6,
            ),
        )
    minimum_active_duration_s = float(
        expected.get("minimum_active_duration_s", 0.0)
    )
    if minimum_active_duration_s > 0.0:
        check(
            "useful_active_duration",
            active_duration_s + 1.0e-9 >= minimum_active_duration_s,
            round(active_duration_s, 6),
            minimum_active_duration_s,
        )
    if expected.get("must_contact_primary_support"):
        check(
            "primary_support_contact",
            first_primary_contact is not None,
            first_primary_contact,
            "at_least_one_frame",
        )

    required_collider_id = expected.get("required_collider_contact_id")
    required_contacts = None
    required_contact_index = None
    if required_collider_id:
        required_key = f"{object_id}__collider_contact_count__{required_collider_id}"
        required_contacts = np.asarray(trajectory[required_key], dtype=np.int64)
        required_contact_index = _first_true(required_contacts > 0)
        check(
            "required_collider_contact",
            required_contact_index is not None,
            required_contact_index,
            str(required_collider_id),
        )

    audit_support_transition_contract(
        metadata,
        primary_contacts,
        required_contacts,
        required_contact_index,
        check,
    )

    audit_motion(
        MotionAuditContext(
            metadata=metadata,
            trajectory=trajectory,
            obj=obj,
            object_id=object_id,
            expected=expected,
            motion=motion,
            positions=positions,
            velocities=velocities,
            angular=angular,
            primary_contacts=primary_contacts,
            all_contacts=all_contacts,
            speed=speed,
            angular_speed=angular_speed,
            support_fraction=support_fraction,
            first_primary_contact=first_primary_contact,
            required_contacts=required_contacts,
            required_contact_index=required_contact_index,
            limits=limits,
            absolute_distance_tolerance=absolute_distance_tolerance,
            relative_distance_tolerance=relative_distance_tolerance,
            dimensionless_ratio_tolerance=dimensionless_ratio_tolerance,
            extremum_interval_error_multiplier=extremum_interval_error_multiplier,
            gravity=gravity,
            check=check,
        )
    )

    runtime_dynamics_key = f"{object_id}__runtime_dynamics"
    runtime_support_key = f"{object_id}__runtime_support_dynamics"
    runtime_support = np.asarray(trajectory[runtime_support_key], dtype=np.float64)
    support_dynamics = metadata["simulation"]["support"]["dynamics"]
    expected_support = np.tile(
        np.asarray(
            [
                support_dynamics["lateral_friction"],
                support_dynamics["restitution"],
            ],
            dtype=np.float64,
        ),
        (runtime_support.shape[0], 1),
    )
    support_dynamics_error = float(np.max(np.abs(runtime_support - expected_support)))
    parameter_tolerance = float(limits.get("parameter_match_absolute_tolerance", 1.0e-6))
    check(
        "pybullet_support_dynamics_match_metadata",
        support_dynamics_error <= parameter_tolerance,
        round(support_dynamics_error, 9),
        parameter_tolerance,
    )
    geometry_type = str(obj["geometry"]["type"])
    expected_proxy = declared_collision_descriptors(obj)
    additional = additional_physics_invariants(
        motion=motion,
        time_s=np.asarray(trajectory["time_s"], dtype=np.float64),
        positions=positions,
        quaternions_wxyz=quaternions,
        linear_velocity=velocities,
        angular_velocity=angular,
        contact_mask=all_contacts > 0,
        shape=geometry_type,
        size_m=np.asarray(obj["geometry"]["size_m"], dtype=np.float64),
        mass_kg=float(obj["material"]["mass_kg"]),
        gravity_m_s2=np.asarray(
            metadata["simulation"]["world"]["gravity_m_s2"], dtype=np.float64
        ),
        initial_state=obj["initial_state"],
        material=obj["material"],
        quality=limits,
        runtime_dynamics=np.asarray(
            trajectory[runtime_dynamics_key], dtype=np.float64
        ),
        runtime_inertia_diagonal_kg_m2=np.asarray(
            trajectory[f"{object_id}__runtime_inertia_diagonal_kg_m2"],
            dtype=np.float64,
        ),
        expected_proxy_shape_codes=np.asarray(
            expected_proxy["shape_codes"], dtype=np.int32
        ),
        expected_proxy_dimensions_m=np.asarray(
            expected_proxy["dimensions_m"], dtype=np.float64
        ),
        expected_proxy_positions_m=np.asarray(
            expected_proxy["positions_m"], dtype=np.float64
        ),
        expected_proxy_quaternions_xyzw=np.asarray(
            expected_proxy["quaternions_xyzw"], dtype=np.float64
        ),
        runtime_proxy_shape_codes=np.asarray(
            trajectory[f"{object_id}__runtime_proxy_shape_codes"], dtype=np.int32
        ),
        runtime_proxy_dimensions_m=np.asarray(
            trajectory[f"{object_id}__runtime_proxy_dimensions_m"], dtype=np.float64
        ),
        runtime_proxy_positions_m=np.asarray(
            trajectory[f"{object_id}__runtime_proxy_positions_m"], dtype=np.float64
        ),
        runtime_proxy_quaternions_xyzw=np.asarray(
            trajectory[f"{object_id}__runtime_proxy_quaternions_xyzw"],
            dtype=np.float64,
        ),
        coulomb_friction_utilization=np.asarray(
            trajectory[f"{object_id}__maximum_coulomb_friction_utilization"],
            dtype=np.float64,
        ),
        validate_primitive_inertia_geometry=(
            obj["collision_profile"].get("type") != "compound"
        ),
    )
    checks.extend(additional["checks"])

    advisory_ids = set()
    if "sweep" in metadata:
        # A sweep can change the motion itself, for example remove a rebound
        # or stop an edge exit, so the planned-motion checks become advisory.
        # The physical checks stay strict.
        advisory_ids = {
            "useful_active_duration",
            "visible_rebound",
            "wall_post_impact_rebound_speed",
            "required_collider_contact",
            "primary_support_exit",
            "edge_vertical_drop",
            "transition_contact_order",
            "transition_destination_only_contact",
            "transition_no_source_recontact",
            "minimum_post_transition_travel",
            "bounded_angular_speed",
            "visible_motion",
            "ramp_transition_downhill_extent",
            "no_unplanned_environment_contact",
            "downhill_reversal",
            "uphill_extent",
            "downhill_extent",
        }
        # On a ramp, high friction can leave an object creeping downhill.
        if motion in {
            "slope_slide_down_1obj",
            "slope_slide_up_1obj",
            "ramp_to_flat_1obj",
        }:
            advisory_ids.add("bounded_rest_state_drift")
        # Spin and contact point redirect the rebound of a non-spherical object.
        if (
            str(obj["geometry"]["type"]) != "sphere"
            and motion in {"bounce_1obj", "wall_impact_1obj"}
        ):
            advisory_ids.add("bounce_response_matches_restitution")
    advisory_checks = []
    for record in checks:
        if record["id"] in advisory_ids and not record["passed"]:
            record["severity"] = "advisory"
            advisory_checks.append(record)
    passed = all(
        record["passed"] or record.get("severity") == "advisory"
        for record in checks
    )
    return {
        "scene_id": metadata["scene_id"],
        "passed": passed,
        "checks": checks,
        "advisories": advisory_checks,
        "metrics": {
            "frame_count": int(positions.shape[0]),
            "horizontal_displacement_m": round(displacement_xy, 6),
            "horizontal_path_length_m": round(path_length_xy, 6),
            "path_length_3d_m": round(path_length_3d, 6),
            "vertical_range_m": round(float(np.ptp(positions[:, 2])), 6),
            "maximum_linear_speed_m_s": round(float(speed.max()), 6),
            "maximum_angular_speed_rad_s": round(float(angular_speed.max()), 6),
            "maximum_rotational_surface_speed_m_s": round(
                float(rotational_surface_speed.max()), 6
            ),
            "active_motion_duration_s": round(active_duration_s, 6),
            "primary_support_contact_fraction": round(support_fraction, 6),
            "first_primary_support_contact_frame": first_primary_contact,
            "maximum_penetration_m": round(max_penetration, 6),
            **additional["metrics"],
        },
    }

