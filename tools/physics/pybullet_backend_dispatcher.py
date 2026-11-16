#!/usr/bin/env python3
"""Dispatch a resolved scene to its PyBullet adapter."""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from tools.core.schema import schema_value
from tools.core.json_io import write_json_atomic as write_json
from tools.physics.generate_billiards_scene import simulate as simulate_billiards
from tools.physics.generate_marble_run_scene import simulate as simulate_marble_run
from tools.physics.generate_passive_pinball_scene import simulate as simulate_passive_pinball
from tools.physics.resolved_simulation_scene import (
    compile_resolved_scene, TWO_OBJECT_MATERIAL_EXTRAS,
)
from tools.physics.asset_proxy_simulation import simulate_scene as simulate_asset_proxy
from tools.physics.simulate_pybullet_rigid import simulate as simulate_generic_rigid
from tools.physics.two_object_specialized_simulation import (
    simulate_two_object_specialized,
)
from tools.physics.three_object_specialized_simulation import simulate_three_object_specialized
from tools.physics.solver_configuration import TWO_OBJECT_ADAPTERS, SPECIALIZED_SPHERE_ADAPTERS

TRAJECTORY_LAYOUT_VERSION = "scenario_object_trajectory"


def write_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.stem}.tmp-{os.getpid()}-{time.time_ns()}.npz"
    )
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _xyzw_to_wxyz(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values[..., [3, 0, 1, 2]]


def _generic(scene: dict[str, Any], *, root: Path = Path(__file__).resolve().parents[2]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    source = copy.deepcopy(scene["source_metadata"])
    source_objects = source["simulation"]["objects"]
    for source_object, resolved_object in zip(source_objects, scene["objects"]):
        source_object["material"].update(copy.deepcopy(resolved_object["material"]))
    trajectory, audit = simulate_generic_rigid(source, root=root)
    objects = scene["objects"]
    position = np.stack(
        [trajectory[f"{obj['object_id']}__position_m"] for obj in objects], axis=1
    )
    orientation = np.stack(
        [trajectory[f"{obj['object_id']}__quaternion_wxyz"] for obj in objects], axis=1
    )
    linear = np.stack(
        [trajectory[f"{obj['object_id']}__linear_velocity_m_s"] for obj in objects],
        axis=1,
    )
    angular = np.stack(
        [trajectory[f"{obj['object_id']}__angular_velocity_rad_s"] for obj in objects],
        axis=1,
    )
    contact = np.stack(
        [trajectory[f"{obj['object_id']}__all_contact_count"] for obj in objects],
        axis=1,
    )
    runtime_material = np.stack(
        [trajectory[f"{obj['object_id']}__runtime_dynamics"][:3] for obj in objects],
        axis=0,
    )
    inertia = np.stack(
        [
            trajectory[f"{obj['object_id']}__runtime_inertia_diagonal_kg_m2"]
            for obj in objects
        ],
        axis=0,
    )
    normalized = {
        "time_s": trajectory["time_s"],
        "position_m": position,
        "quaternion_wxyz": orientation,
        "linear_velocity_m_s": linear,
        "angular_velocity_rad_s": angular,
        "contact_count": contact,
        "runtime_material": runtime_material,
        "inertia_diagonal_kg_m2": inertia,
    }
    render_suffixes = {
        "aabb_min_m",
        "aabb_max_m",
        "primary_support_contact_count",
        "all_contact_count",
        "minimum_contact_distance_m",
    }
    for key, value in trajectory.items():
        if "__" not in key:
            continue
        suffix = key.split("__", 1)[1]
        if (
            suffix in render_suffixes
            or suffix.startswith("collider_contact_count__")
            or suffix.startswith("object_contact_count__")
        ):
            normalized[f"adapter__{key}"] = value
    return normalized, audit


def _asset(scene: dict[str, Any], root: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    obj = scene["objects"][0]
    payload = scene["adapter_payload"]
    dynamic = copy.deepcopy(payload["dynamic_record"])
    dynamic.setdefault("proxy", {}).setdefault("material", {})["friction"] = obj[
        "material"
    ]["contact_friction"]
    dynamic["proxy"]["material"]["restitution"] = obj["material"][
        "contact_restitution"
    ]
    arrays, audit = simulate_asset_proxy(
        root,
        dynamic,
        payload["static_support_binding"],
        payload["static_prop_record"],
        payload["static_prop_binding"],
        obj["initial_state"],
        float(obj["material"]["mass_kg"]),
        float(scene["time"]["duration_s"]),
        int(scene["time"]["output_fps"]),
        payload["motion_profile"],
        payload["backend"],
        payload["expected_motion"],
    )
    contact = (
        np.asarray(arrays["support_contact"], dtype=np.int32)
        + np.asarray(arrays["ground_contact"], dtype=np.int32)
        + np.asarray(arrays["prop_contact"], dtype=np.int32)
    )[:, None]
    normalized = {
        "time_s": arrays["time_s"],
        "position_m": arrays["position_m"][:, None, :],
        "quaternion_wxyz": _xyzw_to_wxyz(arrays["quaternion_xyzw"])[:, None, :],
        "linear_velocity_m_s": arrays["linear_velocity_m_s"][:, None, :],
        "angular_velocity_rad_s": arrays["angular_velocity_rad_s"][:, None, :],
        "contact_count": contact,
        "runtime_material": np.asarray(arrays["runtime_dynamics"][:3], dtype=np.float64)[
            None, :
        ],
        "inertia_diagonal_kg_m2": arrays["runtime_inertia_diagonal_kg_m2"][None, :],
    }
    for key, value in arrays.items():
        normalized[f"adapter__{key}"] = value
    return normalized, audit


def _billiards(scene: dict[str, Any], root: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    payload = scene["adapter_payload"]
    backend = copy.deepcopy(payload["backend"])
    objects = scene["objects"]
    materials = [copy.deepcopy(obj["material"]) for obj in objects]
    initial = [
        {
            "object_id": obj["object_id"],
            "position_m": obj["initial_state"]["position_m"],
            "velocity_m_s": obj["initial_state"]["linear_velocity_m_s"],
        }
        for obj in objects
    ]
    arrays, audit, _ = simulate_billiards(
        root,
        payload["static_support_binding"],
        float(scene["time"]["duration_s"]),
        int(scene["time"]["output_fps"]),
        payload["profile"],
        backend,
        initial=initial,
        object_materials=materials,
    )
    normalized = {
        "time_s": arrays["time_s"],
        "position_m": arrays["position_m"],
        "quaternion_wxyz": _xyzw_to_wxyz(arrays["quaternion_xyzw"]),
        "linear_velocity_m_s": arrays["linear_velocity_m_s"],
        "angular_velocity_rad_s": arrays["angular_velocity_rad_s"],
        "contact_count": arrays["contact_count"],
        "runtime_material": arrays["runtime_material"],
        "inertia_diagonal_kg_m2": arrays["runtime_inertia_diagonal_kg_m2"],
    }
    for key, value in arrays.items():
        normalized[f"adapter__{key}"] = value
    return normalized, audit


def _single_sphere_fixture(
    scene: dict[str, Any], simulator: Any
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    source = copy.deepcopy(scene["source_metadata"])
    source["simulation"]["objects"][0]["material"].update(copy.deepcopy(scene["objects"][0]["material"]))
    arrays, audit = simulator(source)
    normalized = {
        "time_s": arrays["time_s"],
        "position_m": arrays["position_m"],
        "quaternion_wxyz": _xyzw_to_wxyz(arrays["quaternion_xyzw"]),
        "linear_velocity_m_s": arrays["linear_velocity_m_s"],
        "angular_velocity_rad_s": arrays["angular_velocity_rad_s"],
        "contact_count": arrays["contact_count"],
        "runtime_material": arrays["runtime_material"],
        "inertia_diagonal_kg_m2": arrays["runtime_inertia_diagonal_kg_m2"],
    }
    for key, value in arrays.items():
        normalized[f"adapter__{key}"] = value
    return normalized, audit


def _passive_pinball(
    scene: dict[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    return _single_sphere_fixture(scene, simulate_passive_pinball)


def _marble_run(
    scene: dict[str, Any], root: Path
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    return _single_sphere_fixture(
        scene, lambda source: simulate_marble_run(root, source)
    )


def _is_two_object_sweep(scene: dict[str, Any]) -> bool:
    return (
        scene.get("variant", {}).get("kind") == "sweep"
        and len(scene.get("objects", [])) == 2
        and scene["backend_binding"]["adapter_id"] in {
            "generic_rigid", "billiards_two_object",
            "passive_pinball_two_object", "marble_run_two_object",
        }
    )


def _adapter_hard_results(
    scene: dict[str, Any], adapter_audit: dict[str, Any]
) -> list[bool]:
    adapter_id = scene["backend_binding"]["adapter_id"]
    records = adapter_audit.get("checks", {})
    if adapter_id in {'generic_rigid', 'billiards_three_object', 'passive_pinball_three_object', 'marble_run_three_object'} and len(scene['objects']) == 3:
        from tools.motion_rules.three_object.interaction import audit_hard_results
        return audit_hard_results(scene['objects'], adapter_audit, scene['variant']['kind'] == 'sweep')
    if _is_two_object_sweep(scene):
        # Sweeps keep outcome checks as diagnostics and stop only on execution errors.
        if adapter_id == "generic_rigid":
            by_id = {record["id"]: record for record in records}
            integrity_checks = (
                "finite_state", "initial_position_matches_metadata",
                "initial_linear_velocity_matches_metadata",
                "pybullet_dynamics_match_metadata",
                "pybullet_support_dynamics_match_metadata",
                "runtime_inertia_is_finite_and_positive",
                "collision_proxy_matches_definition",
            )
            return [
                bool(by_id.get(f"{obj['object_id']}__{name}", {}).get("passed"))
                for obj in scene["objects"] for name in integrity_checks
            ]
        return [bool(records.get(name)) for name in ("finite_trajectory", "two_dynamic_objects")]
    if adapter_id == "generic_rigid":
        return [
            bool(record.get("passed")) or record.get("severity") == "advisory"
            for record in records
        ]
    if adapter_id in {
        "billiards_two_object",
        "passive_pinball_two_object",
        "marble_run_two_object",
    }:
        advisories = adapter_audit.get("advisories", []) if scene["variant"]["kind"] == "sweep" else []
        return [bool(passed) or name in advisories for name, passed in records.items()]
    if adapter_id in {"passive_pinball", "marble_run"}:
        return [bool(passed) for passed in records.values()]
    hard_exact = {
        "finite_trajectory",
        "initial_penetration_within_limit",
        "no_initial_prop_overlap",
        "no_unplanned_static_prop_contact",
        "penetration_within_limit",
        "linear_speed_within_limit",
        "rotational_surface_speed_within_limit",
        "world_bounds_valid",
        "drop_lateral_drift_within_limit",
        "balls_remain_on_or_above_bed",
        "balls_remain_inside_rails",
        "no_unforced_speed_gain",
        "vertical_motion_matches_initial_contact_clearance",
    }
    hard_tokens = (
        "runtime_",
        "parameter_match",
        "proxy_",
        "inertia",
        "penetration",
        "unforced_speed_gain",
        "vertical_motion_matches",
        "remain_on_or_above",
        "remain_inside",
    )
    return [
        bool(passed)
        for name, passed in records.items()
        if name in hard_exact or any(token in str(name) for token in hard_tokens)
    ]


def _common_audit(
    scene: dict[str, Any], trajectory: dict[str, np.ndarray], adapter_audit: dict[str, Any]
) -> dict[str, Any]:
    object_count = len(scene["objects"])
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, value: Any, expected: Any) -> None:
        checks.append({"id": name, "passed": bool(passed), "value": value, "expected": expected})

    adapter = scene["backend_binding"]["adapter_id"]
    position = np.asarray(trajectory["position_m"], dtype=np.float64)
    orientation = np.asarray(trajectory["quaternion_wxyz"], dtype=np.float64)
    linear = np.asarray(trajectory["linear_velocity_m_s"], dtype=np.float64)
    angular = np.asarray(trajectory["angular_velocity_rad_s"], dtype=np.float64)
    time_s = np.asarray(trajectory["time_s"], dtype=np.float64)
    check(
        "finite_state",
        all(
            np.isfinite(value).all()
            for value in (time_s, position, orientation, linear, angular)
        ),
        None,
        True,
    )
    expected_position = np.asarray(
        [obj["initial_state"]["position_m"] for obj in scene["objects"]],
        dtype=np.float64,
    )
    expected_linear = np.asarray(
        [obj["initial_state"]["linear_velocity_m_s"] for obj in scene["objects"]],
        dtype=np.float64,
    )
    expected_angular = np.asarray(
        [obj["initial_state"]["angular_velocity_rad_s"] for obj in scene["objects"]],
        dtype=np.float64,
    )
    expected_orientation = []
    for obj in scene["objects"]:
        initial = obj["initial_state"]
        if "orientation_quaternion_wxyz" in initial:
            expected_orientation.append(initial["orientation_quaternion_wxyz"])
        else:
            x, y, z, w = initial["orientation_quaternion_xyzw"]
            expected_orientation.append([w, x, y, z])
    expected_orientation_array = np.asarray(expected_orientation, dtype=np.float64)
    position_error = float(np.max(np.abs(position[0] - expected_position)))
    velocity_error = float(np.max(np.abs(linear[0] - expected_linear)))
    angular_error = float(np.max(np.abs(angular[0] - expected_angular)))
    orientation_error = float(
        np.max(
            np.minimum(
                np.linalg.norm(orientation[0] - expected_orientation_array, axis=1),
                np.linalg.norm(orientation[0] + expected_orientation_array, axis=1),
            )
        )
    )
    check("initial_position_exact", position_error <= 1.0e-7, position_error, 1.0e-7)
    check("initial_velocity_exact", velocity_error <= 1.0e-7, velocity_error, 1.0e-7)
    check("initial_angular_velocity_exact", angular_error <= 1.0e-7, angular_error, 1.0e-7)
    check("initial_orientation_exact", orientation_error <= 1.0e-7, orientation_error, 1.0e-7)
    runtime_material = np.asarray(trajectory["runtime_material"], dtype=np.float64)
    expected_material = np.asarray(
        [
            [
                obj["material"]["mass_kg"],
                obj["material"]["contact_friction"],
                obj["material"]["contact_restitution"],
            ]
            for obj in scene["objects"]
        ],
        dtype=np.float64,
    )
    material_error = (
        float(np.max(np.abs(runtime_material - expected_material)))
        if runtime_material.shape == expected_material.shape
        else float("inf")
    )
    check(
        "runtime_material_exact",
        material_error <= 1.0e-7,
        material_error,
        1.0e-7,
    )
    if adapter in SPECIALIZED_SPHERE_ADAPTERS:
        expected_extras = np.asarray([
            [obj["material"][key] for key in TWO_OBJECT_MATERIAL_EXTRAS]
            for obj in scene["objects"]
        ], dtype=np.float64)
        runtime_extras = np.asarray(trajectory.get("runtime_material_extras", []), dtype=np.float64)
        extra_error = (
            float(np.max(np.abs(runtime_extras - expected_extras)))
            if runtime_extras.shape == expected_extras.shape else float("inf")
        )
        check("runtime_material_extras_exact", extra_error <= 1.0e-7, extra_error, 1.0e-7)
    inertia = np.asarray(trajectory["inertia_diagonal_kg_m2"], dtype=np.float64)
    check(
        "runtime_inertia_valid",
        inertia.shape == (object_count, 3)
        and np.isfinite(inertia).all()
        and bool(np.all(inertia > 0.0)),
        {"shape": list(inertia.shape), "minimum": float(np.min(inertia))},
        {"shape": [object_count, 3], "minimum_exclusive": 0.0},
    )

    hard_results = _adapter_hard_results(scene, adapter_audit)
    check(
        "adapter_hard_invariants",
        bool(hard_results) and all(hard_results),
        {"checked": len(hard_results), "failed": hard_results.count(False)},
        {"checked_minimum": 1, "failed": 0},
    )
    return {
        "scene_id": scene["scene_id"],
        "adapter_id": scene["backend_binding"]["adapter_id"],
        "passed": all(record["passed"] for record in checks),
        "checks": checks,
        "adapter_audit": adapter_audit,
    }


def dispatch_simulation(
    metadata_path: Path, output_dir: Path, root: Path
) -> dict[str, Any]:
    """Compile, simulate, audit and write one scene."""
    metadata_path = metadata_path.resolve()
    metadata = json.loads(metadata_path.read_bytes())
    scene = compile_resolved_scene(metadata, root)
    adapter_id = scene["backend_binding"]["adapter_id"]
    if adapter_id == "generic_rigid":
        trajectory, adapter_audit = _generic(scene, root=root)
    elif adapter_id == "asset_proxy":
        trajectory, adapter_audit = _asset(scene, root)
    elif adapter_id == "billiards":
        trajectory, adapter_audit = _billiards(scene, root)
    elif adapter_id == "passive_pinball":
        trajectory, adapter_audit = _passive_pinball(scene)
    elif adapter_id == "marble_run":
        trajectory, adapter_audit = _marble_run(scene, root)
    elif adapter_id in {"billiards_three_object", "passive_pinball_three_object", "marble_run_three_object"}:
        trajectory, adapter_audit = simulate_three_object_specialized(scene, root)
    elif adapter_id in TWO_OBJECT_ADAPTERS:
        trajectory, adapter_audit = simulate_two_object_specialized(scene, root)
    audit = _common_audit(scene, trajectory, adapter_audit)
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = output_dir / "trajectory.npz"
    object_ids = np.asarray([obj["object_id"] for obj in scene["objects"]])
    write_npz(
        trajectory_path,
        schema_version=np.asarray(TRAJECTORY_LAYOUT_VERSION),
        object_ids=object_ids,
        **trajectory,
    )
    audit_path = output_dir / "trajectory_audit.json"
    write_json(audit_path, audit)
    resolved_path = output_dir / "resolved_scene.json"
    serializable_scene = copy.deepcopy(scene)
    serializable_scene.pop("source_metadata", None)
    write_json(resolved_path, serializable_scene)
    record = {
        "scene_id": scene["scene_id"],
        "source_schema_version": schema_value(scene["source_schema_version"]),
        "adapter_id": adapter_id,
        "metadata_path": str(metadata_path),
        "resolved_scene_path": str(resolved_path),
        "trajectory_path": str(trajectory_path),
        "audit_path": str(audit_path),
        "audit_passed": bool(audit["passed"]),
        "failed_checks": [record["id"] for record in audit["checks"] if not record["passed"]],
    }
    write_json(output_dir / "simulation_record.json", record)
    return record
