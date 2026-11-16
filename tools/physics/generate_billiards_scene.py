#!/usr/bin/env python3
"""Generate the metadata and trajectory of a one-ball billiards scene."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pybullet as pb

from tools.assets.visual_environment_binding import choose_environment
from tools.core.json_io import read_json as load_json
from tools.core.json_io import write_json
from tools.dataset_contract.scene_records import freeze_metadata, write_simulation_record
from tools.dataset_contract.object_identity_contract import attach_object_identity
from tools.assets.physical_proxy_catalog import load_catalog, records_by_id
from tools.physics.physics_time_step import simulation_hz_for_geometry
from tools.assets.static_support_proxy import (
    compile_static_support_binding,
    create_pybullet_static_support,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Path("configs/asset_proxy_registry.json")
CATALOG = Path("assets/proxies/catalog.json")
SEMANTIC_RULES = Path("configs/asset_semantic_scene_rules.json")
COMPOSITION_RULES = Path("configs/asset_scene_composition.json")
BACKEND = Path("configs/pybullet_backend.json")
VISUAL_RULES = Path("configs/visual_sampling.json")
VIDEO = Path("configs/video.json")
SCENE_FAMILY = "billiards_single_ball"
PROFILE_DESCRIPTIONS = {
    "single_ball_free_roll": "One cue ball rolls freely across the table without touching a rail.",
    "single_ball_rail_rebound": "One cue ball strikes a rail and rebounds on the table.",
}


def billiards_camera(
    seed: int,
    profile: str,
    specialized_views: dict[str, Any],
) -> dict[str, Any]:
    """Choose a view of the table from the profile and the scene seed."""
    view_rule = specialized_views[profile]
    rng = random.Random(f"billiards-camera:{profile}:{int(seed)}")
    base_x, base_y = 2.72, -3.18
    radius = math.hypot(base_x, base_y)
    base_angle = math.atan2(base_y, base_x)
    yaw_degrees = rng.choice(view_rule["yaw_offset_degrees"])
    distance_scale = rng.choice((0.98, 1.0, 1.02))
    angle = base_angle + math.radians(yaw_degrees)
    target_x = rng.uniform(-0.08, 0.08)
    target_y = rng.uniform(-0.06, 0.06)
    target_z = rng.choice((0.68, 0.70, 0.72))
    elevation_degrees = float(rng.choice(view_rule["elevation_degrees"]))
    horizontal_radius = radius * distance_scale
    height_m = target_z + horizontal_radius * math.tan(
        math.radians(elevation_degrees)
    )
    focal_length_mm = rng.choice((50.0, 52.0, 54.0))
    return {
        "seed": int(seed),
        "mode": f"bounded_orbit_{yaw_degrees:+d}deg",
        "position_m": [
            round(horizontal_radius * math.cos(angle), 6),
            round(horizontal_radius * math.sin(angle), 6),
            round(height_m, 6),
        ],
        "target_m": [round(target_x, 6), round(target_y, 6), target_z],
        "focal_length_mm": focal_length_mm,
        "sensor_width_mm": 36.0,
        "elevation_degrees": elevation_degrees,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--support-id", required=True)
    parser.add_argument("--profile", choices=sorted(PROFILE_DESCRIPTIONS), required=True)
    return parser.parse_args()


def initial_states(
    profile: str, bed_z: float, rules: dict[str, Any]
) -> list[dict[str, Any]]:
    records = rules["initial_states"][profile]
    center_z = bed_z + float(rules["ball_radius_m"]) + 0.001
    return [
        {
            "object_id": str(record["object_id"]),
            "position_m": [
                float(record["position_xy_m"][0]),
                float(record["position_xy_m"][1]),
                center_z,
            ],
            "velocity_m_s": [float(value) for value in record["velocity_m_s"]],
        }
        for record in records
    ]


def simulate(
    root: Path,
    static_support_binding: dict[str, Any],
    duration_s: float,
    output_fps: int,
    profile: str,
    backend: dict[str, Any],
    initial: list[dict[str, Any]],
    object_materials: list[dict[str, float]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], list[dict[str, Any]]]:
    rules = backend["billiards_rules"]
    engine_rules = rules["engine"]
    quality = rules["quality"]
    ball_radius_m = float(rules["ball_radius_m"])
    simulation_hz = simulation_hz_for_geometry(
        backend["engine"], [2.0 * ball_radius_m] * 3
    )
    steps_per_frame = simulation_hz // output_fps
    frame_count = int(round(duration_s * output_fps)) + 1
    bed_z = float(
        static_support_binding["target_support_frame"]["safe_surface"]["z_m"]
    )
    client = pb.connect(pb.DIRECT)
    try:
        pb.resetSimulation()
        pb.setGravity(0.0, 0.0, -9.81)
        pb.setTimeStep(1.0 / simulation_hz)
        pb.setPhysicsEngineParameter(
            fixedTimeStep=1.0 / simulation_hz,
            numSolverIterations=int(engine_rules["solver_iterations"]),
            deterministicOverlappingPairs=1,
            restitutionVelocityThreshold=float(
                engine_rules["restitution_velocity_threshold_m_s"]
            ),
            enableConeFriction=int(bool(engine_rules["enable_cone_friction"])),
            useSplitImpulse=int(bool(engine_rules["use_split_impulse"])),
        )
        support_body = create_pybullet_static_support(
            pb,
            root,
            static_support_binding,
        )
        pb.changeDynamics(
            support_body,
            -1,
            lateralFriction=float(rules["support_dynamics"]["lateral_friction"]),
            restitution=float(rules["support_dynamics"]["restitution"]),
        )
        sphere = pb.createCollisionShape(pb.GEOM_SPHERE, radius=ball_radius_m)
        bodies = []
        runtime_materials = []
        runtime_inertias = []
        for index, record in enumerate(initial):
            ball_dynamics = rules["ball_dynamics"]
            material = (
                object_materials[index]
                if object_materials is not None
                else {
                    "mass_kg": float(rules["ball_mass_kg"]),
                    "contact_friction": float(ball_dynamics["lateral_friction"]),
                    "contact_restitution": float(ball_dynamics["restitution"]),
                }
            )
            body = pb.createMultiBody(
                baseMass=float(material["mass_kg"]),
                baseCollisionShapeIndex=sphere,
                basePosition=record["position_m"],
            )
            pb.changeDynamics(
                body,
                -1,
                lateralFriction=float(material["contact_friction"]),
                restitution=float(material["contact_restitution"]),
                linearDamping=float(ball_dynamics["linear_damping"]),
                angularDamping=float(ball_dynamics["angular_damping"]),
                rollingFriction=float(ball_dynamics["rolling_friction"]),
                spinningFriction=float(ball_dynamics["spinning_friction"]),
                contactProcessingThreshold=float(
                    ball_dynamics["contact_processing_threshold_m"]
                ),
            )
            pb.resetBaseVelocity(body, linearVelocity=record["velocity_m_s"])
            bodies.append(body)
            info = pb.getDynamicsInfo(body, -1)
            runtime_materials.append([float(info[0]), float(info[1]), float(info[5])])
            runtime_inertias.append([float(value) for value in info[2]])

        positions = np.zeros((frame_count, len(bodies), 3), dtype=np.float64)
        quaternions = np.zeros((frame_count, len(bodies), 4), dtype=np.float64)
        velocities = np.zeros((frame_count, len(bodies), 3), dtype=np.float64)
        angular_velocities = np.zeros((frame_count, len(bodies), 3), dtype=np.float64)
        contact_counts = np.zeros((frame_count, len(bodies)), dtype=np.int32)
        ball_contact_frames = 0
        rail_contact_frames = 0
        ball_contact_indices: list[int] = []
        rail_contact_indices: list[int] = []
        min_z = math.inf
        for frame in range(frame_count):
            for index, body in enumerate(bodies):
                position, orientation = pb.getBasePositionAndOrientation(body)
                linear, angular = pb.getBaseVelocity(body)
                positions[frame, index] = position
                quaternions[frame, index] = orientation
                velocities[frame, index] = linear
                angular_velocities[frame, index] = angular
                contact_counts[frame, index] = len(pb.getContactPoints(bodyA=body))
                min_z = min(min_z, float(position[2]))
            if frame == frame_count - 1:
                break
            ball_contact = False
            rail_contact = False
            for _ in range(steps_per_frame):
                pb.stepSimulation()
                ball_contact |= any(
                    pb.getContactPoints(bodyA=bodies[i], bodyB=bodies[j])
                    for i in range(len(bodies))
                    for j in range(i + 1, len(bodies))
                )
                for body in bodies:
                    rail_contact |= any(
                        int(contact[2]) == support_body
                        and float(contact[6][2])
                        > bed_z
                        + float(
                            quality["minimum_rail_contact_height_above_bed_m"]
                        )
                        for contact in pb.getContactPoints(bodyA=body, bodyB=support_body)
                    )
            ball_contact_frames += int(ball_contact)
            rail_contact_frames += int(rail_contact)
            if ball_contact:
                ball_contact_indices.append(frame + 1)
            if rail_contact:
                rail_contact_indices.append(frame + 1)
    finally:
        pb.disconnect(client)

    arrays = {
        "time_s": np.arange(frame_count, dtype=np.float64) / float(output_fps),
        "position_m": positions,
        "quaternion_xyzw": quaternions,
        "linear_velocity_m_s": velocities,
        "angular_velocity_rad_s": angular_velocities,
        "contact_count": contact_counts,
        "runtime_material": np.asarray(runtime_materials, dtype=np.float64),
        "runtime_inertia_diagonal_kg_m2": np.asarray(
            runtime_inertias, dtype=np.float64
        ),
    }
    displacement = np.linalg.norm(positions - positions[0:1], axis=2)
    planar_speed = np.linalg.norm(velocities[:, :, :2], axis=2)
    vertical_speed = np.abs(velocities[:, :, 2])
    initial_max_planar_speed = float(planar_speed[0].max())
    initial_clearance_m = max(
        0.0,
        max(float(record["position_m"][2]) for record in initial)
        - bed_z
        - ball_radius_m,
    )
    vertical_speed_limit = (
        1.35 * math.sqrt(2.0 * 9.81 * initial_clearance_m) + 0.03
    )
    checks: dict[str, bool] = {
        "finite_trajectory": all(np.isfinite(value).all() for value in arrays.values()),
        "visible_motion": float(displacement.max())
        > float(quality["minimum_visible_motion_m"]),
        "balls_remain_on_or_above_bed": min_z
        >= bed_z
        + ball_radius_m
        - float(quality["maximum_bed_penetration_m"]),
        "balls_remain_inside_rails": bool(
            np.max(np.abs(positions[:, :, 0]))
            < float(quality["maximum_abs_x_m"])
            and np.max(np.abs(positions[:, :, 1]))
            < float(quality["maximum_abs_y_m"])
        ),
        "no_unforced_speed_gain": float(planar_speed.max())
        <= max(
            0.02,
            initial_max_planar_speed
            * float(quality["maximum_unforced_speed_gain_ratio"]),
        ),
        "vertical_motion_matches_initial_contact_clearance": float(
            vertical_speed.max()
        )
        <= vertical_speed_limit,
    }
    if profile == "single_ball_free_roll":
        direction = np.asarray(initial[0]["velocity_m_s"][:2], dtype=np.float64)
        direction /= max(float(np.linalg.norm(direction)), 1.0e-12)
        projected_velocity = velocities[:, 0, :2] @ direction
        checks.update(
            {
                "one_dynamic_ball": len(initial) == 1,
                "free_roll_avoids_rails": rail_contact_frames == 0,
                "free_roll_does_not_reverse": float(projected_velocity.min()) >= -0.02,
            }
        )
    elif profile == "single_ball_rail_rebound":
        first_rail_contact = rail_contact_indices[0] if rail_contact_indices else None
        reversal: dict[str, Any] | None = None
        if first_rail_contact is not None and first_rail_contact > 0:
            before = velocities[first_rail_contact - 1, 0, :2]
            after = velocities[first_rail_contact, 0, :2]
            candidates = [
                axis
                for axis in range(2)
                if abs(float(before[axis]))
                >= float(quality["minimum_pre_rebound_normal_speed_m_s"])
                and float(before[axis] * after[axis]) < 0.0
                and abs(float(after[axis]))
                >= float(quality["minimum_post_rebound_normal_speed_m_s"])
            ]
            if candidates:
                axis = max(candidates, key=lambda value: abs(float(before[value])))
                ratio = abs(float(after[axis] / before[axis]))
                reversal = {
                    "axis": "xy"[axis],
                    "before_m_s": round(float(before[axis]), 6),
                    "after_m_s": round(float(after[axis]), 6),
                    "speed_ratio": round(ratio, 6),
                }
        checks.update(
            {
                "one_dynamic_ball": len(initial) == 1,
                "rail_contact_observed": rail_contact_frames > 0,
                "rail_normal_velocity_reverses": reversal is not None,
                "rail_rebound_energy_is_bounded": reversal is not None
                and float(quality["rail_rebound_speed_ratio"][0])
                <= float(reversal["speed_ratio"])
                <= float(quality["rail_rebound_speed_ratio"][1]),
            }
        )
    audit = {
        "passed": all(checks.values()),
        "profile": profile,
        "checks": checks,
        "ball_contact_frames": ball_contact_frames,
        "rail_contact_frames": rail_contact_frames,
        "first_rail_contact_frame": (
            rail_contact_indices[0] if rail_contact_indices else None
        ),
        "rail_reversal": reversal if profile == "single_ball_rail_rebound" else None,
        "maximum_displacement_m": round(float(displacement.max()), 6),
        "minimum_center_z_m": round(min_z, 6),
        "initial_max_planar_speed_m_s": round(initial_max_planar_speed, 6),
        "maximum_planar_speed_m_s": round(float(planar_speed.max()), 6),
        "maximum_vertical_speed_m_s": round(float(vertical_speed.max()), 6),
        "vertical_speed_limit_m_s": round(vertical_speed_limit, 6),
        "simulation_hz": simulation_hz,
        "collision_authority": "exact_static_proxy",
    }
    return arrays, audit, initial


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    output = args.output.resolve()
    registry_path = root / REGISTRY
    semantic_rules_path = root / SEMANTIC_RULES
    composition_rules_path = root / COMPOSITION_RULES
    backend_path = root / BACKEND
    visual_rules_path = root / VISUAL_RULES
    catalog_path = root / CATALOG
    video = load_json(root / VIDEO)
    duration_s = float(video["duration_s"])
    output_fps = int(video["output_fps"])
    registry = load_json(registry_path)
    _, proxy_records = load_catalog(root, catalog_path)
    physical_by_id = records_by_id(proxy_records)
    semantic_rules = load_json(semantic_rules_path)
    scene_family = SCENE_FAMILY
    billiards_rules = semantic_rules["specialized_scene_families"][scene_family]
    composition_rules = load_json(composition_rules_path)
    backend = load_json(backend_path)
    visual_rules = load_json(visual_rules_path)
    compositions = {
        record["asset_id"]: record for record in composition_rules["records"]
    }
    tables = [
        record
        for record in registry["records"]
        if record["semantic_category"] == billiards_rules["support_category"]
        and record["admission"].get("sampling_enabled", False)
        and record["asset_id"] in compositions
        and scene_family in compositions[record["asset_id"]]["scene_fit"]["allowed"]
    ]
    tables = [record for record in tables if record["asset_id"] == args.support_id]
    if len(tables) != 1:
        raise ValueError(f"no billiards table with id {args.support_id!r}")
    support = tables[0]
    support_proxy_record = physical_by_id[support["asset_id"]]
    support_binding = compile_static_support_binding(
        support_proxy_record,
        usage_id="curated_support",
    )
    bed_z = float(
        support_binding["target_support_frame"]["safe_surface"]["z_m"]
    )
    initial = initial_states(args.profile, bed_z, backend["billiards_rules"])
    output.mkdir(parents=True, exist_ok=True)
    trajectory_path = output / "trajectory.npz"
    audit_path = output / "audit.json"
    simulation_record_path = output / "simulation_record.json"
    rng = random.Random(args.seed)
    hdri_records = load_json(root / "assets/manifests/hdri_admission.json")["records"]
    environment = choose_environment(
        root, support, hdri_records, visual_rules, rng
    )
    metadata_path = output / "metadata.json"
    scene_id = args.scene_id
    simulation_hz = simulation_hz_for_geometry(
        backend["engine"],
        [2.0 * float(backend["billiards_rules"]["ball_radius_m"])] * 3,
    )
    frame_count = int(round(duration_s * output_fps)) + 1
    metadata = {
        "schema_version": "scenario_billiards_scene",
        "scene_id": scene_id,
        "seed": args.seed,
        "semantics": {
            "scene_family": scene_family,
            "profile": args.profile,
            "description": PROFILE_DESCRIPTIONS[args.profile],
            "dynamic_object_count": len(initial),
        },
        "registry": {"path": str(registry_path.relative_to(root))},
        "composition_rules": {"path": str(composition_rules_path.relative_to(root))},
        "physical_proxy_catalog": {"path": str(catalog_path.relative_to(root))},
        "assets": {"support_asset_id": support["asset_id"]},
        "physics": {
            "backend": "pybullet_exact_static_support",
            "backend_config": {"path": str(backend_path.relative_to(root))},
            "profile": args.profile,
            "duration_s": duration_s,
            "output_fps": output_fps,
            "simulation_hz": simulation_hz,
            "frame_count": frame_count,
            "ball_radius_m": float(backend["billiards_rules"]["ball_radius_m"]),
            "ball_mass_kg": float(backend["billiards_rules"]["ball_mass_kg"]),
            "initial_states": initial,
            "static_support_binding": support_binding,
            "trajectory_path": str(trajectory_path.relative_to(root)),
            "audit_path": str(audit_path.relative_to(root)),
            "simulation_record_path": str(
                simulation_record_path.relative_to(root)
            ),
        },
        "camera": {
            **billiards_camera(
                args.seed,
                args.profile,
                visual_rules["specialized_camera_views"],
            ),
        },
        "render": {
            "evidence_contract": "scenario_specialized_render_evidence",
            "engine": "BLENDER_EEVEE",
            "resolution": [int(value) for value in video["resolution"]],
            "samples": int(video["samples"]),
            "environment": environment,
            "inspection_frame_dir": str((output / "inspection_frames").relative_to(root)),
            "video_path": str((output / f"{scene_id}.mp4").relative_to(root)),
        },
    }
    attach_object_identity(
        metadata,
        trajectory_path=str(trajectory_path.relative_to(root)),
        mask_path=str((output / "masks" / scene_id).relative_to(root)),
    )
    metadata = freeze_metadata(metadata_path, metadata)
    physics = metadata["physics"]
    arrays, audit, _ = simulate(
        root,
        physics["static_support_binding"],
        float(physics["duration_s"]),
        int(physics["output_fps"]),
        str(physics["profile"]),
        backend,
        initial=physics["initial_states"],
    )
    if not audit["passed"]:
        raise RuntimeError(f"billiards physics audit failed: {audit}")
    np.savez_compressed(trajectory_path, **arrays)
    write_json(audit_path, audit)
    write_simulation_record(
        root=root,
        metadata_path=metadata_path,
        metadata=metadata,
        trajectory_path=trajectory_path,
        audit_path=audit_path,
        record_path=simulation_record_path,
    )
    print(json.dumps({"metadata": str(metadata_path), "audit": audit}, indent=2))


if __name__ == "__main__":
    main()
