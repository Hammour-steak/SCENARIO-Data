#!/usr/bin/env python3
"""Generate and check a one-marble scene on the marble-run track."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from tools.core.hashing import sha256_file as sha256
from tools.core.json_io import read_json as load_json
from tools.core.json_io import write_json_atomic as write_json
from tools.core.paths import resolve_project_path as project_path
from tools.dataset_contract.scene_records import freeze_metadata, write_simulation_record
from tools.dataset_contract.object_identity_contract import attach_object_identity

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path("configs/marble_run_backend.json")
SCHEMA_VERSION = "scenario_marble_run_scene"


def project_relative(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def load_backend(
    root: Path, config_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
    backend = load_json(config_path)
    track = load_json(project_path(root, backend["track_config"]["path"]))
    return backend, track, source_file_paths(root, track)


def source_file_paths(root: Path, config: dict[str, Any]) -> dict[str, Path]:
    source = config["source"]
    source_root = project_path(root, source["local_root"])
    return {
        str(record["path"]): (source_root / str(record["path"])).resolve()
        for record in source["files"]
    }


def materialize_collision_meshes(
    root: Path,
    output: Path,
    config: dict[str, Any],
    source_paths: dict[str, Path],
) -> dict[str, dict[str, Any]]:
    import trimesh  # pylint: disable=import-outside-toplevel

    results: dict[str, dict[str, Any]] = {}
    used = sorted(
        {str(item["source_file"]) for item in config["fixture"]["mesh_components"]}
    )
    for relative in used:
        source = source_paths[relative]
        source_mesh = trimesh.load_mesh(source, process=False)
        mesh = source_mesh.copy()
        mesh.merge_vertices()
        observed = {
            "source_vertex_count": int(len(source_mesh.vertices)),
            "canonical_vertex_count": int(len(mesh.vertices)),
            "face_count": int(len(mesh.faces)),
            "source_watertight": bool(source_mesh.is_watertight),
            "watertight_after_vertex_merge": bool(mesh.is_watertight),
        }
        collision_path = output / "collision" / f"{source.stem}.obj"
        collision_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = collision_path.with_suffix(".tmp.obj")
        mesh.export(
            temporary, file_type="obj", include_normals=False, include_color=False
        )
        temporary.replace(collision_path)
        results[relative] = {
            "path": project_relative(root, collision_path),
            "sha256": sha256(collision_path),
            **observed,
        }
    return results


def fixture_metadata(
    track: dict[str, Any],
    collision: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    fixture = track["fixture"]
    mesh_components = []
    for item in fixture["mesh_components"]:
        source_file = str(item["source_file"])
        mesh_components.append(
            {
                "id": str(item["id"]),
                "classification": "static",
                "representation": "exact_static_triangle_mesh",
                "source_path": (
                    Path(track["source"]["local_root"]) / source_file
                ).as_posix(),
                "collision": copy.deepcopy(collision[source_file]),
                "mesh_scale": [
                    float(fixture["uniform_scale_m_per_source_unit"])
                ]
                * 3,
                "base_position_m": copy.deepcopy(item["base_position_m"]),
                "base_orientation_quaternion_xyzw": copy.deepcopy(
                    fixture["source_to_world_orientation_quaternion_xyzw"]
                ),
                "pybullet_flags": ["GEOM_FORCE_CONCAVE_TRIMESH"],
                "color_rgba": copy.deepcopy(item["color_rgba"]),
            }
        )
    return {
        "classification": "static",
        "representation": fixture["representation"],
        "collision_authority": fixture["collision_authority"],
        "mesh_components": mesh_components,
        "analytic_colliders": copy.deepcopy(fixture["analytic_colliders"]),
        "mesh_material": copy.deepcopy(fixture["material"]),
        "analytic_material": copy.deepcopy(fixture["catch_material"]),
    }


def simulate_marble_run_physics(
    root: Path, metadata: dict[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Simulate one marble on the track and check the trajectory."""
    import pybullet as pb  # pylint: disable=import-outside-toplevel

    physics = metadata["physics"]
    dynamic = physics["objects"][0]
    initial = dynamic["initial_state"]
    simulation_hz = int(physics["simulation_hz"])
    output_fps = int(physics["output_fps"])
    frame_count = int(physics["frame_count"])
    steps_per_frame = simulation_hz // output_fps
    pb.connect(pb.DIRECT)
    try:
        pb.resetSimulation()
        pb.setGravity(*[float(value) for value in physics["gravity_m_s2"]])
        pb.setTimeStep(1.0 / simulation_hz)
        pb.setPhysicsEngineParameter(
            numSolverIterations=int(physics["solver_iterations"]),
            deterministicOverlappingPairs=int(
                bool(physics["deterministic_overlapping_pairs"])
            ),
            restitutionVelocityThreshold=float(
                physics["restitution_velocity_threshold_m_s"]
            ),
            enableConeFriction=int(bool(physics["enable_cone_friction"])),
            useSplitImpulse=int(bool(physics["use_split_impulse"])),
        )

        body_ids: dict[str, int] = {}
        mesh_material = metadata["fixture"]["mesh_material"]
        collision_shapes: dict[tuple[str, str, tuple[float, ...]], int] = {}
        for component in metadata["fixture"]["mesh_components"]:
            path = project_path(root, component["collision"]["path"])
            scale = tuple(float(value) for value in component["mesh_scale"])
            shape_key = (str(path), str(component["collision"]["sha256"]), scale)
            if shape_key not in collision_shapes:
                shape = int(
                    pb.createCollisionShape(
                        pb.GEOM_MESH,
                        fileName=str(path),
                        meshScale=list(scale),
                        flags=pb.GEOM_FORCE_CONCAVE_TRIMESH,
                    )
                )
                if shape < 0:
                    raise RuntimeError(f"failed to create fixture mesh: {component['id']}")
                collision_shapes[shape_key] = shape
            shape = collision_shapes[shape_key]
            body = int(
                pb.createMultiBody(
                    baseMass=0.0,
                    baseCollisionShapeIndex=shape,
                    basePosition=[float(value) for value in component["base_position_m"]],
                    baseOrientation=[
                        float(value)
                        for value in component["base_orientation_quaternion_xyzw"]
                    ],
                )
            )
            body_ids[str(component["id"])] = body
            pb.changeDynamics(
                body,
                -1,
                lateralFriction=float(mesh_material["contact_friction"]),
                restitution=float(mesh_material["contact_restitution"]),
            )

        analytic_material = metadata["fixture"]["analytic_material"]
        analytic_shapes: dict[tuple[float, float, float], int] = {}
        for collider in metadata["fixture"]["analytic_colliders"]:
            half_extents = tuple(
                float(value) for value in collider["half_extents_m"]
            )
            if half_extents not in analytic_shapes:
                analytic_shapes[half_extents] = int(
                    pb.createCollisionShape(
                        pb.GEOM_BOX,
                        halfExtents=list(half_extents),
                    )
                )
            shape = analytic_shapes[half_extents]
            body = int(
                pb.createMultiBody(
                    baseMass=0.0,
                    baseCollisionShapeIndex=shape,
                    basePosition=[float(value) for value in collider["position_m"]],
                )
            )
            body_ids[str(collider["id"])] = body
            pb.changeDynamics(
                body,
                -1,
                lateralFriction=float(analytic_material["contact_friction"]),
                restitution=float(analytic_material["contact_restitution"]),
            )

        radius = float(dynamic["radius_m"])
        material = dynamic["material"]
        ball_shape = pb.createCollisionShape(pb.GEOM_SPHERE, radius=radius)
        ball = int(
            pb.createMultiBody(
                baseMass=float(material["mass_kg"]),
                baseCollisionShapeIndex=ball_shape,
                basePosition=[float(value) for value in initial["position_m"]],
                baseOrientation=[
                    float(value)
                    for value in initial["orientation_quaternion_xyzw"]
                ],
            )
        )
        pb.resetBaseVelocity(
            ball,
            linearVelocity=[float(value) for value in initial["linear_velocity_m_s"]],
            angularVelocity=[float(value) for value in initial["angular_velocity_rad_s"]],
        )
        pb.changeDynamics(
            ball,
            -1,
            lateralFriction=float(material["contact_friction"]),
            restitution=float(material["contact_restitution"]),
            rollingFriction=float(material["rolling_friction"]),
            spinningFriction=float(material["spinning_friction"]),
            linearDamping=float(material["linear_damping"]),
            angularDamping=float(material["angular_damping"]),
            contactProcessingThreshold=0.0,
        )
        dynamics_info = pb.getDynamicsInfo(ball, -1)
        runtime_material = np.asarray(
            [[
                float(dynamics_info[0]),
                float(dynamics_info[1]),
                float(dynamics_info[5]),
            ]],
            dtype=np.float64,
        )
        runtime_inertia = np.asarray(
            [[float(value) for value in dynamics_info[2]]], dtype=np.float64
        )

        positions: list[list[float]] = []
        orientations: list[list[float]] = []
        linear_velocities: list[list[float]] = []
        angular_velocities: list[list[float]] = []
        contact_counts: list[int] = []
        touched: set[str] = set()
        contact_steps: dict[str, int] = {key: 0 for key in body_ids}
        minimum_contact_distance = 0.0
        path_length = 0.0
        previous_position = np.asarray(initial["position_m"], dtype=float)
        maximum_speed = 0.0
        maximum_energy = -math.inf
        mass = float(material["mass_kg"])
        inertia = 0.4 * mass * radius * radius
        gravity_z = abs(float(physics["gravity_m_s2"][2]))

        def observe() -> None:
            position, orientation = pb.getBasePositionAndOrientation(ball)
            linear, angular = pb.getBaseVelocity(ball)
            positions.append([float(value) for value in position])
            orientations.append([float(value) for value in orientation])
            linear_velocities.append([float(value) for value in linear])
            angular_velocities.append([float(value) for value in angular])
            contact_counts.append(len(pb.getContactPoints(bodyA=ball)))

        observe()
        initial_linear = np.asarray(initial["linear_velocity_m_s"], dtype=float)
        initial_angular = np.asarray(initial["angular_velocity_rad_s"], dtype=float)
        initial_energy = (
            0.5 * float(np.dot(initial_linear, initial_linear))
            + 0.5 * inertia / mass * float(np.dot(initial_angular, initial_angular))
            + gravity_z * float(initial["position_m"][2])
        )
        maximum_energy = initial_energy
        for step in range(1, (frame_count - 1) * steps_per_frame + 1):
            pb.stepSimulation()
            position = np.asarray(pb.getBasePositionAndOrientation(ball)[0], dtype=float)
            linear, angular = pb.getBaseVelocity(ball)
            linear_array = np.asarray(linear, dtype=float)
            angular_array = np.asarray(angular, dtype=float)
            path_length += float(np.linalg.norm(position - previous_position))
            previous_position = position
            maximum_speed = max(maximum_speed, float(np.linalg.norm(linear_array)))
            energy = (
                0.5 * float(np.dot(linear_array, linear_array))
                + 0.5 * inertia / mass * float(np.dot(angular_array, angular_array))
                + gravity_z * float(position[2])
            )
            maximum_energy = max(maximum_energy, energy)
            for component_id, body in body_ids.items():
                contacts = pb.getContactPoints(ball, body)
                if contacts:
                    touched.add(component_id)
                    contact_steps[component_id] += 1
                    minimum_contact_distance = min(
                        minimum_contact_distance,
                        min(float(contact[8]) for contact in contacts),
                    )
            if step % steps_per_frame == 0:
                observe()
    finally:
        pb.disconnect()

    arrays = {
        "positions": np.asarray(positions, dtype=np.float64),
        "orientations_xyzw": np.asarray(orientations, dtype=np.float64),
        "linear_velocities": np.asarray(linear_velocities, dtype=np.float64),
        "angular_velocities": np.asarray(angular_velocities, dtype=np.float64),
        "times": np.arange(frame_count, dtype=np.float64) / output_fps,
        "object_ids": np.asarray([str(dynamic["object_id"])]),
        "contact_count": np.asarray(contact_counts, dtype=np.int32).reshape(-1, 1),
        "runtime_material": runtime_material,
        "runtime_inertia_diagonal_kg_m2": runtime_inertia,
    }
    quality = metadata["quality"]
    mesh_ids = {
        str(component["id"])
        for component in metadata["fixture"]["mesh_components"]
    }
    analytic_ids = {
        str(component["id"])
        for component in metadata["fixture"]["analytic_colliders"]
    }
    minimum_analytic_contacts = int(quality["minimum_analytic_contact_count"])
    if metadata.get("sweep", {}).get("kind") == "sweep":
        minimum_analytic_contacts = int(
            quality["sweep_minimum_analytic_contact_count"]
        )
    checks = {
        "finite_trajectory": all(np.isfinite(value).all() for value in arrays.values() if value.dtype.kind in "fc"),
        "frame_count": len(arrays["times"]) == frame_count,
        "minimum_path_length": path_length >= float(quality["minimum_path_length_m"]),
        "maximum_linear_speed": maximum_speed <= float(quality["maximum_linear_speed_m_s"]),
        "maximum_penetration": -minimum_contact_distance <= float(quality["maximum_penetration_m"]),
        "minimum_world_z": float(arrays["positions"][:, 2].min()) >= float(quality["minimum_world_z_m"]),
        "maximum_wall_normal_drift": float(np.abs(arrays["positions"][:, 1]).max()) <= float(quality["maximum_abs_wall_normal_y_m"]),
        "maximum_energy_gain": maximum_energy - initial_energy <= float(quality["maximum_energy_gain_j_per_kg"]),
        "required_mesh_contacts": set(quality["required_mesh_contact_ids"]) <= touched,
        "minimum_analytic_contacts": len(touched & analytic_ids) >= minimum_analytic_contacts,
    }
    audit = {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "path_length_m": round(path_length, 9),
            "maximum_linear_speed_m_s": round(maximum_speed, 9),
            "maximum_penetration_m": round(-minimum_contact_distance, 9),
            "minimum_world_z_m": round(float(arrays["positions"][:, 2].min()), 9),
            "maximum_abs_wall_normal_y_m": round(float(np.abs(arrays["positions"][:, 1]).max()), 9),
            "maximum_energy_gain_j_per_kg": round(maximum_energy - initial_energy, 9),
            "mesh_components_contacted": sorted(touched & mesh_ids),
            "analytic_components_contacted": sorted(touched & analytic_ids),
            "contact_steps": contact_steps,
        },
    }
    return arrays, audit


def initial_state(
    seed: int,
    profile: str,
    backend: dict[str, Any],
    track: dict[str, Any],
) -> tuple[dict[str, Any], float]:
    offsets = backend["profiles"][profile]["initial_track_offsets_m"]
    rng = random.Random(f"marble-run-initial:{profile}:{int(seed)}")
    offset = float(rng.choice(offsets))
    state = copy.deepcopy(track["dynamic_object"]["initial_state"])
    state["position_m"][0] = round(float(state["position_m"][0]) + offset, 12)
    return state, offset


def marble_run_camera(
    seed: int,
    profile: str,
    backend: dict[str, Any],
    track: dict[str, Any],
) -> dict[str, Any]:
    rules = backend["camera"]
    source = track["render"]["camera"]
    rng = random.Random(f"marble-run-camera:{profile}:{int(seed)}")
    horizontal = float(rng.choice(rules["horizontal_offsets_m"]))
    vertical = float(rng.choice(rules["vertical_offsets_m"]))
    position = [float(value) for value in source["position_m"]]
    target = [float(value) for value in source["target_m"]]
    position[0] += horizontal
    target[0] += horizontal
    position[2] += vertical
    target[2] += vertical
    return {
        "seed": int(seed),
        "mode": "marble_run_front_oblique",
        "position_m": [round(value, 9) for value in position],
        "target_m": [round(value, 9) for value in target],
        "focal_length_mm": float(source["focal_length_mm"]),
        "sensor_width_mm": float(rules["sensor_width_mm"]),
    }


def build_metadata(
    root: Path,
    output: Path,
    config_path: Path,
    backend: dict[str, Any],
    track: dict[str, Any],
    collision: dict[str, dict[str, Any]],
    seed: int,
    profile: str,
    scene_id: str,
    resolution: list[int],
    samples: int,
) -> dict[str, Any]:
    dynamic = copy.deepcopy(track["dynamic_object"])
    state, release_offset = initial_state(seed, profile, backend, track)
    dynamic_record = {
        "object_id": str(dynamic["object_id"]),
        "semantic_type": "marble",
        "body_model": "rigid_body",
        "is_dynamic": True,
        "collision_proxy": {
            "type": "sphere",
            "radius_m": float(dynamic["radius_m"]),
        },
        "material": copy.deepcopy(dynamic["material"]),
        "initial_state": state,
        "visual": {
            "shape": "sphere",
            "radius_m": float(dynamic["radius_m"]),
            "color_rgba": copy.deepcopy(dynamic["color_rgba"]),
        },
    }
    track_physics = track["physics"]
    duration = float(backend["physics"]["duration_s"])
    output_fps = int(track_physics["output_fps"])
    frame_count = int(round(duration * output_fps)) + 1
    trajectory_path = output / "trajectory.npz"
    audit_path = output / "audit.json"
    simulation_record_path = output / "simulation_record.json"
    render_source = track["render"]
    render_rules = backend["render"]
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "scene_id": scene_id,
        "seed": int(seed),
        "dataset_stage": "marble_run_base",
        "semantics": {
            "scene_family": "marble_run",
            "profile": profile,
            "description": backend["profiles"][profile]["description"],
            "dynamic_object_count": 1,
            "active_mechanism_count": 0,
        },
        "source": copy.deepcopy(track["source"]),
        "attribution": copy.deepcopy(backend["attribution"]),
        "simulation": {
            "time": {
                "duration_s": duration,
                "output_fps": output_fps,
                "simulation_hz": int(track_physics["simulation_hz"]),
                "frame_count": frame_count,
            },
            "world": {
                "gravity_m_s2": copy.deepcopy(track_physics["gravity_m_s2"])
            },
            "objects": [dynamic_record],
        },
        "physics": {
            "backend": "pybullet_marble_run",
            "backend_config": {"path": project_relative(root, config_path)},
            "profile": profile,
            "initial_track_offset_m": release_offset,
            "engine": {
                key: copy.deepcopy(track_physics[key])
                for key in backend["physics"]["track_fields_inherited"]
                if key not in {"output_fps", "simulation_hz", "gravity_m_s2"}
            },
            "fixture": fixture_metadata(track, collision),
            "quality": copy.deepcopy(track["quality"]),
            "trajectory_path": project_relative(root, trajectory_path),
            "audit_path": project_relative(root, audit_path),
            "simulation_record_path": project_relative(
                root, simulation_record_path
            ),
        },
        "camera": marble_run_camera(seed, profile, backend, track),
        "render": {
            "engine": str(render_rules["engine"]),
            "resolution": resolution,
            "samples": samples,
            "world_color_rgb": copy.deepcopy(render_source["world_color_rgb"]),
            "context": copy.deepcopy(render_source["context"]),
            "lights": copy.deepcopy(render_source["lights"]),
            "inspection_frame_dir": project_relative(
                root, output / "inspection_frames"
            ),
            "video_path": project_relative(root, output / f"{scene_id}.mp4"),
        },
    }
    attach_object_identity(
        metadata,
        trajectory_path=project_relative(root, trajectory_path),
        mask_path=project_relative(root, output / "masks" / scene_id),
    )
    return metadata


def _physics_payload(metadata: dict[str, Any]) -> dict[str, Any]:
    time_binding = metadata["simulation"]["time"]
    world = metadata["simulation"]["world"]
    source = metadata["simulation"]["objects"][0]
    dynamic = {
        "object_id": str(source["object_id"]),
        "shape": "sphere",
        "radius_m": float(source["collision_proxy"]["radius_m"]),
        "material": copy.deepcopy(source["material"]),
        "initial_state": copy.deepcopy(source["initial_state"]),
        "color_rgba": copy.deepcopy(source["visual"]["color_rgba"]),
    }
    engine = metadata["physics"]["engine"]
    payload = {
        "fixture": copy.deepcopy(metadata["physics"]["fixture"]),
        "physics": {
            "duration_s": float(time_binding["duration_s"]),
            "output_fps": int(time_binding["output_fps"]),
            "simulation_hz": int(time_binding["simulation_hz"]),
            "frame_count": int(time_binding["frame_count"]),
            "gravity_m_s2": copy.deepcopy(world["gravity_m_s2"]),
            **copy.deepcopy(engine),
            "objects": [dynamic],
        },
        "quality": copy.deepcopy(metadata["physics"]["quality"]),
    }
    if "sweep" in metadata:
        payload["sweep"] = copy.deepcopy(metadata["sweep"])
    return payload


def simulate(
    root: Path, metadata: dict[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    raw, audit = simulate_marble_run_physics(root, _physics_payload(metadata))
    positions = raw["positions"][:, None, :]
    orientations = raw["orientations_xyzw"][:, None, :]
    linear = raw["linear_velocities"][:, None, :]
    angular = raw["angular_velocities"][:, None, :]
    arrays = {
        "time_s": raw["times"],
        "position_m": positions,
        "quaternion_xyzw": orientations,
        "linear_velocity_m_s": linear,
        "angular_velocity_rad_s": angular,
        "contact_count": raw["contact_count"],
        "runtime_material": raw["runtime_material"],
        "runtime_inertia_diagonal_kg_m2": raw[
            "runtime_inertia_diagonal_kg_m2"
        ],
        "marble__position_m": positions[:, 0],
        "marble__quaternion_wxyz": orientations[:, 0, [3, 0, 1, 2]],
        "marble__linear_velocity_m_s": linear[:, 0],
        "marble__angular_velocity_rad_s": angular[:, 0],
    }
    audit = copy.deepcopy(audit)
    audit["profile"] = str(metadata["semantics"]["profile"])
    audit["initial_track_offset_m"] = float(
        metadata["physics"]["initial_track_offset_m"]
    )
    return arrays, audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--scene-id", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    output = project_path(root, args.output)
    config_path = root / CONFIG
    video = load_json(root / "configs/video.json")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"marble-run output is not empty: {output}")
    backend, track, source_paths = load_backend(
        root, config_path
    )
    scene_id = args.scene_id
    output.mkdir(parents=True, exist_ok=True)
    collision = materialize_collision_meshes(
        root, output, track, source_paths
    )
    metadata_path = output / "metadata.json"
    metadata = build_metadata(
        root,
        output,
        config_path,
        backend,
        track,
        collision,
        int(args.seed),
        str(args.profile),
        scene_id,
        [int(value) for value in video["resolution"]],
        int(video["samples"]),
    )
    metadata = freeze_metadata(metadata_path, metadata)
    arrays, audit = simulate(root, metadata)
    if not audit["passed"]:
        raise RuntimeError(f"marble-run physics audit failed: {audit}")
    trajectory_path = output / "trajectory.npz"
    temporary = trajectory_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(trajectory_path)
    audit_path = output / "audit.json"
    write_json(audit_path, audit)
    write_simulation_record(
        root=root,
        metadata_path=metadata_path,
        metadata=metadata,
        trajectory_path=trajectory_path,
        audit_path=audit_path,
        record_path=output / "simulation_record.json",
    )
    print(
        json.dumps(
            {"metadata": project_relative(root, metadata_path), "audit": audit},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
