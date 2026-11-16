#!/usr/bin/env python3
"""Compile the metadata of every scene type into one simulation scene."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from tools.core.schema import schema_value
from tools.core.integration_configuration import generic_integration_configuration
from tools.core.json_io import read_json as load_json
from tools.core.paths import join_project_path as _project_path
from tools.core.rigid_geometry import generic_collision_proxy


GENERIC_SCHEMA = "scenario_pybullet_rigid_metadata"
ASSET_SCHEMA = "scenario_asset_proxy_scene"
BILLIARDS_SCHEMA = "scenario_billiards_scene"
BILLIARDS_THREE_SCHEMA = "scenario_billiards_three_object_scene"
PASSIVE_PINBALL_THREE_SCHEMA = 'scenario_passive_pinball_three_object_scene'
MARBLE_RUN_THREE_SCHEMA = 'scenario_marble_run_three_object_scene'
PASSIVE_PINBALL_SCHEMA = "scenario_passive_pinball_scene"
MARBLE_RUN_SCHEMA = "scenario_marble_run_scene"

TWO_OBJECT_MATERIAL_EXTRAS = (
    "rolling_friction", "spinning_friction", "linear_damping", "angular_damping",
)


def _load_bound_json(root: Path, binding: dict[str, Any]) -> dict[str, Any]:
    return load_json(_project_path(root, str(binding["path"])))


def _floats(value: Any) -> list[float]:
    return [float(item) for item in value]


def _identity_objects(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    records = metadata.get("object_identity", {}).get("objects", [])
    return [record for record in records if record.get("role") == "dynamic"]


def _resolved_materials(metadata: dict[str, Any]) -> dict[str, dict[str, float]]:
    records = metadata.get("sweep", {}).get("resolved_object_physics")
    if records is None:
        return {}
    result: dict[str, dict[str, float]] = {}
    for record in records:
        object_id = str(record["object_id"])
        material = record["material"]
        result[object_id] = {
            "mass_kg": float(material["mass_kg"]),
            "contact_friction": float(material["contact_friction"]),
            "contact_restitution": float(material["contact_restitution"]),
        }
    return result


def _material(value: dict[str, Any]) -> dict[str, float]:
    return {
        "mass_kg": float(value["mass_kg"]),
        "contact_friction": float(value["contact_friction"]),
        "contact_restitution": float(value["contact_restitution"]),
    }


def _two_object_material(
    source: dict[str, Any], primary: dict[str, Any]
) -> dict[str, float]:
    """Add the rolling, spinning and damping terms that sweeps keep fixed."""
    result = _material(primary)
    for key in TWO_OBJECT_MATERIAL_EXTRAS:
        result[key] = float(source[key])
    return result


def _variant(metadata: dict[str, Any]) -> dict[str, Any]:
    sweep = metadata.get("sweep")
    if not sweep:
        return {
            "kind": "base",
            "target_object_id": None,
            "target_object_index": None,
            "parameter": None,
            "value": None,
        }
    return {
        "kind": str(sweep.get("kind", "sweep")),
        "target_object_id": sweep.get("target_object_id"),
        "target_object_index": sweep.get("target_object_index"),
        "parameter": sweep.get("parameter"),
        "value": sweep.get("value"),
    }


def _generic_scene(metadata: dict[str, Any]) -> dict[str, Any]:
    simulation = metadata["simulation"]
    source_objects = simulation["objects"]
    resolved = _resolved_materials(metadata)
    objects = []
    for index, source in enumerate(source_objects):
        object_id = str(source["object_id"])
        material = _material(resolved.get(object_id, source["material"]))
        initial = source["initial_state"]
        objects.append(
            {
                "object_id": object_id,
                "object_index": index,
                "collision_proxy": generic_collision_proxy(source),
                "initial_state": {
                    "position_m": _floats(initial["position_m"]),
                    "orientation_quaternion_wxyz": _floats(initial["orientation_quaternion_wxyz"]),
                    "linear_velocity_m_s": _floats(initial["linear_velocity_m_s"]),
                    "angular_velocity_rad_s": _floats(initial["angular_velocity_rad_s"]),
                },
                "material": material,
            }
        )
    return {
        "backend_binding": {
            "backend_id": "pybullet_rigid",
            "adapter_id": "generic_rigid",
        },
        "time": {**copy.deepcopy(simulation["time"]),
                 "simulation_hz": generic_integration_configuration(metadata)["simulation_hz"]},
        "world": copy.deepcopy(simulation["world"]),
        "objects": objects,
        "adapter_payload": {},
    }


def _asset_scene(metadata: dict[str, Any], root: Path) -> dict[str, Any]:
    registry = _load_bound_json(root, metadata["registry"])
    by_id = {str(record["asset_id"]): record for record in registry.get("records", [])}
    dynamic = by_id[str(metadata["assets"]["dynamic_asset_id"])]
    object_id = str(_identity_objects(metadata)[0]["object_id"])
    resolved = _resolved_materials(metadata)
    fallback = metadata["physics"].get("runtime_material")
    if fallback is None:
        proxy_material = dynamic["proxy"]["material"]
        fallback = {
            "mass_kg": metadata["physics"]["mass_kg"],
            "contact_friction": proxy_material["friction"],
            "contact_restitution": proxy_material["restitution"],
        }
    material = _material(resolved.get(object_id, fallback))
    initial = metadata["physics"]["initial_state"]
    static_prop_id = metadata["assets"].get("static_prop_asset_id")
    static_prop_record = None
    if static_prop_id is not None:
        static_prop_record = by_id[str(static_prop_id)]
    backend = _load_bound_json(root, metadata["physics"]["backend_config"])
    return {
        "backend_binding": {
            "backend_id": "pybullet_rigid",
            "adapter_id": "asset_proxy",
        },
        "time": {
            "duration_s": float(metadata["physics"]["duration_s"]),
            "output_fps": int(metadata["physics"]["output_fps"]),
            "simulation_hz": int(metadata["physics"]["simulation_hz"]),
            "frame_count": int(metadata["physics"]["frame_count"]),
        },
        "world": {"gravity_m_s2": [0.0, 0.0, -9.81]},
        "objects": [
            {
                "object_id": object_id,
                "object_index": 0,
                "collision_proxy": copy.deepcopy(dynamic["proxy"]),
                "initial_state": {
                    "position_m": _floats(initial["position_m"]),
                    "orientation_quaternion_xyzw": _floats(initial["orientation_quaternion_xyzw"]),
                    "linear_velocity_m_s": _floats(initial["linear_velocity_m_s"]),
                    "angular_velocity_rad_s": _floats(initial["angular_velocity_rad_s"]),
                },
                "material": material,
            }
        ],
        "adapter_payload": {
            "dynamic_record": copy.deepcopy(dynamic),
            "static_support_binding": copy.deepcopy(
                metadata["physics"]["static_support_binding"]
            ),
            "static_prop_record": copy.deepcopy(static_prop_record),
            "static_prop_binding": copy.deepcopy(metadata["physics"].get("static_prop")),
            "motion_profile": str(metadata["physics"]["motion_profile"]),
            "expected_motion": copy.deepcopy(metadata["physics"]["expected_motion"]),
            "backend": backend,
        },
    }


def _billiards_scene(metadata: dict[str, Any], root: Path) -> dict[str, Any]:
    identities = _identity_objects(metadata)
    physics = metadata["physics"]
    initial_by_id = {
        str(record["object_id"]): record for record in physics["initial_states"]
    }
    resolved = _resolved_materials(metadata)
    backend = _load_bound_json(root, physics["backend_config"])
    dynamics = backend["billiards_rules"]["ball_dynamics"]
    objects = []
    for index, identity in enumerate(identities):
        object_id = str(identity["object_id"])
        initial = initial_by_id[object_id]
        fallback = physics.get("runtime_material") or {
            "mass_kg": physics["ball_mass_kg"],
            "contact_friction": dynamics["lateral_friction"],
            "contact_restitution": dynamics["restitution"],
        }
        material = (
            _two_object_material(dynamics, resolved.get(object_id, fallback))
            if len(identities) == 2
            else _material(resolved.get(object_id, fallback))
        )
        objects.append(
            {
                "object_id": object_id,
                "object_index": index,
                "collision_proxy": {
                    "type": "sphere",
                    "size_m": [2.0 * float(physics["ball_radius_m"])] * 3,
                },
                "initial_state": {
                    "position_m": _floats(initial["position_m"]),
                    "orientation_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "linear_velocity_m_s": _floats(initial["velocity_m_s"]),
                    "angular_velocity_rad_s": [0.0, 0.0, 0.0],
                },
                "material": material,
            }
        )
    two_object = len(objects) == 2
    return {
        "backend_binding": {
            "backend_id": "pybullet_rigid",
            "adapter_id": (
                "billiards_two_object" if two_object else "billiards"
            ),
        },
        "time": {
            "duration_s": float(physics["duration_s"]),
            "output_fps": int(physics["output_fps"]),
            "simulation_hz": int(physics["simulation_hz"]),
            "frame_count": int(physics["frame_count"]),
        },
        "world": {"gravity_m_s2": [0.0, 0.0, -9.81]},
        "objects": objects,
        "adapter_payload": {
            "static_support_binding": copy.deepcopy(physics["static_support_binding"]),
            "profile": str(physics["profile"]),
            "backend": backend,
            "two_object_quality": copy.deepcopy(
                physics.get("two_object_quality")
            ),
        },
    }


def _three_sphere_objects(metadata):
    objects = []
    for index, source in enumerate(metadata['simulation']['objects']):
        material = _two_object_material(source['material'], source['material'])
        state = source['initial_state']; w, x, y, z = _floats(state['orientation_quaternion_wxyz'])
        objects.append({'object_id':source['object_id'], 'object_index':index,
            'collision_proxy':copy.deepcopy(source['collision_proxy']), 'material':material,
            'initial_state':{'position_m':_floats(state['position_m']),
                'orientation_quaternion_xyzw':[x,y,z,w],
                'linear_velocity_m_s':_floats(state['linear_velocity_m_s']),
                'angular_velocity_rad_s':_floats(state['angular_velocity_rad_s'])}})
    return objects


def _billiards_three_scene(metadata: dict[str, Any], root: Path) -> dict[str, Any]:
    physics = metadata['physics']
    objects = _three_sphere_objects(metadata)
    backend = _load_bound_json(root, physics['backend_config'])
    return {'backend_binding':{'backend_id':'pybullet_rigid', 'adapter_id':'billiards_three_object'},
        'time':{key:physics[key] for key in ('duration_s','output_fps','simulation_hz','frame_count')},
        'world':{'gravity_m_s2':[0.,0.,-9.81]}, 'objects':objects,
        'adapter_payload':{'static_support_binding':copy.deepcopy(physics['static_support_binding']),
                          'backend':backend, 'profile':'chain_transfer'}}


def _pinball_three_scene(metadata, root):
    p=metadata['physics'];backend=_load_bound_json(root,p['backend_config'])
    return {'backend_binding':{'backend_id':'pybullet_rigid','adapter_id':'passive_pinball_three_object'},
        'time':copy.deepcopy(metadata['simulation']['time']),'world':copy.deepcopy(metadata['simulation']['world']),
        'objects':_three_sphere_objects(metadata),'adapter_payload':{'backend':backend,'fixture':copy.deepcopy(p['fixture']),
        'fixture_source':copy.deepcopy(p['fixture_source']),'profile':p['profile']}}


def _marble_three_scene(metadata, root):
    p=metadata['physics'];backend=_load_bound_json(root,p['backend_config'])
    return {'backend_binding':{'backend_id':'pybullet_rigid','adapter_id':'marble_run_three_object'},
        'time':copy.deepcopy(metadata['simulation']['time']),'world':copy.deepcopy(metadata['simulation']['world']),
        'objects':_three_sphere_objects(metadata),'adapter_payload':{'backend':backend,'fixture':copy.deepcopy(p['fixture']),'profile':p['profile']}}


def _single_sphere_fixture_scene(
    metadata: dict[str, Any],
    *,
    adapter_id: str,
) -> dict[str, Any]:
    simulation = metadata["simulation"]
    source = simulation["objects"][0]
    object_id = str(source["object_id"])
    proxy = source["collision_proxy"]
    physics = metadata["physics"]
    profile = str(physics["profile"])
    resolved = _resolved_materials(metadata)
    material = _material(resolved.get(object_id, source["material"]))
    initial = source["initial_state"]
    return {
        "backend_binding": {
            "backend_id": "pybullet_rigid",
            "adapter_id": adapter_id,
        },
        "time": copy.deepcopy(simulation["time"]),
        "world": copy.deepcopy(simulation["world"]),
        "objects": [
            {
                "object_id": object_id,
                "object_index": 0,
                "collision_proxy": copy.deepcopy(proxy),
                "initial_state": {
                    "position_m": _floats(initial["position_m"]),
                    "orientation_quaternion_xyzw": _floats(initial["orientation_quaternion_xyzw"]),
                    "linear_velocity_m_s": _floats(initial["linear_velocity_m_s"]),
                    "angular_velocity_rad_s": _floats(initial["angular_velocity_rad_s"]),
                },
                "material": material,
            }
        ],
        "adapter_payload": {
            "profile": profile,
            "fixture": copy.deepcopy(physics["fixture"]),
            "quality": copy.deepcopy(physics["quality"]),
        },
    }


def _two_sphere_fixture_scene(
    metadata: dict[str, Any],
    root: Path,
    *,
    adapter_id: str,
) -> dict[str, Any]:
    simulation = metadata["simulation"]
    source_objects = simulation["objects"]
    source_ids = [str(record["object_id"]) for record in source_objects]
    physics = metadata["physics"]
    backend = _load_bound_json(root, physics["backend_config"])
    profile = str(physics["profile"])
    quality = physics.get("two_object_quality")
    resolved = _resolved_materials(metadata)
    objects = []
    for index, source in enumerate(source_objects):
        proxy = source["collision_proxy"]
        initial = source["initial_state"]
        objects.append(
            {
                "object_id": source_ids[index],
                "object_index": index,
                "collision_proxy": copy.deepcopy(proxy),
                "initial_state": {
                    "position_m": _floats(initial["position_m"]),
                    "orientation_quaternion_xyzw": _floats(initial["orientation_quaternion_xyzw"]),
                    "linear_velocity_m_s": _floats(initial["linear_velocity_m_s"]),
                    "angular_velocity_rad_s": _floats(initial["angular_velocity_rad_s"]),
                },
                "material": _two_object_material(
                    source["material"],
                    resolved.get(source_ids[index], source["material"]),
                ),
            }
        )
    return {
        "backend_binding": {
            "backend_id": "pybullet_rigid",
            "adapter_id": adapter_id,
        },
        "time": copy.deepcopy(simulation["time"]),
        "world": copy.deepcopy(simulation["world"]),
        "objects": objects,
        "adapter_payload": {
            "profile": profile,
            "fixture": copy.deepcopy(physics["fixture"]),
            "fixture_source": copy.deepcopy(physics.get("fixture_source")),
            "quality": copy.deepcopy(quality),
            "backend": backend,
        },
    }


def _passive_pinball_scene(metadata: dict[str, Any], root: Path) -> dict[str, Any]:
    if len(_identity_objects(metadata)) == 2:
        return _two_sphere_fixture_scene(
            metadata,
            root,
            adapter_id="passive_pinball_two_object",
        )
    return _single_sphere_fixture_scene(
        metadata,
        adapter_id="passive_pinball",
    )


def _marble_run_scene(metadata: dict[str, Any], root: Path) -> dict[str, Any]:
    if len(_identity_objects(metadata)) == 2:
        return _two_sphere_fixture_scene(
            metadata,
            root,
            adapter_id="marble_run_two_object",
        )
    return _single_sphere_fixture_scene(
        metadata,
        adapter_id="marble_run",
    )


def compile_resolved_scene(metadata: dict[str, Any], root: Path) -> dict[str, Any]:
    """Compile one scene into the format shared by all simulators."""
    schema = str(schema_value(metadata.get("schema_version", "")))
    if schema == GENERIC_SCHEMA:
        compiled = _generic_scene(metadata)
    else:
        compiler = {
            ASSET_SCHEMA: _asset_scene,
            BILLIARDS_SCHEMA: _billiards_scene,
            BILLIARDS_THREE_SCHEMA: _billiards_three_scene,
            PASSIVE_PINBALL_SCHEMA: _passive_pinball_scene,
            PASSIVE_PINBALL_THREE_SCHEMA: _pinball_three_scene,
            MARBLE_RUN_THREE_SCHEMA: _marble_three_scene,
            MARBLE_RUN_SCHEMA: _marble_run_scene,
        }[schema]
        compiled = compiler(metadata, root)
    return {
        "scene_id": str(metadata["scene_id"]),
        "source_schema_version": schema,
        "variant": _variant(metadata),
        **compiled,
        "source_metadata": copy.deepcopy(metadata),
    }
