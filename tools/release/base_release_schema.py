#!/usr/bin/env python3
"""Sample format of the published dataset."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from tools.core.schema import schema_value
from tools.core.json_io import write_json_atomic_sorted as write_json
from tools.dataset_contract.camera_contract import camera_clipping_range
from tools.physics.contact_configuration import contact_processing_threshold
from tools.physics.solver_configuration import SPECIALIZED_SPHERE_ADAPTERS, resolved_solver_configuration

BASE_SAMPLE_SCHEMA = "scenario_base_sample"
SWEEP_SAMPLE_SCHEMA = "scenario_sweep_sample"
TRAJECTORY_SCHEMA = "scenario_object_trajectory"
FIXTURE_SCHEMA = "scenario_static_fixture"

SAMPLE_LAYOUT_CONTRACT = {
    "sample_directory": "{family}/{scene_id}",
    "metadata": "metadata.json",
    "trajectory": "trajectory.npz",
    "video": "video.mp4",
    "fixture": "fixtures/{metadata.physics.fixture.sha256}.json",
}
ASSET_LABELS = {
    "decorated dinner plate": "decorated dinner plate",
    "plastic cup": "plastic cup",
    "toy car": "toy car",
    "glass bottle": "glass bottle",
    "a wooden crate": "wooden crate",
    "rubber band ball": "rubber band ball",
    "gas cylinder": "gas cylinder",
    "remote control": "remote control",
    "ceramic bowl": "ceramic bowl",
    "modern generic smartphone": "smartphone",
    "tin can": "tin can",
    "baluster vase, from a five piece garniture": "baluster vase",
    "ceramic mug": "ceramic mug",
    "closed magazine": "closed magazine",
    "tools / 4 way lug wrench": "four-way lug wrench",
    "cardboard box": "cardboard box",
}

TRAJECTORY_FIELDS = (
    "schema_version",
    "object_ids",
    "time_s",
    "position_m",
    "quaternion_wxyz",
    "linear_velocity_m_s",
    "angular_velocity_rad_s",
    "contact_count",
)

def materialized_file(path: Path, source: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source.resolve(), path)
    except OSError:
        if path.exists():
            raise
        shutil.copy2(source, path)


def write_content_addressed_json(root: Path, directory: str, value: Any) -> str:
    payload = (
        json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    relative = Path(directory) / f"{digest}.json"
    target = root / relative
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}-{time.time_ns()}")
        try:
            temporary.write_bytes(payload)
            try:
                os.link(temporary, target)
            except FileExistsError:
                pass
        finally:
            temporary.unlink(missing_ok=True)
    return digest


def write_deterministic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Write an NPZ whose bytes do not depend on wall-clock ZIP timestamps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp-{os.getpid()}-{time.time_ns()}.npz")
    try:
        with zipfile.ZipFile(
            temporary,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as archive:
            for key, raw in arrays.items():
                array = np.asarray(raw)
                payload = io.BytesIO()
                np.lib.format.write_array(payload, array, allow_pickle=False)
                info = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, payload.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _without_none(value: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): copy.deepcopy(item) for key, item in value.items() if item is not None}


def canonical_quaternion_sign(value: Any) -> list[float]:
    quaternion = np.asarray(value, dtype=np.float64)
    for component in quaternion:
        if abs(float(component)) > 1.0e-12:
            if component < 0.0:
                quaternion = -quaternion
            break
    return [float(item) for item in quaternion]


def canonical_trajectory(
    source: Path,
    initial_quaternions: list[list[float]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return the published trajectory arrays with sign-continuous quaternions."""
    with np.load(source, allow_pickle=False) as archive:
        arrays = {"schema_version": np.asarray(TRAJECTORY_SCHEMA)}
        arrays.update(
            {
                key: np.array(archive[key], copy=True)
                for key in TRAJECTORY_FIELDS
                if key != "schema_version"
            }
        )
        inertia = np.asarray(archive["inertia_diagonal_kg_m2"], dtype=np.float64)

    object_ids = np.asarray(arrays["object_ids"]).tolist()
    time_s = np.asarray(arrays["time_s"], dtype=np.float64)
    position = np.asarray(arrays["position_m"], dtype=np.float64)
    quaternion = np.asarray(arrays["quaternion_wxyz"], dtype=np.float64)
    linear = np.asarray(arrays["linear_velocity_m_s"], dtype=np.float64)
    angular = np.asarray(arrays["angular_velocity_rad_s"], dtype=np.float64)
    contact = np.asarray(arrays["contact_count"], dtype=np.int32)
    frame_count, object_count = len(time_s), len(object_ids)
    if initial_quaternions is not None:
        initial = np.asarray(initial_quaternions, dtype=np.float64)
        for object_index in range(object_count):
            if float(np.dot(quaternion[0, object_index], initial[object_index])) < 0.0:
                quaternion[0, object_index] *= -1.0
            for frame in range(1, frame_count):
                if float(
                    np.dot(
                        quaternion[frame - 1, object_index],
                        quaternion[frame, object_index],
                    )
                ) < 0.0:
                    quaternion[frame, object_index] *= -1.0
    arrays.update(
        {
            "time_s": time_s,
            "position_m": position,
            "quaternion_wxyz": quaternion,
            "linear_velocity_m_s": linear,
            "angular_velocity_rad_s": angular,
            "contact_count": contact,
        }
    )
    return arrays, {
        "object_ids": object_ids,
        "inertia_diagonal_kg_m2": inertia,
    }


def _orientation_wxyz(initial: Mapping[str, Any]) -> list[float]:
    if "orientation_quaternion_wxyz" in initial:
        value = [float(item) for item in initial["orientation_quaternion_wxyz"]]
    else:
        x, y, z, w = [float(item) for item in initial["orientation_quaternion_xyzw"]]
        value = [w, x, y, z]
    return canonical_quaternion_sign(value)


def _compact_camera(
    source: Mapping[str, Any],
    render_record: Mapping[str, Any],
    render_metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    candidate = _mapping(render_record.get("camera"))
    if not candidate and render_metadata:
        candidate = _mapping(_mapping(render_metadata.get("visualization")).get("camera"))
    if not candidate:
        candidate = _mapping(source.get("camera"))
    sensor_width = candidate.get("sensor_width_mm")
    if sensor_width is None:
        sensor_width = _mapping(source.get("camera")).get("sensor_width_mm")
    result = {
        "position_m": [float(item) for item in candidate["position_m"]],
        "target_m": [float(item) for item in candidate["target_m"]],
        "focal_length_mm": float(candidate["focal_length_mm"]),
        "sensor_width_mm": float(sensor_width),
    }
    source_camera = _mapping(source.get("camera"))
    result["clip_start_m"], result["clip_end_m"] = camera_clipping_range(
        {**source_camera, **candidate}
    )
    return result


def _dynamic_material_extras(
    source: Mapping[str, Any],
    resolved_scene: Mapping[str, Any],
    object_id: str,
) -> dict[str, float]:
    """Recover non-swept dynamics that were applied by the simulator."""
    candidates: list[Mapping[str, Any]] = []
    simulation = _mapping(source.get("simulation"))
    for raw in simulation.get("objects", []):
        record = _mapping(raw)
        if str(record.get("object_id")) == object_id:
            candidates.append(_mapping(record.get("material")))

    adapter_payload = _mapping(resolved_scene.get("adapter_payload"))
    backend = _mapping(adapter_payload.get("backend"))
    adapter_id = str(_mapping(resolved_scene.get("backend_binding")).get("adapter_id"))
    if adapter_id == "asset_proxy":
        candidates.append(
            _mapping(
                _mapping(
                    _mapping(backend.get("asset_proxy_rules")).get("contact")
                ).get("dynamic_defaults")
            )
        )
    elif adapter_id in {"billiards", "billiards_two_object", "billiards_three_object"}:
        candidates.append(
            _mapping(
                _mapping(backend.get("billiards_rules")).get("ball_dynamics")
            )
        )

    result: dict[str, float] = {}
    for key in (
        "rolling_friction",
        "spinning_friction",
        "linear_damping",
        "angular_damping",
    ):
        for candidate in candidates:
            if candidate.get(key) is not None:
                result[key] = float(candidate[key])
                break
    return result


def _solver_contract(
    adapter_id: str,
    source: Mapping[str, Any],
    resolved_scene: Mapping[str, Any],
) -> dict[str, Any]:
    if adapter_id == "generic_rigid" or adapter_id in SPECIALIZED_SPHERE_ADAPTERS:
        return resolved_solver_configuration(adapter_id, source, resolved_scene)
    payload = _mapping(resolved_scene.get("adapter_payload"))
    backend = _mapping(payload.get("backend"))
    if adapter_id == "asset_proxy":
        engine = _mapping(_mapping(backend.get("asset_proxy_rules")).get("engine"))
        result = {
            "solver_iterations": int(_mapping(backend.get("engine"))["solver_iterations"]),
            "deterministic_overlapping_pairs": True,
            "restitution_velocity_threshold_m_s": float(engine["restitution_velocity_threshold_m_s"]),
            "enable_cone_friction": bool(engine["enable_cone_friction"]),
            "use_split_impulse": bool(engine["use_split_impulse"]),
        }
    elif adapter_id == "billiards":
        engine = _mapping(_mapping(backend.get("billiards_rules")).get("engine"))
        result = {
            "solver_iterations": int(engine["solver_iterations"]),
            "deterministic_overlapping_pairs": True,
            "restitution_velocity_threshold_m_s": float(engine["restitution_velocity_threshold_m_s"]),
            "enable_cone_friction": bool(engine["enable_cone_friction"]),
            "use_split_impulse": bool(engine["use_split_impulse"]),
        }
    else:
        result = copy.deepcopy(_mapping(_mapping(source.get("physics")).get("engine")))
    if "iterations" in result:
        result["solver_iterations"] = result.pop("iterations")
    allowed = {
        "solver_iterations",
        "deterministic_overlapping_pairs",
        "restitution_velocity_threshold_m_s",
        "enable_cone_friction",
        "use_split_impulse",
        "contact_breaking_threshold_m",
    }
    return {
        key: copy.deepcopy(value)
        for key, value in result.items()
        if key in allowed
    }


def _normalized_label(family: str, value: str) -> str:
    label = value.strip().lower()
    if family == "generic":
        match = re.fullmatch(r"physassets\s+\d+\s+(.+)", label)
        if match is not None:
            return match.group(1)
    elif family == "asset":
        if label in ASSET_LABELS:
            return ASSET_LABELS[label]
    elif family == "billiards" and label == "object 1":
        return "cue ball"
    return label


def _normalized_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _clean_text(
    family: str,
    source: Mapping[str, Any],
    labels: Mapping[str, str],
) -> dict[str, Any]:
    identity_text = _mapping(_mapping(source.get("object_identity")).get("text"))
    caption = str(identity_text.get("caption", ""))
    search_start = 0
    normalized_surfaces = []
    for raw in identity_text.get("object_mentions", []):
        mention = _mapping(raw)
        object_id = str(mention.get("object_id", ""))
        old_surface = str(mention.get("text", ""))
        start = caption.find(old_surface, search_start)
        surface = f"the {labels[object_id]}"
        caption = caption[:start] + surface + caption[start + len(old_surface) :]
        search_start = start + len(surface)
        normalized_surfaces.append((object_id, surface))
    if family == "generic":
        caption = caption.replace(" 1obj scenario", " scenario")
    if family in {"asset", "billiards"}:
        caption = re.sub(r" on the sketchfab bg [0-9a-f]{32}(?=\.)", "", caption)
        caption = re.sub(
            r" on the support [a-z0-9 ]+ [0-9a-f]{8}(?=\.)",
            " on the support",
            caption,
        )
    caption = re.sub(r"\s+", " ", caption).strip()
    mentions = []
    search_start = 0
    for object_id, surface in normalized_surfaces:
        start = caption.find(surface, search_start)
        mentions.append(
            {"object_id": object_id, "char_span": [start, start + len(surface)]}
        )
        search_start = start + len(surface)
    return {"caption": caption, "object_mentions": mentions}


def _compact_semantics(source: Mapping[str, Any]) -> dict[str, Any]:
    semantic_sampling = _mapping(source.get("semantic_sampling"))
    dimensions = _mapping(semantic_sampling.get("five_dimensions"))
    if dimensions:
        motion = _mapping(dimensions.get("motion"))
        support = _mapping(dimensions.get("support_interaction"))
        observation = _mapping(dimensions.get("camera_observation"))
        appearance = _mapping(dimensions.get("appearance_lighting"))
        return {
            "motion": _without_none(
                {key: motion.get(key) for key in ("family", "subtype", "direction", "trajectory_extent")}
            ),
            "support": _without_none(
                {
                    key: support.get(key)
                    for key in (
                        "scene_class",
                        "support_type",
                        "support_layout",
                        "scene_theme",
                    )
                }
            ),
            "observation": _without_none(
                {
                    key: observation.get(key)
                    for key in ("camera_profile", "observation_intent", "structure_context")
                }
            ),
            "appearance": _without_none(
                {
                    key: appearance.get(key)
                    for key in ("surface_family", "environment_category", "contrast_policy", "hdri_role")
                }
            ),
        }
    semantics = _mapping(source.get("semantics"))
    if semantics:
        return _without_none(
            {
                "profile": (
                    semantics.get("motion_profile") or semantics.get("profile")
                    if (semantics.get("dynamic_object_count") == 2
                        or schema_value(source.get('schema_version')) in {'scenario_billiards_three_object_scene','scenario_passive_pinball_three_object_scene','scenario_marble_run_three_object_scene'})
                    else semantics.get("profile")
                ),
                "description": semantics.get("description"),
            }
        )
    physics = _mapping(source.get("physics"))
    return _without_none(
        {
            "profile": physics.get("motion_profile") or physics.get("profile"),
            "description": source.get("dynamic_asset_name"),
        }
    )


def _compact_generic_object_annotations(
    source: Mapping[str, Any], object_ids: list[str]
) -> dict[str, dict[str, Any]]:
    """Read single-object or explicit multi-object sampling semantics."""

    dimensions = _mapping(
        _mapping(source.get("semantic_sampling")).get("five_dimensions")
    )
    plural = dimensions.get("foreground_objects")
    if plural is None:
        records = [{"object_id": object_ids[0], **dict(dimensions["foreground_object"])}]
    else:
        records = [_mapping(value) for value in plural]
    return {
        str(record.get("object_id", "")): _without_none(
            {
                key: record.get(key)
                for key in ("semantic_category", "scale_bin", "uniform_scale")
            }
        )
        for record in records
    }


def _compact_environment(source: Mapping[str, Any]) -> dict[str, Any] | None:
    environment = _mapping(_mapping(source.get("appearance")).get("hdri"))
    if not environment:
        environment = _mapping(_mapping(source.get("render")).get("environment"))
    if not environment:
        return None
    return _without_none(
        {
            key: environment.get(key)
            for key in ("name", "role", "strength", "rotation_degrees")
        }
    )


def _compact_material_bindings(source: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    materials = _mapping(_mapping(source.get("appearance")).get("materials"))
    for role, raw in materials.items():
        binding = _mapping(raw)
        record = _mapping(binding.get("record"))
        compact = _without_none(
            {
                "asset_id": record.get("asset_id"),
                "texture_scale": binding.get("texture_scale"),
                "semantic_color_srgb": binding.get("semantic_color_srgb"),
                "semantic_color_mix": binding.get("semantic_color_mix"),
            }
        )
        if compact:
            result[str(role)] = compact
    return result


def _fixture_descriptor(source: Mapping[str, Any]) -> dict[str, Any]:
    physics = _mapping(source.get("physics"))
    support_binding = _mapping(physics.get("static_support_binding"))
    simulation_support = _mapping(_mapping(source.get("simulation")).get("support"))
    semantics = _mapping(source.get("semantics"))
    assets = _mapping(source.get("assets"))
    return _without_none(
        {
            "id": (
                assets.get("support_asset_id")
                or semantics.get("profile")
                or simulation_support.get("semantic_type")
            ),
            "representation": (
                _mapping(physics.get("fixture")).get("representation")
                or support_binding.get("representation")
                or simulation_support.get("collision_authority")
            ),
        }
    )


def _strip_visual_fields(value: Any) -> Any:
    if isinstance(value, list):
        return [_strip_visual_fields(item) for item in value]
    if not isinstance(value, dict):
        return copy.deepcopy(value)
    result = {}
    for key, item in value.items():
        if key in {
            "visual",
            "color_rgba",
            "source_path",
            "source_sha256",
            "review",
            "admission",
            "diagnostics",
        }:
            continue
        result[key] = _strip_visual_fields(item)
    return result


def build_fixture_payload(
    adapter_id: str,
    source: Mapping[str, Any],
    resolved_scene: Mapping[str, Any],
) -> dict[str, Any]:
    payload = _mapping(resolved_scene.get("adapter_payload"))
    if adapter_id == "generic_rigid":
        physical = {
            "support": copy.deepcopy(_mapping(source.get("simulation"))["support"])
        }
        # Every static environment body and its contact dynamics are part of the
        # simulated fixture, even if no object touched it in this trajectory.
        environment = _mapping(source["environment_binding"])
        physical["environment"] = {
            "colliders": copy.deepcopy(environment["colliders"]),
            "dynamics": copy.deepcopy(environment["dynamics"]),
        }
    elif adapter_id == "asset_proxy":
        backend = _mapping(payload.get("backend"))
        contact = _mapping(_mapping(backend.get("asset_proxy_rules")).get("contact"))
        physical = {
            "static_support_binding": copy.deepcopy(payload["static_support_binding"]),
            "static_prop_record": copy.deepcopy(payload.get("static_prop_record")),
            "static_prop_binding": copy.deepcopy(payload.get("static_prop_binding")),
            "static_dynamics": {
                "ground": copy.deepcopy(contact["ground"]),
                "support": copy.deepcopy(contact["support"]),
                "static_prop": copy.deepcopy(contact["static_prop"]),
            },
        }
    elif adapter_id in {"billiards", "billiards_two_object", "billiards_three_object"}:
        rules = _mapping(_mapping(payload.get("backend")).get("billiards_rules"))
        physical = {
            "static_support_binding": copy.deepcopy(payload["static_support_binding"]),
            "support_dynamics": copy.deepcopy(rules["support_dynamics"]),
        }
    else:
        physical = {"fixture": copy.deepcopy(payload["fixture"])}
    return {
        "schema_version": FIXTURE_SCHEMA,
        "adapter_id": adapter_id,
        "physical": _strip_visual_fields(physical),
    }


def localize_fixture_assets(
    value: Any,
    *,
    project_root: Path,
    release_root: Path,
    context: tuple[str, ...] = (),
) -> Any:
    if isinstance(value, list):
        return [
            localize_fixture_assets(
                item,
                project_root=project_root,
                release_root=release_root,
                context=context + (str(index),),
            )
            for index, item in enumerate(value)
        ]
    if not isinstance(value, dict):
        return copy.deepcopy(value)
    result = {
        str(key): localize_fixture_assets(
            item,
            project_root=project_root,
            release_root=release_root,
            context=context + (str(key),),
        )
        for key, item in value.items()
    }
    is_collision_asset = (
        isinstance(result.get("path"), str)
        and isinstance(result.get("sha256"), str)
        and any(part in {"mesh", "collision"} for part in context)
        and "visual" not in context
    )
    is_environment_mesh = (
        result.get("primitive") == "static_concave_mesh"
        and "environment" in context
        and "colliders" in context
    )
    if is_collision_asset or is_environment_mesh:
        path_key, digest_key = (
            ("mesh_path", "mesh_sha256") if is_environment_mesh else ("path", "sha256")
        )
        source = Path(result[path_key])
        if not source.is_absolute():
            source = project_root / source
        suffix = source.suffix.lower() or ".bin"
        relative = Path("fixture_assets") / f"{result[digest_key]}{suffix}"
        target = release_root / relative
        if not target.exists():
            try:
                materialized_file(target, source)
            except FileExistsError:
                pass
        result[path_key] = relative.as_posix()
    return result


def _compact_lighting(render_record: Mapping[str, Any]) -> dict[str, Any] | None:
    adaptation = _mapping(render_record.get("lighting_adaptation"))
    if not adaptation:
        return None
    return _without_none(
        {
            "exposure_ev": adaptation.get("result_exposure_ev"),
            "world_strength_scale": adaptation.get("world_strength_scale"),
            "fill_light_scale": adaptation.get("fill_light_scale"),
        }
    )


def _source_base_color_by_id(source: Mapping[str, Any]) -> dict[str, Any]:
    result = {}
    simulation = _mapping(source.get("simulation"))
    for raw in simulation.get("objects", []):
        record = _mapping(raw)
        visual = _mapping(record.get("visual"))
        if record.get("object_id") and visual.get("color_rgba") is not None:
            result[str(record["object_id"])] = copy.deepcopy(visual["color_rgba"])
    return result


def _compact_collision_proxy(raw: Mapping[str, Any]) -> dict[str, Any]:
    proxy = copy.deepcopy(raw)
    if "colliders" in proxy:
        return {
            "type": "compound",
            "colliders": [
                {
                    key: copy.deepcopy(collider[key])
                    for key in ("shape", "size_m", "position_m", "rotation_euler_degrees")
                }
                for collider in proxy["colliders"]
            ],
        }
    if proxy.get("type") == "sphere" and "size_m" in proxy:
        return {"type": "sphere", "radius_m": float(proxy["size_m"][0]) / 2.0}
    return proxy


def _compact_objects(
    family: str,
    source: Mapping[str, Any],
    resolved_scene: Mapping[str, Any],
    trajectory_info: Mapping[str, Any],
    fixture_id: str,
    billiards_templates: Mapping[str, Mapping[str, str]] | None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    identity = _mapping(source.get("object_identity"))
    identities = {
        str(record["object_id"]): _mapping(record)
        for record in identity.get("objects", [])
    }
    resolved_objects = [_mapping(value) for value in resolved_scene.get("objects", [])]
    object_ids = list(trajectory_info["object_ids"])
    base_color_by_id = _source_base_color_by_id(source)
    inertia = np.asarray(trajectory_info["inertia_diagonal_kg_m2"], dtype=np.float64)
    source_objects = {
        str(_mapping(value).get("object_id")): _mapping(value)
        for value in _mapping(source.get("simulation")).get("objects", [])
    }
    result = []
    labels: dict[str, str] = {}
    for array_index, (object_id, raw) in enumerate(zip(object_ids, resolved_objects)):
        record = identities[object_id]
        labels[object_id] = _normalized_label(
            family, str(record.get("semantic_label", object_id))
        )
        material = _mapping(raw.get("material"))
        extra_material = _dynamic_material_extras(source, resolved_scene, object_id)
        initial = _mapping(raw.get("initial_state"))
        adapter_id = str(_mapping(resolved_scene.get("backend_binding")).get("adapter_id"))
        compact = {
            "object_id": object_id,
            "object_valid": True,
            "collision_proxy": _compact_collision_proxy(_mapping(raw["collision_proxy"])),
            "material": {
                "mass_kg": float(material["mass_kg"]),
                "contact_friction": float(material["contact_friction"]),
                "contact_restitution": float(material["contact_restitution"]),
                **extra_material,
                "contact_processing_threshold_m": contact_processing_threshold(resolved_scene),
            },
            "inertia_diagonal_kg_m2": [float(item) for item in inertia[array_index]],
            "initial_state": {
                "position_m": [float(item) for item in initial["position_m"]],
                "quaternion_wxyz": _orientation_wxyz(initial),
                "linear_velocity_m_s": [float(item) for item in initial["linear_velocity_m_s"]],
                "angular_velocity_rad_s": [float(item) for item in initial["angular_velocity_rad_s"]],
            },
        }
        if adapter_id != "billiards_three_object" and record.get("asset_id") is not None:
            compact["asset_id"] = str(record["asset_id"])
        if adapter_id == "generic_rigid":
            size_m = source_objects[object_id]["geometry"]["size_m"]
            compact["ccd_swept_sphere_radius_m"] = 0.22 * min(float(value) for value in size_m)
        if object_id in base_color_by_id:
            compact["visual"] = {
                "base_color_srgb_rgba": base_color_by_id[object_id]
            }
        if family == "billiards":
            templates = _mapping((billiards_templates or {}).get(fixture_id))
            if adapter_id == "billiards_three_object":
                role = source_objects[object_id]['visual_profile']['material_slot']
            else:
                role = f"object_ball_{array_index + 1}" if adapter_id == "billiards_two_object" else object_id
            compact["visual"] = {
                "material_template": {
                    "source_fixture_asset_id": fixture_id,
                    "source_object_name": str(templates[role]),
                }
            }
        result.append(compact)
    return result, labels


def _build_sample_metadata(
    *,
    sample_kind: str,
    sweep: Mapping[str, Any] | None,
    family: str,
    group_id: str,
    source: Mapping[str, Any],
    source_metadata_sha256: str,
    resolved_scene: Mapping[str, Any],
    render_record: Mapping[str, Any],
    render_metadata: Mapping[str, Any] | None,
    trajectory_info: Mapping[str, Any],
    fixture_sha256: str,
    billiards_templates: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    scene_id = str(source["scene_id"])
    fixture_identity = _fixture_descriptor(source)
    objects, labels = _compact_objects(
        family,
        source,
        resolved_scene,
        trajectory_info,
        str(fixture_identity["id"]),
        billiards_templates,
    )
    camera = _compact_camera(source, render_record, render_metadata)
    render_config = source.get("render_request") or source.get("render")
    render_samples = render_record.get("render_samples")
    if render_samples is None:
        render_samples = render_config.get("samples")
    visual: dict[str, Any] = {
        "camera": camera,
        "render_samples": int(render_samples),
    }
    environment = _compact_environment(source)
    if environment:
        visual["environment"] = environment
    materials = _compact_material_bindings(source)
    materials.pop("dynamic_object", None)
    if materials:
        visual["materials"] = materials
    static_prop = _mapping(source.get("assets")).get("static_prop_asset_id")
    if static_prop is not None:
        visual["assets"] = {"static_prop_asset_id": str(static_prop)}
    lighting = _compact_lighting(render_record)
    if lighting:
        visual["lighting"] = lighting

    semantics = _compact_semantics(source)
    annotations_by_id: dict[str, dict[str, Any]] = {}
    if family == "generic":
        annotations_by_id = _compact_generic_object_annotations(
            source, [str(record["object_id"]) for record in objects]
        )
    semantic_objects = []
    for physics_object in objects:
        object_id = str(physics_object["object_id"])
        semantic_object = {
            "object_id": object_id,
            "semantic_label": labels[object_id],
        }
        if object_id in annotations_by_id:
            semantic_object.update(copy.deepcopy(annotations_by_id[object_id]))
        semantic_objects.append(semantic_object)
    semantics["objects"] = semantic_objects
    appearance = semantics.get("appearance")
    if not isinstance(appearance, dict):
        appearance = {}
    environment = _mapping(visual.get("environment"))
    if appearance.get("hdri_role") == environment.get("role"):
        appearance.pop("hdri_role", None)
    support = semantics.get("support")
    if not isinstance(support, dict):
        support = {}
    if support.get("support_type") == fixture_identity.get("id"):
        support.pop("support_type", None)
    if len(semantic_objects) == 1 and "description" in semantics:
        identity_objects = _mapping(source.get("object_identity")).get("objects", [])
        redundant_labels = {_normalized_text(semantic_objects[0]["semantic_label"])}
        redundant_labels.update(
            _normalized_text(_mapping(value).get("semantic_label", ""))
            for value in identity_objects
        )
        if _normalized_text(semantics["description"]) in redundant_labels:
            semantics.pop("description")
    text = _clean_text(family, source, labels)

    backend = _mapping(resolved_scene.get("backend_binding"))
    physics: dict[str, Any] = {
        "backend": _without_none(
            {key: backend.get(key) for key in ("backend_id", "adapter_id")}
        ),
        "time": {
            key: copy.deepcopy(resolved_scene["time"][key])
            for key in ("duration_s", "output_fps", "simulation_hz")
        },
        "world": {
            "gravity_m_s2": [
                float(item) for item in resolved_scene["world"]["gravity_m_s2"]
            ]
        },
        "objects": objects,
        "solver": _solver_contract(str(backend["adapter_id"]), source, resolved_scene),
        "fixture": {
            **fixture_identity,
            "sha256": fixture_sha256,
        },
    }

    metadata = {
        "schema_version": (
            BASE_SAMPLE_SCHEMA if sample_kind == "base" else SWEEP_SAMPLE_SCHEMA
        ),
        "scene_id": scene_id,
        "group_id": group_id,
        "family": family,
        "sample_kind": sample_kind,
        "sweep": copy.deepcopy(dict(sweep)) if sweep is not None else None,
        "seed": int(source["seed"]),
        "semantics": semantics,
        "physics": physics,
        "visual": visual,
        "text": text,
        "artifacts": {"trajectory": {}, "video": {}},
        # SCENARIO finds the generation metadata of each sample by this hash.
        "lineage": {"source_generation_metadata_sha256": source_metadata_sha256},
    }
    if sweep is None:
        metadata.pop("sweep")
    return metadata


def _materialize_sample(
    *,
    sample_kind: str,
    sweep: Mapping[str, Any] | None,
    target: Path,
    family: str,
    group_id: str,
    source: Mapping[str, Any],
    source_metadata_sha256: str,
    resolved_scene: Mapping[str, Any],
    render_record: Mapping[str, Any],
    trajectory_source_path: Path,
    video_source_path: Path,
    release_root: Path,
    source_project_root: Path,
    billiards_templates: Mapping[str, Mapping[str, str]] | None = None,
    render_metadata: Mapping[str, Any] | None = None,
) -> tuple[dict[str, str], str]:
    """Materialize one compact sample from generation artifacts."""
    source = dict(source)
    resolved_scene = dict(resolved_scene)
    render_record = dict(render_record)
    render_metadata = dict(render_metadata) if render_metadata is not None else None
    scene_id = str(source.get("scene_id", ""))
    resolved_objects = [_mapping(value) for value in resolved_scene.get("objects", [])]
    initial_quaternions = [
        _orientation_wxyz(_mapping(value.get("initial_state")))
        for value in resolved_objects
    ]
    arrays, trajectory_info = canonical_trajectory(
        trajectory_source_path, initial_quaternions
    )
    adapter_id = str(_mapping(resolved_scene.get("backend_binding")).get("adapter_id"))
    fixture_payload = localize_fixture_assets(
        build_fixture_payload(adapter_id, source, resolved_scene),
        project_root=source_project_root.resolve(),
        release_root=release_root.resolve(),
    )
    fixture_sha256 = write_content_addressed_json(
        release_root.resolve(), "fixtures", fixture_payload
    )
    target.mkdir(parents=True)
    write_deterministic_npz(target / "trajectory.npz", arrays)
    materialized_file(target / "video.mp4", video_source_path)

    metadata = _build_sample_metadata(
        sample_kind=sample_kind,
        sweep=sweep,
        family=family,
        group_id=group_id,
        source=source,
        source_metadata_sha256=source_metadata_sha256,
        resolved_scene=resolved_scene,
        render_record=render_record,
        render_metadata=render_metadata,
        trajectory_info=trajectory_info,
        fixture_sha256=fixture_sha256,
        billiards_templates=billiards_templates,
    )
    write_json(target / "metadata.json", metadata)
    return {"scene_id": scene_id}, fixture_sha256


def materialize_base_sample(
    *,
    target: Path,
    family: str,
    group_id: str,
    source: Mapping[str, Any],
    source_metadata_sha256: str,
    resolved_scene: Mapping[str, Any],
    render_record: Mapping[str, Any],
    trajectory_source_path: Path,
    video_source_path: Path,
    release_root: Path,
    source_project_root: Path,
    billiards_templates: Mapping[str, Mapping[str, str]] | None = None,
    render_metadata: Mapping[str, Any] | None = None,
) -> tuple[dict[str, str], str]:
    return _materialize_sample(
        sample_kind="base",
        sweep=None,
        target=target,
        family=family,
        group_id=group_id,
        source=source,
        source_metadata_sha256=source_metadata_sha256,
        resolved_scene=resolved_scene,
        render_record=render_record,
        trajectory_source_path=trajectory_source_path,
        video_source_path=video_source_path,
        release_root=release_root,
        source_project_root=source_project_root,
        billiards_templates=billiards_templates,
        render_metadata=render_metadata,
    )


def materialize_sweep_sample(
    *,
    sweep: Mapping[str, Any],
    target: Path,
    family: str,
    group_id: str,
    source: Mapping[str, Any],
    source_metadata_sha256: str,
    resolved_scene: Mapping[str, Any],
    render_record: Mapping[str, Any],
    trajectory_source_path: Path,
    video_source_path: Path,
    release_root: Path,
    source_project_root: Path,
    billiards_templates: Mapping[str, Mapping[str, str]] | None = None,
    render_metadata: Mapping[str, Any] | None = None,
) -> tuple[dict[str, str], str]:
    return _materialize_sample(
        sample_kind="sweep",
        sweep=sweep,
        target=target,
        family=family,
        group_id=group_id,
        source=source,
        source_metadata_sha256=source_metadata_sha256,
        resolved_scene=resolved_scene,
        render_record=render_record,
        trajectory_source_path=trajectory_source_path,
        video_source_path=video_source_path,
        release_root=release_root,
        source_project_root=source_project_root,
        billiards_templates=billiards_templates,
        render_metadata=render_metadata,
    )
