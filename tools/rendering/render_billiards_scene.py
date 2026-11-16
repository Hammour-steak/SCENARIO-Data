#!/usr/bin/env python3
"""Render a billiards scene."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import bpy
import mathutils
import numpy as np

if "bool" not in np.__dict__:
    np.bool = np.bool_  # type: ignore[attr-defined]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.rendering.render_asset_proxy_scene import (  # pylint: disable=wrong-import-position
    PROJECT_ROOT,
    add_environment,
    add_lighting,
    add_support,
    apply_hdri,
    load_json,
    resolve,
    setup_scene,
    write_json,
)
from tools.dataset_contract.scene_records import load_simulation_record
from tools.assets.blender_asset_import import clear_scene
from tools.rendering.blender_scene import look_at, parse_scene_render_args
from tools.rendering.video_encoding import (
    configure_h264_output,
    normalize_h264_container,
    require_render_finished,
)
from tools.dataset_contract.trajectory_contract import adapter_trajectory_view


def add_camera(binding: dict[str, Any]) -> dict[str, Any]:
    bpy.ops.object.camera_add(location=tuple(float(value) for value in binding["position_m"]))
    camera = bpy.context.object
    camera.name = "billiards_camera"
    camera.data.lens = float(binding["focal_length_mm"])
    camera.data.sensor_width = float(binding["sensor_width_mm"])
    camera.data.clip_start = 0.03
    camera.data.clip_end = 100.0
    look_at(camera, mathutils.Vector(binding["target_m"]))
    bpy.context.scene.camera = camera
    return dict(binding)


def hidden_ball_materials(meshes: list[Any], policy: dict[str, Any]) -> dict[str, Any]:
    selected: dict[str, Any] = {}
    names = {
        role: str(object_name)
        for role, object_name in policy["material_template_objects"].items()
    }
    hidden_prefixes = tuple(str(value).lower() for value in policy["hidden_prefixes"])
    for obj in meshes:
        lowered = obj.name.lower()
        if lowered.startswith(hidden_prefixes):
            obj.hide_render = True
            obj.hide_viewport = True
        for role, object_name in names.items():
            if obj.name == object_name and obj.data.materials:
                selected.setdefault(role, obj.data.materials[0])
    return selected


def add_balls(
    materials: dict[str, Any],
    trajectory: dict[str, np.ndarray],
    radius: float,
    roles: list[str],
) -> list[Any]:
    result = []
    for object_index, role in enumerate(roles):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=radius)
        ball = bpy.context.object
        ball.name = role
        ball.data.materials.append(materials[role])
        ball.rotation_mode = "QUATERNION"
        bevel = ball.modifiers.new("ball_surface_smooth", "BEVEL")
        bevel.width = radius * 0.015
        bevel.segments = 2
        bpy.ops.object.shade_smooth()
        for frame, (position, quaternion) in enumerate(
            zip(trajectory["position_m"][:, object_index], trajectory["quaternion_xyzw"][:, object_index]),
            start=1,
        ):
            ball.location = tuple(float(value) for value in position)
            x, y, z, w = [float(value) for value in quaternion]
            ball.rotation_quaternion = (w, x, y, z)
            ball.keyframe_insert(data_path="location", frame=frame)
            ball.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        if ball.animation_data and ball.animation_data.action:
            for curve in ball.animation_data.action.fcurves:
                for point in curve.keyframe_points:
                    point.interpolation = "LINEAR"
        result.append(ball)
    return result


def render(
    metadata_path: Path,
    video_path_override: Path | None = None,
    frame_dir_override: Path | None = None,
) -> dict[str, Any]:
    metadata = load_json(metadata_path)
    composition_rules_path = resolve(metadata["composition_rules"]["path"])
    composition = next(
        record
        for record in load_json(composition_rules_path)["records"]
        if record["asset_id"] == metadata["assets"]["support_asset_id"]
    )
    _, trajectory_path, _ = load_simulation_record(
        root=PROJECT_ROOT,
        metadata=metadata,
    )
    with np.load(trajectory_path) as source:
        trajectory = {key: source[key] for key in source.files}
    trajectory = adapter_trajectory_view(trajectory)
    clear_scene()
    setup_scene(metadata)
    apply_hdri(metadata["render"]["environment"])
    support_meshes = add_support(
        metadata["physics"]["static_support_binding"],
        include_all_source_meshes=True,
    )
    ball_materials = hidden_ball_materials(
        support_meshes, composition["component_policy"]
    )
    roles = [
        str(record["object_id"])
        for record in metadata["physics"]["initial_states"]
    ]
    add_balls(
        ball_materials,
        trajectory,
        float(metadata["physics"]["ball_radius_m"]),
        roles,
    )
    camera = add_camera(metadata["camera"])
    add_environment(metadata["render"]["environment"], camera)
    add_lighting(
        mathutils.Vector(camera["target_m"]),
        2.2,
        metadata["render"]["environment"]["lighting"],
    )

    scene = bpy.context.scene
    frame_dir = (
        frame_dir_override.resolve()
        if frame_dir_override is not None
        else resolve(metadata["render"]["inspection_frame_dir"])
    )
    frame_dir.mkdir(parents=True, exist_ok=True)
    inspection_frames = [1, (scene.frame_end + 1) // 2, scene.frame_end]
    inspection_paths = []
    scene.render.image_settings.file_format = "PNG"
    for frame in inspection_frames:
        scene.frame_set(frame)
        path = frame_dir / f"frame_{frame:04d}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        inspection_paths.append(path)
    video_path = (
        video_path_override.resolve()
        if video_path_override is not None
        else resolve(metadata["render"]["video_path"])
    )
    video_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(video_path)
    video_encoding = configure_h264_output(
        scene,
        fps=int(metadata["physics"]["output_fps"]),
        frame_count=int(metadata["physics"]["frame_count"]),
    )
    render_samples = int(scene.eevee.taa_render_samples)
    require_render_finished(
        bpy.ops.render.render(animation=True),
        label=f"video animation render for {metadata['scene_id']}",
    )
    normalize_h264_container(video_path)
    record = {
        "scene_id": metadata["scene_id"],
        "metadata_path": str(metadata_path),
        "render_output_overridden": bool(
            video_path_override is not None or frame_dir_override is not None
        ),
        "video_path": str(video_path),
        "inspection_frames": [str(path) for path in inspection_paths],
        "camera": camera,
        "render_engine": scene.render.engine,
        "render_samples": render_samples,
        "video_encoding": video_encoding,
    }
    write_json(frame_dir / "render_record.json", record)
    print(json.dumps(record, indent=2))
    return record


if __name__ == "__main__":
    args = parse_scene_render_args(__doc__)
    render(
        args.metadata.resolve(),
        args.video_path,
        args.inspection_frame_dir,
    )
