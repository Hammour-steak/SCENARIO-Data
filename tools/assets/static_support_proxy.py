#!/usr/bin/env python3
"""Bind support meshes to scenes in PyBullet and Blender."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any



BINDING_VERSION = "scenario_static_support_binding"


def _floats(value: Any) -> list[float]:
    return [float(item) for item in value]


def _matmul4(
    left: list[list[float]], right: list[list[float]]
) -> list[list[float]]:
    return [
        [
            sum(left[row][axis] * right[axis][column] for axis in range(4))
            for column in range(4)
        ]
        for row in range(4)
    ]


def _transform_matrix(
    scale: list[float],
    position: list[float],
    quaternion_xyzw: list[float],
) -> list[list[float]]:
    x, y, z, w = quaternion_xyzw
    rotation = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]
    result = [[0.0] * 4 for _ in range(4)]
    for row in range(3):
        for column in range(3):
            result[row][column] = rotation[row][column] * scale[column]
        result[row][3] = position[row]
    result[3][3] = 1.0
    return result


def _usage(record: dict[str, Any], usage_id: str) -> dict[str, Any]:
    return next(
        usage
        for usage in record["proxy"].get("usages", [])
        if str(usage["id"]) == str(usage_id)
    )


def _scaled_safe_surface(
    usage: dict[str, Any],
    target_size: list[float],
    target_center: list[float],
    target_plane: float,
) -> dict[str, Any]:
    reference_size = _floats(usage["target_size_xy_m"])
    reference_center = _floats(usage["target_center_xy_m"])
    reference_plane = float(usage["target_support_plane_z_m"])
    safe = usage["safe_surface"]
    safe_center = _floats(safe["center_xy_m"])
    safe_size = _floats(safe["size_xy_m"])
    scale_xy = [
        target_size[index] / reference_size[index] for index in range(2)
    ]
    scale_z = target_plane / reference_plane
    return {
        "id": str(safe["id"]),
        "center_xy_m": [
            round(
                target_center[index]
                + (safe_center[index] - reference_center[index])
                * scale_xy[index],
                12,
            )
            for index in range(2)
        ],
        "size_xy_m": [
            round(safe_size[index] * scale_xy[index], 12)
            for index in range(2)
        ],
        "z_m": round(
            target_plane
            + (float(safe["z_m"]) - reference_plane) * scale_z,
            12,
        ),
    }


def compile_static_support_binding(
    record: dict[str, Any],
    *,
    usage_id: str,
    target_size_xy_m: list[float] | None = None,
    target_center_xy_m: list[float] | None = None,
    target_support_plane_z_m: float | None = None,
    maximum_axis_scale_ratio: float | None = None,
) -> dict[str, Any]:
    """Map one canonical support mesh into a concrete metadata support frame."""

    usage = _usage(record, usage_id)
    mesh = record["proxy"]["mesh"]
    source = mesh["support_frame"]
    source_size = _floats(source["size_xy"])
    source_center = _floats(source["center_xy"])
    source_plane = float(source["plane_z"])
    target_size = _floats(
        target_size_xy_m
        if target_size_xy_m is not None
        else usage["target_size_xy_m"]
    )
    target_center = _floats(
        target_center_xy_m
        if target_center_xy_m is not None
        else usage["target_center_xy_m"]
    )
    target_plane = float(
        target_support_plane_z_m
        if target_support_plane_z_m is not None
        else usage["target_support_plane_z_m"]
    )

    scale = [
        target_size[0] / source_size[0],
        target_size[1] / source_size[1],
        target_plane / source_plane,
    ]
    scale_ratio = max(scale) / min(scale)
    authorized_ratio = float(usage["maximum_axis_scale_ratio"])
    scale_limit = (
        authorized_ratio
        if maximum_axis_scale_ratio is None
        else float(maximum_axis_scale_ratio)
    )
    if scale_ratio > scale_limit:
        raise ValueError(
            f"support proxy scale ratio exceeds policy for {record['asset_id']}: "
            f"{scale_ratio:.6f} > {scale_limit}"
        )
    base_position = [
        target_center[0] - source_center[0] * scale[0],
        target_center[1] - source_center[1] * scale[1],
        target_plane - source_plane * scale[2],
    ]
    geometry = record["qa"]["geometry"]
    extraction = geometry["extraction"]
    canonical = [
        [float(item) for item in row]
        for row in geometry["canonical_transform_after_z_up"]
    ]
    orientation = [0.0, 0.0, 0.0, 1.0]
    target_transform = _transform_matrix(scale, base_position, orientation)
    safe_surface = _scaled_safe_surface(
        usage, target_size, target_center, target_plane
    )
    binding = {
        "schema_version": BINDING_VERSION,
        "asset_id": str(record["asset_id"]),
        "usage_id": str(usage_id),
        "usage_contract": {
            "source": str(usage["source"]),
            "boundary_behavior": str(usage["boundary_behavior"]),
            "clear_exit_directions_xy": copy.deepcopy(
                usage.get("clear_exit_directions_xy", [])
            ),
            "maximum_axis_scale_ratio": authorized_ratio,
        },
        "classification": {"body_type": "static"},
        "representation": "static_concave_mesh",
        "capabilities": copy.deepcopy(record["capabilities"]),
        "mesh": {
            "path": str(mesh["path"]),
            "sha256": str(mesh["sha256"]),
            "scale": [round(value, 12) for value in scale],
            "base_position_m": [round(value, 12) for value in base_position],
            "base_orientation_quaternion_xyzw": orientation,
            "pybullet_flags": ["GEOM_FORCE_CONCAVE_TRIMESH"],
        },
        "visual": {
            "path": str(record["source"]["visual_path"]),
            "reference_frame": int(extraction["reference_frame"]),
            "selected_object_names": [
                str(value) for value in geometry["selected_node_names"]
            ],
            "canonical_transform_after_z_up": canonical,
            "world_transform_matrix": _matmul4(target_transform, canonical),
            "freeze_policy": "evaluated_mesh_at_reference_frame",
        },
        "source_support_frame": copy.deepcopy(source),
        "target_support_frame": {
            "size_xy_m": target_size,
            "center_xy_m": target_center,
            "plane_z_m": target_plane,
            "safe_surface": safe_surface,
        },
        "diagnostics": {
            "axis_scale_ratio": round(scale_ratio, 9),
            "scale_limit": scale_limit,
        },
    }
    return binding


def create_pybullet_static_support(
    pb: Any, root: Path, binding: dict[str, Any]
) -> int:
    """Create the static support in PyBullet from its binding."""

    mesh = binding["mesh"]
    path = root / str(mesh["path"])
    shape = pb.createCollisionShape(
        pb.GEOM_MESH,
        fileName=str(path),
        meshScale=[float(value) for value in mesh["scale"]],
        flags=pb.GEOM_FORCE_CONCAVE_TRIMESH,
    )
    return int(
        pb.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=shape,
            basePosition=[float(value) for value in mesh["base_position_m"]],
            baseOrientation=[
                float(value)
                for value in mesh["base_orientation_quaternion_xyzw"]
            ],
        )
    )


def blender_import_static_support_visual(
    root: Path,
    binding: dict[str, Any],
    *,
    include_all_source_meshes: bool = False,
) -> tuple[list[Any], Any]:
    """Import, freeze, and place the visual source from the same binding."""

    import bpy  # pylint: disable=import-outside-toplevel
    import mathutils  # pylint: disable=import-outside-toplevel

    visual = binding["visual"]
    path = root / str(visual["path"])
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    imported = [obj for obj in bpy.context.scene.objects if obj not in before]
    bpy.context.scene.frame_set(int(visual["reference_frame"]))
    bpy.context.view_layer.update()
    meshes = [obj for obj in imported if obj.type == "MESH"]
    if not include_all_source_meshes:
        requested = set(str(value) for value in visual["selected_object_names"])
        meshes = [
            obj
            for obj in meshes
            if str(obj.name) in requested or str(obj.data.name) in requested
        ]
        found = {
            name
            for obj in meshes
            for name in (str(obj.name), str(obj.data.name))
            if name in requested
        }
        missing = sorted(requested - found)
        if missing:
            raise ValueError(
                f"support visual components are missing for "
                f"{binding['asset_id']}: {missing}"
            )
    if not meshes:
        raise ValueError(f"support visual contains no selected mesh: {path}")

    depsgraph = bpy.context.evaluated_depsgraph_get()
    frozen = []
    frozen_names = []
    for source in meshes:
        evaluated = source.evaluated_get(depsgraph)
        mesh = bpy.data.meshes.new_from_object(
            evaluated,
            preserve_all_data_layers=True,
            depsgraph=depsgraph,
        )
        obj = bpy.data.objects.new(str(source.name), mesh)
        bpy.context.collection.objects.link(obj)
        obj.matrix_world = evaluated.matrix_world.copy()
        frozen.append(obj)
        frozen_names.append(str(source.name))
    for obj in imported:
        if obj.name in bpy.data.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
    for obj, source_name in zip(frozen, frozen_names):
        obj.name = source_name
        obj["scenario_source_object_name"] = source_name

    root_object = bpy.data.objects.new(
        f"{binding['asset_id']}_immutable_support_root", None
    )
    bpy.context.collection.objects.link(root_object)
    for obj in frozen:
        world = obj.matrix_world.copy()
        obj.parent = root_object
        obj.matrix_world = world
    root_object.matrix_world = mathutils.Matrix(
        tuple(tuple(float(item) for item in row) for row in visual["world_transform_matrix"])
    )
    bpy.context.view_layer.update()
    return frozen, root_object
