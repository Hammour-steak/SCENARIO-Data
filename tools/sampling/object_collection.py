"""Assemble one-object records into one scene without changing object appearance."""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence


_ANNOTATION_KEYS = ("semantic_category", "scale_bin", "uniform_scale")


def compile_object_collection_scene(
    host_template: Mapping[str, Any],
    object_templates: Sequence[Mapping[str, Any]],
    roles: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Place any positive number of objects into one host scene."""

    scene = copy.deepcopy(host_template)
    canonical_host = scene.get("sweep") is not None
    dimensions = scene["semantic_sampling"]["five_dimensions"]
    dimensions.pop("foreground_object", None)
    materials = scene["appearance"]["materials"]
    host_dynamic_material = materials.pop("dynamic_object")

    objects = []
    foreground_objects = []
    dynamic_materials = {}
    for template, role in zip(object_templates, roles):
        object_id = str(role["object_id"]).strip()
        obj = copy.deepcopy(template["simulation"]["objects"][0])
        obj["object_id"] = object_id
        objects.append(obj)
        foreground = template["semantic_sampling"]["five_dimensions"]["foreground_object"]
        foreground_objects.append(
            {
                "object_id": object_id,
                **{
                    key: copy.deepcopy(foreground[key])
                    for key in _ANNOTATION_KEYS
                },
            }
        )
        material = template["appearance"]["materials"].get("dynamic_object")
        dynamic_materials[object_id] = copy.deepcopy(
            material if material is not None else host_dynamic_material
        )

    scene["simulation"]["objects"] = objects
    dimensions["foreground_objects"] = foreground_objects
    materials["dynamic_objects"] = dynamic_materials
    if canonical_host and str(scene["scene_id"]).endswith("__base"):
        scene["scene_id"] = str(scene["scene_id"])[: -len("__base")]
    scene.pop("sweep", None)
    scene.pop("object_identity", None)
    return scene
