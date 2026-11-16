"""Compose two-object scenes from one-object sources and a declared motion intent."""

from __future__ import annotations

from typing import Any, Sequence

from tools.dataset_contract.object_identity_contract import attach_object_identity
from tools.motion_rules.two_object import apply_two_object_motion
from tools.scene_rules.two_object import (
    bind_two_object_scene,
)
from tools.sampling.object_collection import compile_object_collection_scene


DATASET_ID = "scenario_two_object"


def compatible_shape_pair_ids(
    matrix: dict[str, Any], motion_id: str
) -> tuple[str, ...]:
    """Return the explicitly admitted ordered shape pairs for one motion."""

    rules = matrix["shape_motion_compatibility"]
    record = next(
        value for value in rules["rules"] if str(value["motion_id"]) == motion_id
    )
    return tuple(
        str(value)
        for value in rules["pair_sets"][str(record["shape_pair_set_id"])]
    )


def compatible_scale_pair_ids(
    matrix: dict[str, Any], motion_id: str, scene_class: str
) -> tuple[str, ...]:
    """Return scale pairs admitted for one motion in one scene class."""

    declared = tuple(
        str(record["id"])
        for record in matrix["coverage_plan"]["role_ordered_scale_pairs"]
    )
    matches = [
        record
        for record in matrix["coverage_plan"][
            "scene_motion_scale_compatibility"
        ]
        if str(record["scene_class"]) == scene_class
        and motion_id in set(map(str, record["motion_ids"]))
    ]
    if not matches:
        return declared
    return tuple(map(str, matches[0]["allowed_scale_pair_ids"]))


def camera_view_family(matrix: dict[str, Any], family_id: str) -> dict[str, Any]:
    """Resolve one declared pair-relative camera family."""

    families = matrix["coverage_plan"]["camera_view_families"]
    return next(record for record in families if str(record["id"]) == str(family_id))


def build_two_object_scene(
    host_template: dict[str, Any],
    matrix: dict[str, Any],
    motion_id: str,
    object_templates: Sequence[dict[str, Any]],
    sample_index: int,
    camera_view_family_id: str,
    scene_rules: dict[str, Any],
) -> dict[str, Any]:
    """Compose two sources and apply one declared initial-state intent."""

    intents = matrix["motion_intents"]
    intent = next(value for value in intents if str(value["id"]) == motion_id)
    pair_scene = compile_object_collection_scene(
        host_template,
        tuple(object_templates),
        matrix["objects"]["roles"],
    )
    scene = apply_two_object_motion(
        pair_scene,
        matrix["shape_families"],
        matrix["shared_physics"],
        matrix["pair_observation"],
        camera_view_family(matrix, camera_view_family_id),
        intent,
    )
    scene = bind_two_object_scene(scene, scene_rules)
    scene["dataset_id"] = DATASET_ID
    scene["dataset_stage"] = "two_object_base"
    scene["sample_index"] = sample_index
    attach_object_identity(scene)
    return scene
