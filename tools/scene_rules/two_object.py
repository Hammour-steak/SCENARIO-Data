"""Scene rules and environment binding of two-object scenes."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

from tools.assets.environment_collision import compile_environment_binding
from tools.core.camera_geometry import pair_view_azimuth_degrees
from tools.core.json_io import read_json


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TWO_OBJECT_SCENE_RULES = (
    PROJECT_ROOT / "configs" / "two_object_scene_rules.json"
)


def load_two_object_scene_rules(
    path: Path = DEFAULT_TWO_OBJECT_SCENE_RULES,
) -> dict[str, Any]:
    """Load the two-object scene rules."""

    return read_json(path)


def allowed_scene_classes(contract: dict[str, Any]) -> tuple[str, ...]:
    """Return physical scene classes in stable first-declaration order."""

    return tuple(
        dict.fromkeys(str(rule["scene_class"]) for rule in contract["physical_rules"])
    )


def allowed_camera_view_families(
    rule: dict[str, Any], motion_pattern: str | None = None
) -> tuple[str, ...]:
    """Return the declared camera pool for one rule and motion pattern."""

    allowed = tuple(map(str, rule["allowed_camera_view_families"]))
    overrides = rule["camera_view_family_overrides"]
    if motion_pattern is None or not overrides:
        return allowed
    return tuple(map(str, overrides.get(str(motion_pattern), ())))


def resolve_scene_rule(
    contract: dict[str, Any],
    support: dict[str, Any],
    kinematic_regime: str | None = None,
    interaction_class: str | None = None,
    camera_view_family_id: str | None = None,
    motion_pattern: str | None = None,
) -> dict[str, Any] | None:
    """Resolve one unambiguous physical rule for an existing support host."""

    scene_class = str(support.get("scene_class", ""))
    support_shape = str(support.get("support_shape", ""))
    structure_family = str(support.get("structure_family", ""))
    surface_frame = support.get("surface_frame")
    if (
        not isinstance(surface_frame, dict)
        or "slope_angle_degrees" not in surface_frame
    ):
        return None
    raw_slope = surface_frame["slope_angle_degrees"]
    if (
        isinstance(raw_slope, bool)
        or not isinstance(raw_slope, (int, float))
        or not math.isfinite(float(raw_slope))
    ):
        return None
    slope = float(raw_slope)
    matches = [
        rule
        for rule in contract["physical_rules"]
        if str(rule["scene_class"]) == scene_class
        and str(rule["support_shape"]) == support_shape
        and structure_family in set(rule["allowed_structure_families"])
        and abs(slope) <= float(rule["maximum_abs_slope_degrees"]) + 1.0e-12
        and (
            kinematic_regime is None
            or kinematic_regime in set(rule["allowed_kinematic_regimes"])
        )
        and (
            interaction_class is None
            or interaction_class in set(rule["allowed_interaction_classes"])
        )
        and (
            motion_pattern is None
            or bool(allowed_camera_view_families(rule, motion_pattern))
        )
        and (
            camera_view_family_id is None
            or camera_view_family_id
            in set(allowed_camera_view_families(rule, motion_pattern))
        )
    ]
    return matches[0] if matches else None


def bind_two_object_scene(
    metadata: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Admit one host and orient it to the declared pair-relative view."""

    scene = copy.deepcopy(metadata)
    support = scene["simulation"]["support"]
    interaction = scene["simulation"]["interaction"]
    rule = resolve_scene_rule(
        contract,
        support,
        str(interaction.get("kinematic_regime", "")),
        str(interaction.get("interaction_class", "")),
        str(interaction.get("camera_view_family_id", "")),
        str(interaction.get("motion_pattern", "")),
    )
    preferred_azimuth = pair_view_azimuth_degrees(
        interaction["approach_axis_xyz"],
        interaction["camera_relative_azimuth_degrees"],
    )
    scene_visual = scene["appearance"]["scene_visual"]
    scene_visual.pop("camera_context", None)
    composition = scene_visual.get("composition")
    if isinstance(composition, dict):
        composition.pop("camera", None)
    scene["environment_binding"] = compile_environment_binding(
        scene, [], azimuth_override_degrees=preferred_azimuth
    )
    interaction["scene_compatibility"] = {
        "schema_version": "scenario_two_object_scene_compatibility",
        "scene_rule_id": str(rule["id"]),
        "scene_class": str(rule["scene_class"]),
        "environment_binding_policy": "recompiled_for_declared_pair_view",
    }
    return scene
