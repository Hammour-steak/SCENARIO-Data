#!/usr/bin/env python3
"""Two-object initial states and cameras on the billiards, pinball and marble-run fixtures."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RULES_PATH = PROJECT_ROOT / "configs/two_object_specialized_scene_rules.json"


def load_two_object_specialized_rules() -> dict[str, Any]:
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))


def family_index(contract: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(record["id"]): record for record in contract["scene_families"]}


def resolve_billiards_initial_states(
    profile: dict[str, Any], *, bed_z_m: float, ball_radius_m: float
) -> list[dict[str, Any]]:
    center_z = float(bed_z_m) + float(ball_radius_m) + 0.001
    result = []
    for source in profile["objects"]:
        x, y = (float(value) for value in source["position_xy_m"])
        vx, vy = (float(value) for value in source["linear_velocity_xy_m_s"])
        result.append(
            {
                "object_id": str(source["object_id"]),
                "semantic_label": str(source["semantic_label"]),
                "position_m": [x, y, center_z],
                "orientation_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                "linear_velocity_m_s": [vx, vy, 0.0],
                "angular_velocity_rad_s": [0.0, 0.0, 0.0],
            }
        )
    return result


def resolve_pinball_initial_states(
    profile: dict[str, Any],
    *,
    fixture_source: dict[str, Any],
    fixture_frame: dict[str, Any],
    ball_radius_m: float,
) -> list[dict[str, Any]]:
    top = np.asarray(fixture_source["top_center_m"], dtype=np.float64)
    right = np.asarray(fixture_frame["right"], dtype=np.float64)
    down = np.asarray(fixture_frame["down"], dtype=np.float64)
    normal = np.asarray(fixture_frame["normal"], dtype=np.float64)
    normal_offset = (
        float(fixture_source["board_thickness_m"]) / 2.0
        + float(ball_radius_m)
        + 0.0005
    )
    result = []
    for source in profile["objects"]:
        x, local_down = (float(value) for value in source["local_position_m"])
        vx, vdown = (float(value) for value in source["local_velocity_m_s"])
        position = top + x * right + local_down * down + normal_offset * normal
        velocity = vx * right + vdown * down
        result.append(
            {
                "object_id": str(source["object_id"]),
                "semantic_label": str(source["semantic_label"]),
                "position_m": position.tolist(),
                "orientation_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                "linear_velocity_m_s": velocity.tolist(),
                "angular_velocity_rad_s": [0.0, 0.0, 0.0],
            }
        )
    return result


def resolve_marble_run_initial_states(
    profile: dict[str, Any], *, base_initial_state: dict[str, Any]
) -> list[dict[str, Any]]:
    base_position = np.asarray(base_initial_state["position_m"], dtype=np.float64)
    result = []
    for source in profile["objects"]:
        position = base_position.copy()
        position[0] += float(source["initial_track_offset_m"])
        result.append(
            {
                "object_id": str(source["object_id"]),
                "semantic_label": str(source["semantic_label"]),
                "position_m": position.tolist(),
                "orientation_quaternion_xyzw": copy.deepcopy(
                    base_initial_state["orientation_quaternion_xyzw"]
                ),
                "linear_velocity_m_s": [float(source["track_velocity_m_s"]), 0.0, 0.0],
                "angular_velocity_rad_s": [0.0, 0.0, 0.0],
            }
        )
    return result


def resolve_specialized_camera_binding(
    family: dict[str, Any],
    profile: dict[str, Any],
    base_binding: dict[str, Any],
) -> dict[str, Any]:
    """Apply a small orbit offset to the fixture camera."""

    views = {
        str(view["id"]): view
        for view in family["camera_contract"]["view_families"]
    }
    view_id = str(profile["camera_view_family_id"])
    view = views[view_id]
    position = np.asarray(base_binding["position_m"], dtype=np.float64)
    target = np.asarray(base_binding["target_m"], dtype=np.float64)
    offset = position - target
    distance = float(np.linalg.norm(offset))
    azimuth = math.atan2(float(offset[1]), float(offset[0])) + math.radians(
        float(view["azimuth_offset_degrees"])
    )
    base_elevation = math.asin(float(offset[2]) / distance)
    elevation = base_elevation + math.radians(float(view["elevation_offset_degrees"]))
    distance *= float(view["distance_scale"])
    horizontal = distance * math.cos(elevation)
    resolved = copy.deepcopy(base_binding)
    resolved["position_m"] = [
        round(float(target[0]) + horizontal * math.cos(azimuth), 9),
        round(float(target[1]) + horizontal * math.sin(azimuth), 9),
        round(float(target[2]) + distance * math.sin(elevation), 9),
    ]
    resolved["view_family_id"] = view_id
    return resolved
