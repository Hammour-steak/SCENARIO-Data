#!/usr/bin/env python3
"""Object identities shared by metadata, text, trajectories and sweeps.

``object_id`` names each object in the text mentions, trajectories, instance
masks and one-factor sweeps.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any
from tools.core.schema import schema_value


OBJECT_IDENTITY_SCHEMA_VERSION = "scenario_object_identity"


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _simulation_objects(metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    simulation = _as_mapping(metadata.get("simulation"))
    records = _as_list(simulation.get("objects"))
    if records:
        return [dict(record) for record in records if isinstance(record, Mapping)]

    # Billiards uses initial_states rather than simulation.objects.
    physics = _as_mapping(metadata.get("physics"))
    records = _as_list(physics.get("initial_states"))
    if records:
        return [dict(record) for record in records if isinstance(record, Mapping)]

    # Published samples store resolved objects under physics.objects.
    records = _as_list(physics.get("objects"))
    if records:
        return [dict(record) for record in records if isinstance(record, Mapping)]

    # Real-asset scenes use a compact physics block instead of simulation.objects.
    assets = _as_mapping(metadata.get("assets"))
    dynamic_asset_id = assets.get("dynamic_asset_id")
    if dynamic_asset_id:
        return [
            {
                "object_id": "object_a",
                "semantic_type": (
                    metadata.get("semantic_type")
                    or metadata.get("object_type")
                    or metadata.get("dynamic_asset_name")
                    or "dynamic asset"
                ),
                "asset_id": str(dynamic_asset_id),
                "role": "dynamic",
            }
        ]
    return []


def _is_dynamic(record: Mapping[str, Any]) -> bool:
    role = str(record.get("role", record.get("body_model", "dynamic"))).lower()
    return not bool(record.get("is_dynamic") is False or role in {"static", "support", "environment"})


def _humanize(value: Any) -> str:
    text = str(value or "object").strip()
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"[_-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower() or "object"


def _public_object_label(value: Any) -> str:
    """Return a human label while keeping source ids in structured provenance."""

    label = _humanize(value)
    if re.fullmatch(r"physassets\s+\d+", label):
        return "object"
    label = re.sub(r"^physassets\s+\d+\s+", "", label)
    label = re.sub(r"^physassets\s+", "", label)
    aliases = {
        "remote": "remote control",
        "drink box": "drink carton",
    }
    return aliases.get(label, label) or "object"


def _semantic_label(record: Mapping[str, Any], index: int) -> str:
    visual = _as_mapping(record.get("visual_profile"))
    for key in (
        "semantic_type",
        "semantic_label",
        "object_type",
        "label",
        "asset_id",
    ):
        if record.get(key):
            return _public_object_label(record[key])
    for key in ("asset_id",):
        if visual.get(key):
            return _public_object_label(visual[key])
    return f"object {index + 1}"


def _motion_family(metadata: Mapping[str, Any]) -> str:
    semantic = _as_mapping(metadata.get("semantic_sampling"))
    dimensions = _as_mapping(semantic.get("five_dimensions"))
    motion = _as_mapping(dimensions.get("motion"))
    semantics = _as_mapping(metadata.get("semantics"))
    compact_motion = semantics.get("motion")
    if isinstance(compact_motion, Mapping):
        compact_motion = compact_motion.get("family")
    return str(
        motion.get("family")
        or semantic.get("motion_family")
        or compact_motion
        or _as_mapping(metadata.get("physics")).get("motion_profile")
        or semantics.get("profile")
        or ""
    )


def _support_label(metadata: Mapping[str, Any]) -> str | None:
    dimensions = _as_mapping(
        _as_mapping(metadata.get("semantic_sampling")).get("five_dimensions")
    )
    semantic_support = _as_mapping(dimensions.get("support_interaction"))
    compact_support = _as_mapping(
        _as_mapping(metadata.get("semantics")).get("support")
    )
    simulation = _as_mapping(metadata.get("simulation"))
    support = _as_mapping(simulation.get("support"))
    fixture = _as_mapping(_as_mapping(metadata.get("physics")).get("fixture"))
    raw_support = (
        semantic_support.get("support_type")
        or compact_support.get("support_type")
        or support.get("label")
        or support.get("semantic_type")
        or fixture.get("id")
    )
    if raw_support:
        aliases = {
            "concrete floor mat": "concrete floor",
            "ground channel ramp": "channel ramp",
            "ground ramp long shallow": "long shallow ramp",
            "ground ramp short steep": "short steep ramp",
            "ground ramp standard": "ramp",
            "indoor long floor": "indoor floor",
            "long lab bench": "long laboratory bench",
            "long wood table": "long wooden table",
            "lab bench": "laboratory bench",
            "raised channel ramp": "raised channel ramp",
            "raised ramp long shallow": "long shallow raised ramp",
            "raised ramp short steep": "short steep raised ramp",
            "raised ramp standard": "raised ramp",
            "wood floor": "wooden floor",
            "wood tray": "wooden tray",
            "wood tabletop": "wooden tabletop",
        }
        label = _humanize(raw_support)
        if re.search(
            r"(?:sketchfab\s+bg|physassets)\s+[0-9a-f]{8,}", label
        ):
            return None
        return aliases.get(label, label)
    assets = _as_mapping(metadata.get("assets"))
    if assets.get("support_asset_id"):
        label = _humanize(assets["support_asset_id"])
        if not re.search(
            r"(?:sketchfab\s+bg|physassets)\s+[0-9a-f]{8,}", label
        ):
            return label
    return None


def _environment_label(metadata: Mapping[str, Any]) -> str | None:
    dimensions = _as_mapping(
        _as_mapping(metadata.get("semantic_sampling")).get("five_dimensions")
    )
    appearance = _as_mapping(dimensions.get("appearance_lighting"))
    category = appearance.get("environment_category")
    if not category:
        category = _as_mapping(
            _as_mapping(metadata.get("semantics")).get("appearance")
        ).get("environment_category")
    if not category:
        category = _as_mapping(metadata.get("appearance")).get(
            "environment_category"
        )
    if not category:
        render_environment = _as_mapping(
            _as_mapping(metadata.get("render")).get("environment")
        )
        category = render_environment.get("role")
    if not category:
        return None
    aliases = {
        "garage workshop": "workshop",
        "home office": "indoor room",
        "lab studio": "laboratory studio",
        "minimal": "minimal indoor setting",
        "outdoor courtyard": "outdoor courtyard",
        "indoor neutral": "indoor environment",
        "studio soft": "studio setting",
    }
    label = _humanize(category)
    return aliases.get(label, label)


def _environment_prefix(metadata: Mapping[str, Any]) -> str:
    environment = _environment_label(metadata)
    if not environment:
        return ""
    article = "an" if environment[0] in "aeiou" else "a"
    return f"In {article} {environment}, "


def _one_object_caption(
    metadata: Mapping[str, Any], dynamic: list[dict[str, Any]]
) -> str:
    subject = f"the {dynamic[0]['semantic_label']}"
    support = _support_label(metadata) or "support surface"
    family = _motion_family(metadata)
    aliases = {
        "drop_fall": "drop_fall_1obj",
        "edge_fall": "edge_fall_1obj",
        "projectile": "projectile_1obj",
        "arc_projectile": "arc_projectile_1obj",
        "slide_push": "slide_push_1obj",
        "roll_or_slide": "roll_or_slide_1obj",
        "slope_slide_down": "slope_slide_down_1obj",
        "slope_slide_up": "slope_slide_up_1obj",
        "wall_impact": "wall_impact_1obj",
        "ramp_to_flat": "ramp_to_flat_1obj",
        "bounce": "bounce_1obj",
    }
    family = aliases.get(family, family)
    clauses = {
        "drop_fall_1obj": f"{subject} falls under gravity onto the {support}",
        "edge_fall_1obj": (
            f"{subject} moves across the {support} and falls from its edge"
        ),
        "projectile_1obj": (
            f"{subject} is launched horizontally through the air above the {support}"
        ),
        "arc_projectile_1obj": (
            f"{subject} is launched upward and forward above the {support}"
        ),
        "slide_push_1obj": (
            f"{subject} receives a short initial push and slides across the {support}"
        ),
        "roll_or_slide_1obj": f"{subject} rolls or slides across the {support}",
        "slope_slide_down_1obj": f"{subject} moves downhill along the {support}",
        "slope_slide_up_1obj": (
            f"{subject} is launched uphill along the {support} and returns downward"
        ),
        "wall_impact_1obj": (
            f"{subject} moves across the {support} and strikes a fixed wall"
        ),
        "ramp_to_flat_1obj": (
            f"{subject} moves down the {support} and continues onto flat ground"
        ),
        "bounce_1obj": (
            f"{subject} falls under gravity and bounces on the {support}"
        ),
        "vertical_drop": f"{subject} falls under gravity onto the {support}",
        "resting_push": (
            f"{subject} moves across the {support} after an initial push"
        ),
        "diagonal_push": (
            f"{subject} moves diagonally across the {support} after an initial push"
        ),
        "edge_exit": (
            f"{subject} moves across the {support}, leaves its edge, and falls"
        ),
        "workbench_clear_zone_drop": (
            f"{subject} falls under gravity onto a clear area of the workbench"
        ),
        "workbench_long_axis_push": (
            f"{subject} moves along the long axis of the workbench after an initial push"
        ),
        "single_ball_free_roll": (
            f"{subject} rolls freely across a billiards table without touching a rail"
        ),
        "single_ball_rail_rebound": (
            f"{subject} strikes a rail and rebounds across a billiards table"
        ),
        "dense_pinfield_descent": (
            f"{subject} descends through a dense passive peg field into a catch bin"
        ),
        "offset_pinfield_descent": (
            f"{subject} descends from an offset start through a passive peg field "
            "into a catch bin"
        ),
        "early_release_chain": (
            f"{subject} starts upstream and travels through a four-segment passive "
            "marble-run channel"
        ),
        "late_release_chain": (
            f"{subject} starts farther downstream and travels through a four-segment "
            "passive marble-run channel"
        ),
    }
    return _environment_prefix(metadata) + clauses[family] + "."


def _two_object_caption(
    metadata: Mapping[str, Any], dynamic: list[dict[str, Any]]
) -> str | None:
    """Describe the initial setup of a two-object scene."""

    if len(dynamic) != 2:
        return None
    simulation = _as_mapping(metadata.get("simulation"))
    interaction = _as_mapping(simulation.get("interaction"))
    pattern = str(interaction.get("motion_pattern") or "")
    if not pattern:
        return None

    left = f"the {dynamic[0]['semantic_label']}"
    right = f"the {dynamic[1]['semantic_label']}"
    support = _support_label(metadata) or "support surface"
    clauses = {
        "surface_hit_rest_2obj": (
            f"{left} starts moving across the {support} toward {right}, "
            "which starts at rest"
        ),
        "surface_glancing_hit_rest_2obj": (
            f"{left} starts along an offset path across the {support} toward "
            f"{right}, which starts at rest"
        ),
        "surface_head_on_2obj": (
            f"{left} and {right} start moving toward each other across the {support}"
        ),
        "surface_glancing_opposed_2obj": (
            f"{left} and {right} start along opposed, offset paths across the {support}"
        ),
        "surface_crossing_2obj": (
            f"{left} and {right} start along crossing paths across the {support}"
        ),
        "surface_catch_up_2obj": (
            f"{left} starts behind {right} with a higher initial speed, while both "
            f"move in the same direction across the {support}"
        ),
        "air_drop_hit_supported_2obj": (
            f"{left} falls under gravity toward {right}, which "
            f"starts at rest on the {support}"
        ),
        "air_projectile_hit_supported_2obj": (
            f"{left} is launched upward and forward toward "
            f"{right}, which starts at rest on the {support}"
        ),
        "air_air_collision_2obj": (
            f"{left} and {right} start along converging airborne paths above the {support}"
        ),
        "surface_single_independent_2obj": (
            f"{left} starts moving across the {support} while {right} starts at rest"
        ),
        "surface_dual_independent_2obj": (
            f"{left} and {right} start on separate paths across the {support}"
        ),
        "air_supported_independent_2obj": (
            f"{left} falls under gravity beside {right}, which starts at rest on the {support}"
        ),
        "two_ball_direct_collision": (
            f"{left} starts moving directly across a billiards table toward "
            f"{right}, which starts at rest"
        ),
        "two_ball_glancing_collision": (
            f"{left} starts along an offset path across a billiards table toward {right}"
        ),
        "two_ball_opposed_collision": (
            f"{left} and {right} start moving toward each other across a billiards table"
        ),
        "two_ball_top_collision": (
            f"{left} and {right} start moving toward each other above a passive pinball field"
        ),
        "two_ball_offset_collision": (
            f"{left} and {right} start along offset paths above a passive pinball field"
        ),
        "two_ball_diagonal_catch_up_collision": (
            f"{left} starts behind {right} with a higher initial speed along a "
            "diagonal path above a passive pinball field"
        ),
        "two_marble_catch_up_collision": (
            f"{left} starts behind {right} with a higher initial speed on a passive marble-run channel"
        ),
        "two_marble_delayed_catch_up_collision": (
            f"{left} starts farther behind {right} with a higher initial speed on a passive marble-run channel"
        ),
        "two_marble_counterflow_collision": (
            f"{left} and {right} start moving toward each other along a passive marble-run channel"
        ),
    }
    return _environment_prefix(metadata) + clauses[pattern] + "."


def _three_object_caption(metadata: Mapping[str, Any], dynamic: list[dict[str, Any]]) -> str:
    """Initial facts in identity order, without claiming a future collision."""
    contract = _as_mapping(metadata.get("three_object"))
    template = _as_mapping(contract.get("template"))
    caption_template = template.get("caption_template")
    schema = schema_value(metadata.get("schema_version"))
    roles = _as_mapping(contract.get("roles"))
    descriptions = {"chain_transfer": {
        "P": "starts moving from one end along a line of three separated balls",
        "Q": "starts at rest in the middle of that line",
        "R": "starts at rest at the far end of that line",
    }, "successive_hits": {
        "P": "starts moving forward from behind two separated stationary balls",
        "Q": "starts at rest ahead and to one side of the moving ball's initial path",
        "R": "starts at rest ahead on the opposite side of that initial path",
    }, "converging_hits": {
        "P": "starts moving inward from one end of a line of three separated balls",
        "Q": "starts at rest in the middle of that line",
        "R": "starts moving inward from the opposite end of that line",
    }, "pair_control": {
        "P": "starts moving forward toward an initially separated stationary ball",
        "Q": "starts at rest ahead on that moving ball's initial path",
        "R": "starts moving in the same direction along a separate parallel lane",
    }, "ordered_contacts": {
        "P": "starts moving along the inclined channel toward two separated marbles ahead",
        "Q": "starts at rest in the middle of the three marbles",
        "R": "starts at rest farther ahead along the same initial channel",
    }}[template['id']]
    layout_variant=contract.get('layout_variant','axis_aligned')
    if layout_variant.startswith('angled_chain_'):
        side='left' if layout_variant.endswith('_left') else 'right'
        descriptions={
            'P':f"starts moving toward a stationary object offset to its {side}",
            'Q':f"starts at rest ahead and to the {side}, with another stationary object farther along the deflected path",
            'R':'starts at rest farther along the intended deflected transfer path',
        }
    elif layout_variant.startswith('crossing_control_'):
        side='left' if layout_variant.endswith('_left') else 'right'
        descriptions={
            'P':'starts moving forward toward an initially separated stationary object',
            'Q':"starts at rest ahead on that moving object's initial path",
            'R':f"starts moving across that path from the {side} along a separate crossing lane",
        }
    if caption_template=='three_object_pinball_initial':
        descriptions={'P':'starts moving across the upper pinfield toward an initially separated stationary ball',
            'Q':"starts at rest along that approaching ball's initial path",
            'R':'starts moving down the board from a separate initial position'}
    if caption_template=='three_object_mixed_initial_state':
        descriptions={role:text.replace('balls','objects').replace('ball','object') for role,text in descriptions.items()}
    reverse = {value: key for key, value in roles.items()}
    clauses = []
    for record in dynamic:
        role = reverse[record["object_id"]]
        clauses.append(f"the {record['semantic_label']} {descriptions[role]}")
    support = ("billiards table" if schema == "scenario_billiards_three_object_scene"
               else _support_label(metadata) or "flat support surface")
    if schema == "scenario_billiards_three_object_scene":
        # HDRI role/tier are inventory priorities, not descriptions of a room.
        environment = _as_mapping(_as_mapping(metadata.get("render")).get("environment"))
        prefix = "In an indoor room, " if _as_mapping(environment.get("room")) else ""
    else:
        prefix = _environment_prefix(metadata)
    if schema=='scenario_passive_pinball_three_object_scene':
        support='passive pinball board'
        prefix='In an indoor room, '
    if schema=='scenario_marble_run_three_object_scene':
        support='passive marble-run track'
        environment=_as_mapping(_as_mapping(metadata.get('render')).get('environment'))
        prefix='In an indoor room, ' if _as_mapping(environment.get('room')) else ''
    return prefix + "; ".join(clauses) + f", on the {support}."


def _trajectory_keys(object_id: str) -> dict[str, str]:
    return {
        "position_m": f"{object_id}__position_m",
        "quaternion_wxyz": f"{object_id}__quaternion_wxyz",
        "linear_velocity_m_s": f"{object_id}__linear_velocity_m_s",
        "angular_velocity_rad_s": f"{object_id}__angular_velocity_rad_s",
    }


def _is_billiards_layout(metadata: Mapping[str, Any]) -> bool:
    if schema_value(metadata.get("schema_version")) == "scenario_billiards_three_object_scene":
        return True
    simulation = _as_mapping(metadata.get("simulation"))
    physics = _as_mapping(metadata.get("physics"))
    return not _as_list(simulation.get("objects")) and bool(
        _as_list(physics.get("initial_states"))
    )


def _source_asset_id(record: Mapping[str, Any]) -> str | None:
    visual = _as_mapping(record.get("visual_profile"))
    for value in (record.get("asset_id"), visual.get("asset_id")):
        if value:
            return str(value)
    return None


def _normalise_records(metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    source = _simulation_objects(metadata)
    semantic_records = _as_list(
        _as_mapping(metadata.get("semantics")).get("objects")
    )
    published_sample = metadata.get("sample_kind") in {"base", "sweep"}
    semantic_labels = {
        str(record.get("object_id")): (
            str(record.get("semantic_label")).strip().lower()
            if published_sample
            else _public_object_label(record.get("semantic_label"))
        )
        for record in semantic_records
        if isinstance(record, Mapping)
        and record.get("object_id")
        and record.get("semantic_label")
    }
    result: list[dict[str, Any]] = []
    for index, record in enumerate(source):
        object_id = str(record["object_id"])
        result.append(
            {
                "object_id": object_id,
                "object_index": index,
                "role": "dynamic" if _is_dynamic(record) else "static",
                "semantic_label": semantic_labels.get(
                    object_id, _semantic_label(record, index)
                ),
                "asset_id": _source_asset_id(record),
            }
        )
    return result


def build_object_identity(
    metadata: Mapping[str, Any],
    *,
    trajectory_path: str | None = None,
    mask_path: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic cross-modal identity block without file I/O."""
    records = _normalise_records(metadata)
    dynamic = [record for record in records if record["role"] == "dynamic"]

    mentions = []
    trajectory_objects: dict[str, Any] = {}
    mask_objects: dict[str, Any] = {}
    object_records = []
    billiards_layout = _is_billiards_layout(metadata)
    for mask_instance_id, record in enumerate(records, start=1):
        object_id = str(record["object_id"])
        mention = f"the {record['semantic_label']}"
        trajectory_key = object_id if record["role"] == "dynamic" else None
        trajectory_array_index = (
            int(record["object_index"]) if billiards_layout and record["role"] == "dynamic" else None
        )
        object_records.append(
            {
                **record,
                "text_mention": mention,
                "trajectory_key": trajectory_key,
                "trajectory_array_index": trajectory_array_index,
                "mask_key": object_id,
                "mask_instance_id": mask_instance_id,
            }
        )
        mentions.append(
            {
                "object_id": object_id,
                "text": mention,
                "role": record["role"],
            }
        )
        mask_objects[object_id] = {
            "instance_id": mask_instance_id,
            "key": object_id,
        }
        if record["role"] == "dynamic":
            if billiards_layout:
                trajectory_objects[object_id] = {
                    "array_index": int(record["object_index"]),
                    "position_m": "position_m",
                    "quaternion_xyzw": "quaternion_xyzw",
                    "linear_velocity_m_s": "linear_velocity_m_s",
                }
            else:
                trajectory_objects[object_id] = {
                    "position_m": _trajectory_keys(object_id)["position_m"],
                    "quaternion_wxyz": _trajectory_keys(object_id)["quaternion_wxyz"],
                    "linear_velocity_m_s": _trajectory_keys(object_id)["linear_velocity_m_s"],
                    "angular_velocity_rad_s": _trajectory_keys(object_id)["angular_velocity_rad_s"],
                }

    if len(dynamic) == 1:
        caption = _one_object_caption(metadata, dynamic)
    elif len(dynamic) == 3 and schema_value(metadata.get("schema_version")) in {"scenario_pybullet_rigid_metadata", "scenario_billiards_three_object_scene", "scenario_passive_pinball_three_object_scene", "scenario_marble_run_three_object_scene"}:
        caption = _three_object_caption(metadata, dynamic)
    else:
        caption = _two_object_caption(metadata, dynamic)
    if caption is None:
        family = _motion_family(metadata)
        if family != "three_ball_collision":
            raise ValueError(
                f"multi-object motion needs an explicit caption: {family}"
            )
        labels = [str(record["semantic_label"]) for record in dynamic]
        subject = " and ".join(f"the {label}" for label in labels)
        caption = f"{subject} collide with one another on a billiards table."

    identity = {
        "schema_version": OBJECT_IDENTITY_SCHEMA_VERSION,
        "object_order": [str(record["object_id"]) for record in records],
        "objects": object_records,
        "text": {
            "caption": caption,
            "object_mentions": mentions,
            "template_version": "scenario_object_caption",
        },
        "trajectory": {
            "format": "npz",
            "layout": "frame_object_channel" if billiards_layout else "one_array_per_object",
            "path": trajectory_path,
            "path_policy": "bound_simulation_record" if trajectory_path is None else "metadata_relative",
            "objects": trajectory_objects,
        },
        "instance_masks": {
            "encoding": "rgba_alpha_antialiased_silhouette_mask",
            "path": mask_path,
            "path_policy": "bound_render_manifest" if mask_path is None else "metadata_relative",
            "path_layout": "object_id_subdirectories",
            "filename_pattern": "frame_{frame:04d}.png",
            "objects": mask_objects,
        },
    }
    sweep = _as_mapping(metadata.get("sweep"))
    target = sweep.get("target_object_id")
    if target is not None:
        identity["sweep_target"] = {
            "object_id": str(target),
            "validated": str(target) in set(identity["object_order"]),
        }
    return identity


def attach_object_identity(
    metadata: dict[str, Any],
    *,
    trajectory_path: str | None = None,
    mask_path: str | None = None,
) -> dict[str, Any]:
    """Attach the canonical cross-modal identity contract."""
    metadata["object_identity"] = build_object_identity(
        metadata,
        trajectory_path=trajectory_path,
        mask_path=mask_path,
    )
    return metadata
