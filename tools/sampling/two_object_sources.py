"""Select object and host sources for two-object scenes from released one-object scenes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.sampling.released_asset_sources import (
    asset_object_template,
)
from tools.sampling.released_object_sources import released_generation_records
from tools.scene_rules.two_object import (
    resolve_scene_rule,
)


def released_source_pool(
    *,
    root: Path,
    released_base_manifest_path: Path,
    source_root: Path,
    source_manifest_path: Path,
    matrix: dict[str, Any],
    scene_rules: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load hosts and objects from the released one-object scenes."""

    eligibility = matrix["candidate_pool"]["object_eligibility"]
    host_eligibility = scene_rules["host_eligibility"]
    family_schemas = {
        str(record["generation_metadata_schema_version"]): str(record["id"])
        for record in matrix["candidate_pool"]["object_source_families"]
    }
    sources = released_generation_records(
        root=root, released_base_manifest_path=released_base_manifest_path,
        source_root=source_root, source_manifest_path=source_manifest_path,
        family_schemas=family_schemas,
    )

    objects: list[dict[str, Any]] = []
    hosts: list[dict[str, Any]] = []
    registry_cache: dict[str, dict[str, dict[str, Any]]] = {}
    allowed_visual_types = set(host_eligibility["allowed_visual_types"])
    geometry_types = {
        str(record["geometry_type"])
        for record in matrix["shape_families"]["families"]
    }

    for verified in sources:
        metadata = verified["metadata"]
        release_metadata = verified["release_metadata"]
        source = verified["source"]
        source_family = source["source_family"]

        if source_family == "generic":
            obj = metadata["simulation"]["objects"][0]
            support = metadata["simulation"]["support"]
            scene_class = str(support.get("scene_class", ""))
            scene_rule = resolve_scene_rule(scene_rules, support)
            if scene_rule is not None:
                roles = {
                    str(collider.get("role", ""))
                    for collider in support.get("colliders", [])
                    if isinstance(collider, dict)
                }
                required_roles = set(host_eligibility["required_collider_roles"])
                allowed_roles = set(host_eligibility["allowed_collider_roles"])
                motion_neutral = required_roles.issubset(roles) and roles.issubset(
                    allowed_roles
                )
                camera_unbounded = support.get("camera_envelope") is None
                if motion_neutral and camera_unbounded:
                    scene_visual = metadata["appearance"]["scene_visual"]
                    visual_id = str(scene_visual.get("id", ""))
                    visual_type = str(scene_visual.get("visual_type", ""))
                    environment_category = str(
                        scene_visual.get("environment_category", "")
                    )
                    if visual_type in allowed_visual_types:
                        hosts.append(
                            {
                                "metadata": metadata,
                                "source": source,
                                "scene_rule_id": str(scene_rule["id"]),
                                "scene_class": scene_class,
                                "visual_profile_id": visual_id,
                                "visual_type": visual_type,
                                "environment_category": environment_category,
                            }
                        )
            template = metadata
        else:
            template, _ = asset_object_template(
                source_root=source_root,
                generation_metadata=metadata,
                release_metadata=release_metadata,
                eligibility=eligibility,
                registry_cache=registry_cache,
            )
            if template is None:
                continue
            obj = template["simulation"]["objects"][0]

        shape = str(obj.get("geometry", {}).get("type", ""))
        pose_profile = str(obj.get("initial_state", {}).get("pose_profile", ""))
        if (
            obj.get("body_model") != eligibility["body_model"]
            or shape not in geometry_types
            or pose_profile != eligibility["required_pose_profile"]
        ):
            continue
        foreground = template["semantic_sampling"]["five_dimensions"][
            "foreground_object"
        ]
        objects.append(
            {
                "metadata": template,
                "source": source,
                "source_family": source_family,
                "shape_family_id": shape,
                "scale_bin": str(foreground.get("scale_bin", "")),
                "visual_profile_id": str(obj.get("visual_profile", {}).get("id", "")),
            }
        )
    return objects, hosts
