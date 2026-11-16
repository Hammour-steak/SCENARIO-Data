"""Asset ids, billiards appearance templates and attribution for dataset releases."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ATTRIBUTION_SCHEMA = "scenario_asset_attribution_manifest"


def collect_asset_ids(value: Any, destination: set[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "asset_id" and isinstance(item, str):
                destination.add(item)
            collect_asset_ids(item, destination)
    elif isinstance(value, list):
        for item in value:
            collect_asset_ids(item, destination)


def load_billiards_templates(project_root: Path) -> dict[str, dict[str, str]]:
    path = project_root / "configs" / "asset_scene_composition.json"
    catalog = json.loads(path.read_text(encoding="utf-8"))
    result: dict[str, dict[str, str]] = {}
    for record in catalog["records"]:
        templates = record.get("component_policy", {}).get("material_template_objects")
        if isinstance(templates, dict):
            result[str(record["asset_id"])] = {
                str(object_id): str(object_name)
                for object_id, object_name in templates.items()
            }
    return result


def build_attribution(
    project_root: Path,
    used_asset_ids: set[str],
    used_hdri: set[str],
) -> dict[str, Any]:
    third_party = json.loads(
        (project_root / "assets" / "THIRD_PARTY_ASSETS.json").read_text(encoding="utf-8")
    )
    sketchfab = {
        str(item["asset_id"]): item for item in third_party["sketchfab"]["records"]
    }
    profiles = json.loads(
        (
            project_root / "configs" / "physassets_core_object_profiles.json"
        ).read_text(encoding="utf-8")
    )
    physassets: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for profile in profiles["profiles"]:
        for variant in profile["visual_variants"]:
            physassets[str(variant["asset_id"])] = (profile, variant)
    material_catalog = json.loads(
        (project_root / "assets" / "manifests" / "polyhaven_render_library.json").read_text(
            encoding="utf-8"
        )
    )
    materials = {str(item["asset_id"]) for item in material_catalog["assets"]}

    physasset_records = []
    sketchfab_records = []
    material_records = []
    for asset_id in sorted(used_asset_ids):
        if asset_id in physassets:
            profile, variant = physassets[asset_id]
            license_record = variant["license"]
            physasset_records.append(
                {
                    "asset_id": asset_id,
                    "kind": "dynamic_object",
                    "provider": "Objaverse",
                    "semantic_profile_id": str(profile["id"]),
                    "name": str(license_record["title"]),
                    "author": str(license_record["author"]),
                    "license": str(license_record["license"]),
                    "source_url": str(license_record["source"]),
                }
            )
        elif asset_id in sketchfab:
            item = sketchfab[asset_id]
            sketchfab_records.append(
                {
                    "asset_id": asset_id,
                    "kind": str(item["family"]),
                    "provider": "Sketchfab",
                    "name": str(item["name"]),
                    "author": str(item["author"]),
                    "license": str(item["license"]),
                    "source_url": str(item["source"]),
                }
            )
        elif asset_id in materials:
            source_name = re.sub(r"_\d+k$", "", asset_id)
            material_records.append(
                {
                    "asset_id": asset_id,
                    "kind": "material",
                    "provider": "Poly Haven",
                    "license": "CC0-1.0",
                    "source_url": f"https://polyhaven.com/a/{source_name}",
                }
            )
        else:
            raise ValueError(f"unattributed asset id: {asset_id}")

    hdri_records = [
        {
            "asset_id": name,
            "kind": "hdri",
            "provider": "Poly Haven",
            "license": "CC0-1.0",
            "source_url": f"https://polyhaven.com/a/{name}",
        }
        for name in sorted(used_hdri)
    ]

    records = [
        *physasset_records,
        *sketchfab_records,
        *material_records,
        *hdri_records,
    ]
    return {
        "schema_version": ATTRIBUTION_SCHEMA,
        "record_count": len(records),
        "counts": {
            "objaverse": len(physasset_records),
            "sketchfab": len(sketchfab_records),
            "polyhaven_material": len(material_records),
            "polyhaven_hdri": len(hdri_records),
        },
        "records": records,
    }
