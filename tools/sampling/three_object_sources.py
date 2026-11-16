"""Load the released objects and hosts that three-object scenes draw from."""
from collections import Counter
from pathlib import Path

import numpy as np

from tools.sampling.released_asset_sources import asset_object_template
from tools.sampling.released_asset_hosts import asset_host_template
from tools.sampling.released_object_sources import released_generation_records
from tools.scene_rules.three_object import validate_host


def _source_family_schemas(source: dict) -> dict[str, str]:
    schemas = source.get("generation_metadata_schemas")
    if schemas is None:
        schemas = {"generic": source["generation_metadata_schema"]}
    return {schema: family for family, schema in schemas.items()}


def load_sources(
    *,
    root: Path,
    source_root: Path,
    source_manifest: Path,
    released_manifest: Path,
    rules: dict,
) -> dict:
    source = rules["matrix"]["source"]
    rows = released_generation_records(
        root=root,
        released_base_manifest_path=released_manifest,
        source_root=source_root,
        source_manifest_path=source_manifest,
        family_schemas=_source_family_schemas(source),
    )
    objects = []
    hosts = []
    mixed = rules["matrix"].get("geometry_scope") in {"mixed_flat_R","motion_diversity","multi_mesh_pair_roles"}
    compound_enabled = rules["matrix"].get("coverage_mode") == "multi_mesh_pair_roles"
    mesh_hosts_enabled = rules["matrix"].get("coverage_mode") == "exact_mesh_host"
    registry_cache = {}
    asset_host_sources = {}
    for original in sorted(rows, key=lambda row: row["source"]["scene_id"]):
        family = original["source"]["source_family"]
        row = original
        if family == "asset":
            support_asset_id = str(original["metadata"]["assets"]["support_asset_id"])
            asset_host_sources.setdefault(support_asset_id, original)
            template, _ = asset_object_template(
                source_root=source_root,
                generation_metadata=original["metadata"],
                release_metadata=original["release_metadata"],
                eligibility=source["asset_eligibility"],
                registry_cache=registry_cache,
                include_compound_inertia_reference=compound_enabled,
            )
            if template is None:
                continue
            row = {**original, "metadata": template}

        obj = row["metadata"]["simulation"]["objects"][0]
        geometry = obj["geometry"]
        size = np.asarray(geometry["size_m"])
        if (
            geometry["type"] == "sphere"
            and np.isfinite(size).all()
            and (size > 0).all()
            and np.allclose(size, size[0], rtol=0, atol=1e-9)
        ):
            objects.append(row)
        elif mixed and geometry["type"] in {"cuboid", "cylinder"}:
            from tools.core.primitive_support import initial_extents

            if obj["collision_profile"]["type"] == "compound" and not compound_enabled:
                continue
            try:
                initial_extents(obj)
            except ValueError:
                pass
            else:
                objects.append(row)
        if family == "generic":
            try:
                validate_host(row["metadata"], rules["scene"])
            except ValueError:
                pass
            else:
                hosts.append(row)
    if mesh_hosts_enabled:
        required = list(rules["matrix"]["required_support_asset_ids"])
        donors_by_environment = {}
        for row in hosts:
            category = row["metadata"]["appearance"]["scene_visual"]["environment_category"]
            donors_by_environment.setdefault(category, []).append(row)
        for values in donors_by_environment.values():
            values.sort(key=lambda value: value["source"]["scene_id"])
        categories = sorted(donors_by_environment)
        donor_offsets = Counter()
        overrides = rules["matrix"].get("effective_safe_surface_overrides", {})
        mesh_hosts = []
        for index, asset_id in enumerate(required):
            category = categories[index % len(categories)]
            donor = donors_by_environment[category][donor_offsets[category]]
            donor_offsets[category] += 1
            original = asset_host_sources[asset_id]
            template = asset_host_template(
                source_root=source_root,
                runtime_root=root,
                generation_metadata=original["metadata"],
                environment_host_template=donor["metadata"],
                effective_surface_override=overrides.get(asset_id),
                registry_cache=registry_cache,
            )
            mesh_hosts.append({
                "metadata": template,
                "source": original["source"],
                "environment_source": donor["source"],
            })
        hosts.extend(mesh_hosts)
    return {"objects": objects, "hosts": hosts}
