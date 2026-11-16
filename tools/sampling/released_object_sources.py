"""Read released one-object scenes for the two- and three-object samplers."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

from tools.core.schema import schema_value
from tools.core.json_io import read_json

def declared_within(root: Path, value: Path) -> Path:
    # Join without resolving symlinks inside the source pool.
    return Path(os.path.abspath(root.resolve() / value))


def release_metadata_records(*, released_path: Path,
                             released: dict[str, Any], families: tuple[str, ...]) -> dict:
    base_root = released_path.parent.resolve()
    result = {}
    for family in families:
        binding = released['pipelines'][family]
        path = declared_within(base_root, Path(str(binding['manifest'])))
        for record in read_json(path)['records']:
            scene_id = str(record['scene_id'])
            metadata_path = declared_within(base_root, path.parent / scene_id / 'metadata.json')
            result[scene_id] = (family, read_json(metadata_path))
    return result


def released_generation_records(*, root: Path, released_base_manifest_path: Path,
                                source_root: Path, source_manifest_path: Path,
                                family_schemas: dict) -> list[dict]:
    """Return the selected released base records with their raw generation inputs."""
    root, source_root = root.resolve(), source_root.resolve()
    released_path = declared_within(root, released_base_manifest_path)
    generation_path = declared_within(source_root, source_manifest_path)
    released, generation = read_json(released_path), read_json(generation_path)
    bases = [r for r in generation['records'] if r.get('kind') == 'base']
    released_records = release_metadata_records(released_path=released_path,
        released=released, families=tuple(family_schemas.values()))
    selected = [r for r in bases if schema_value(r.get('source_schema_version')) in family_schemas]
    result = []
    for record in selected:
        family, release_metadata = released_records[record['scene_id']]
        metadata = read_json(declared_within(source_root, Path(record['path'])))
        result.append({'record': record, 'metadata': metadata, 'release_metadata': release_metadata,
            'source': {'scene_id': str(metadata['scene_id']), 'source_family': family}})
    return result


def localize_marble_source_rows(rows,source_root,data_root,collision_directory):
    """Copy the marble-run collision meshes into the work directory and rebind them."""
    collision_directory=Path(collision_directory)
    result=copy.deepcopy(rows)
    for row in result:
        for c in row['metadata']['physics']['fixture']['mesh_components']:
            collision=c['collision'];source=source_root/collision['path']
            target=collision_directory/(collision['sha256']+'.obj')
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                target.write_bytes(source.read_bytes())
            collision['path']=target.relative_to(data_root).as_posix()
    return result
