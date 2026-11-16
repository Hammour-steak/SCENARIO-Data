"""Convert released real-table supports into hosts for multi-object scenes.

A released generic scene supplies the surrounding room.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from tools.core.json_io import read_json
from tools.sampling.released_object_sources import declared_within


def _registry_record(
    *,
    source_root: Path,
    metadata: dict[str, Any],
    asset_id: str,
    registry_cache: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    path = declared_within(source_root, Path(str(metadata['registry']['path'])))
    key = str(path)
    if key not in registry_cache:
        registry_cache[key] = {
            str(record['asset_id']): record for record in read_json(path)['records']
        }
    return registry_cache[key][asset_id]


def _effective_surface(
    declared: dict[str, Any], override: dict[str, Any] | None
) -> dict[str, Any]:
    if override is None:
        return copy.deepcopy(declared)
    return {
        'id': str(declared['id']),
        'center_xy_m': [float(value) for value in override['center_xy_m']],
        'size_xy_m': [float(value) for value in override['size_xy_m']],
        'z_m': float(override['z_m']),
    }


def asset_host_template(
    *,
    source_root: Path,
    runtime_root: Path,
    generation_metadata: dict[str, Any],
    environment_host_template: dict[str, Any],
    effective_surface_override: dict[str, Any] | None,
    registry_cache: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Return one common rigid host backed by a released exact support mesh."""
    physics = generation_metadata['physics']
    asset_id = str(generation_metadata['assets']['support_asset_id'])
    binding = copy.deepcopy(physics['static_support_binding'])
    declared_surface = physics['support_surface']
    registry = _registry_record(
        source_root=source_root,
        metadata=generation_metadata,
        asset_id=asset_id,
        registry_cache=registry_cache,
    )
    if not bool(registry.get('admission', {}).get('sampling_enabled', False)):
        raise ValueError('asset host registry record is not sampling-enabled')

    backend = read_json(declared_within(runtime_root, Path(str(physics['backend_config']['path']))))
    contact = backend['asset_proxy_rules']['contact']['support']
    support_dynamics = {
        'lateral_friction': float(contact['lateral_friction']),
        'restitution': float(contact['restitution']),
    }
    surface = _effective_surface(declared_surface, effective_surface_override)
    center = [float(value) for value in surface['center_xy_m']]
    size = [float(value) for value in surface['size_xy_m']]
    plane = float(surface['z_m'])
    target_size = [float(value) for value in binding['target_support_frame']['size_xy_m']]

    scene = copy.deepcopy(environment_host_template)
    support = {
        'support_shape': 'rectangular_slab',
        'topology': 'flat_surface',
        'layout': 'exact_mesh_tabletop',
        'semantic_type': str(registry['semantic_category']),
        'scene_class': 'raised_flat',
        'size_m': [target_size[0], target_size[1], 0.05],
        'surface_center_z_m': plane,
        'safe_surface_bounds': {
            'x': [round(center[0] - size[0] / 2.0, 6), round(center[0] + size[0] / 2.0, 6)],
            'y': [round(center[1] - size[1] / 2.0, 6), round(center[1] + size[1] / 2.0, 6)],
        },
        'surface_frame': {
            'normal': [0.0, 0.0, 1.0],
            'slope_angle_degrees': 0.0,
            'tangent_cross': [1.0, 0.0, 0.0],
            'tangent_uphill': [0.0, 1.0, 0.0],
        },
        'colliders': [{
            'id': 'support',
            'role': 'primary_support',
            'primitive': 'box',
            'size_m': [target_size[0], target_size[1], 0.05],
            'position_m': [
                float(binding['target_support_frame']['center_xy_m'][0]),
                float(binding['target_support_frame']['center_xy_m'][1]),
                plane - 0.025,
            ],
            'rotation_euler_degrees': [0.0, 0.0, 0.0],
            'collision_enabled': False,
            'visible': False,
            'occludes_camera': False,
        }],
        'dynamics': support_dynamics,
        'exact_static_binding': binding,
        'collision_authority': 'exact_static_proxy',
        'placement_surface': surface,
        'asset_id': asset_id,
    }
    scene['simulation']['support'] = support
    environment = scene['environment_binding']
    environment['dynamics'] = {'policy': 'inherit_primary_support', **support_dynamics}

    visual = registry['visual']
    support_visual = {
        'id': f'exact_asset_host_{asset_id}',
        'visual_type': 'mesh_support',
        'support_ids': [str(registry['semantic_category'])],
        'asset_id': asset_id,
        'path': str(visual['path']),
        'material_policy': 'source_or_bound_fallback',
        'requires_image_texture': bool(visual.get('requires_image_texture', False)),
        'license': str(visual['license']),
    }
    scene['appearance']['support_visual'] = support_visual
    interaction = scene['semantic_sampling']['five_dimensions']['support_interaction']
    interaction.update({
        'scene_class': 'raised_flat',
        'support_type': str(registry['semantic_category']),
        'support_layout': 'exact_mesh_tabletop',
        'support_shape': 'rectangular_slab',
        'support_visual_profile': support_visual['id'],
        'support_visual_type': 'mesh_support',
        'collision_authority': 'exact_static_proxy',
    })
    interaction['scene_visual_profile'] = scene['appearance']['scene_visual']['id']
    interaction['scene_visual_type'] = scene['appearance']['scene_visual']['visual_type']
    return scene
