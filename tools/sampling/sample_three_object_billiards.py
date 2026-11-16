"""Compose three-ball billiards scene metadata from released billiards scenes."""
from __future__ import annotations
import copy
from pathlib import Path
from tools.assets.billiards_template import refresh_billiards_fixture
from tools.core.json_io import read_json
from tools.core.paths import safe_scene_id
from tools.dataset_contract.object_identity_contract import attach_object_identity
from tools.motion_rules.three_object.billiards import IDS, SCHEMA, initial_states


def load_billiards_rules(code_root: Path) -> dict:
    config = read_json(code_root / 'configs/three_object_billiards_rules.json')
    documents = {key: read_json(code_root / config[key]['path']) for key in ('motion_rules', 'scene_rules')}
    return {'config': config, **documents}


def build_three_object_billiards_scene(*, data_root: Path, host_source: dict, object_sources: list[dict],
        rules: dict, scene_id: str, role_order: list[str], material_slots: list[str], parameters: dict,
        seeds: dict, requested_view: str) -> dict:
    config = rules['config']
    scene =refresh_billiards_fixture(data_root, host_source['metadata'])
    for key in ('sweep', 'admission', 'object_identity', 'simulation_record', 'outputs', 'implementation'):
        scene.pop(key, None)
    fixture = scene['physics']['static_support_binding']; radius = float(object_sources[0]['metadata']['physics']['ball_radius_m'])
    states = initial_states(radius, fixture['target_support_frame']['safe_surface'], config['initial_limits'], parameters)
    visual = fixture['visual']; objects = []
    for oid, role, slot, source in zip(IDS, role_order, material_slots, object_sources):
        original = source['metadata']; physics = original['physics']
        if physics['ball_radius_m'] != radius:
            raise ValueError('initial billiards scope requires equal source radii')
        extras = read_json(data_root / physics['backend_config']['path'])['billiards_rules']['ball_dynamics']
        material = copy.deepcopy(physics['runtime_material'])
        material.update({key: float(extras[key]) for key in ('rolling_friction', 'spinning_friction', 'linear_damping', 'angular_damping')})
        objects.append({'object_id': oid, 'semantic_type': 'billiard_ball', 'body_model': 'rigid_body',
            'geometry': {'type':'sphere', 'size_m':[2 * radius] * 3},
            'collision_proxy': {'type':'sphere', 'radius_m':radius}, 'material':material,
            'initial_state': copy.deepcopy(states[role]),
            'visual_profile': {'asset_id':fixture['asset_id'], 'path':visual['path'], 'material_slot':slot}})
    scene.update(schema_version=SCHEMA, scene_id=safe_scene_id(scene_id), dataset_id='scenario_three_object',
                 dataset_stage='three_object_base', seed=seeds['physics'])
    for key in ('initial_states','ball_mass_kg','ball_radius_m','runtime_material','trajectory_path','audit_path','simulation_record_path','two_object_quality'):
        scene['physics'].pop(key, None)
    scene['physics']['profile'] = 'chain_transfer'
    media = config['media']
    scene['physics'].update({key: media[key] for key in ('duration_s','output_fps','frame_count')})
    scene['simulation'] = {'objects': objects}
    scene['semantics'] = {'scene_family':'billiards', 'dynamic_object_count':3, 'motion_profile':'chain_transfer',
                          'description':'Three separated spheres start in a line on the billiards bed; only the end sphere moves initially.'}
    scene['render'].update(engine=media['render_engine'], resolution=copy.deepcopy(media['resolution']), samples=media['samples'])
    for key in ('video_path','inspection_frame_dir'):
        scene['render'].pop(key,None)
    scene.pop('camera',None)
    scene['camera_request'] = {'policy':'three_object_base_events', 'requested_view_family':requested_view}
    template = copy.deepcopy(next(t for t in rules['motion_rules']['templates'] if t['id']=='chain_transfer'))
    scene['three_object'] = {'schema_version':'scenario_three_object_billiards_motion_contract', 'template':template,
        'roles':dict(zip(role_order, IDS)), 'thresholds':copy.deepcopy(rules['motion_rules']['thresholds']),
        'initial_limits':copy.deepcopy(config['initial_limits']),
        'initial_parameters':copy.deepcopy(parameters), 'camera_rules':copy.deepcopy(rules['scene_rules']['camera'])}
    scene['source_binding'] = {'objects':[copy.deepcopy(r['source']) for r in object_sources], 'host':copy.deepcopy(host_source['source']),
        'seeds':copy.deepcopy(seeds),
        'appearance_assignment': {'policy':'permuted_three_verified_fixture_material_slots', 'object_slots':dict(zip(IDS,material_slots))}}
    attach_object_identity(scene)
    return scene
