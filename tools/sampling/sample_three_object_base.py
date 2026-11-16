"""Build generic three-object scenes from released objects and a host scene."""
from __future__ import annotations
import copy
from pathlib import Path

from tools.core.paths import safe_scene_id
from tools.dataset_contract.object_identity_contract import attach_object_identity
from tools.motion_rules.three_object.motion import apply_motion
from tools.sampling.object_collection import compile_object_collection_scene
from tools.sampling.three_object_sampling_request import candidate_seed, OBJECT_IDS
from tools.scene_rules.three_object import validate_initial_layout


def build_three_object_scene(*, host_source: dict, object_sources: list[dict], rules: dict,
                            scene_id: str, candidate_index: int=0, role_order: list[str]|None=None,
                            speed_m_s: float=1.2, spacing_ratio: float=2.0,
                            template_id: str='chain_transfer',offset_ratio: float=0.6,
                            requested_view_family: str='front_oblique',sampling_cell_id: str|None=None,
                            motion_axis: str='world_x',layout_variant: str='axis_aligned',
                            root: Path|None=None) -> dict:
    scene_id=safe_scene_id(scene_id)
    host=host_source['metadata']
    scene=compile_object_collection_scene(host,[r['metadata'] for r in object_sources],[{'object_id':o} for o in OBJECT_IDS])
    cell_id=sampling_cell_id or template_id+':'+','.join(role_order or ['P','Q','R'])
    seeds={purpose:candidate_seed(rules['matrix']['master_seed'],cell_id,candidate_index,purpose) for purpose in rules['matrix']['seed_domains']}
    scene.update(scene_id=scene_id,dataset_id='scenario_three_object',dataset_stage='three_object_base',
                 seed=seeds['physics'],sample_index=candidate_index)
    scene['qa']={'status':'sampled_pending_simulation','limits':copy.deepcopy(host['qa']['limits'])}
    media=rules['media']
    scene['render_request']={'resolution':copy.deepcopy(media['resolution']),'samples':media['samples'],
                             'engine':media['render_engine'],'fps':media['output_fps']}
    scene['simulation']['time'].update(duration_s=media['duration_s'],output_fps=media['output_fps'],frame_count=media['frame_count'])
    scene['camera_request']={'policy':'three_object_base_events','requested_view_family':requested_view_family}
    scene['source_binding']={'objects':[copy.deepcopy(r['source']) for r in object_sources],
                             'host':copy.deepcopy(host_source['source']),'seeds':seeds}
    if 'environment_source' in host_source:
        scene['source_binding']['host_environment']=copy.deepcopy(host_source['environment_source'])
    apply_motion(scene,rules,role_order=role_order or ['P','Q','R'],speed_m_s=speed_m_s,spacing_ratio=spacing_ratio,
                 template_id=template_id,offset_ratio=offset_ratio,motion_axis=motion_axis,
                 layout_variant=layout_variant)
    validate_initial_layout(scene,rules['scene'],rules['motion']['thresholds']['initial_separation_m'],root=root)
    attach_object_identity(scene)
    return scene
