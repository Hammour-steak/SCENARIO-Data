"""Generate, render and publish the three-object dataset."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from tools.core.schema import schema_value
from tools.cli.dataset_generation import (RELEASED_BASE_MANIFEST, SOURCE_MANIFEST, SOURCE_ROOT,
                                         generation_layout, publish_dataset, run)
from tools.core.json_io import frozen_json, read_json
from tools.dataset_contract.trajectory_contract import object_trajectory_view
from tools.physics.pybullet_backend_dispatcher import dispatch_simulation
from tools.physics.run_pybullet_batch import worker_context
from tools.release.base_release_view import PipelineSpec
from tools.release.source_release import publish_source_release
from tools.rendering.prepare_three_object import prepare_group, write_manifest, RENDERERS
from tools.rendering.three_object_camera import solve_three_object_camera
from tools.rendering.three_object_billiards_camera import solve_billiards_camera
from tools.rendering.three_object_pinball_camera import solve_pinball_camera
from tools.rendering.three_object_marble_camera import solve_marble_camera
from tools.sampling.derive_physics_sweep import load_sweep_config, _load_prior_indexes
from tools.sampling.three_object_fingerprints import physics_fingerprint
from tools.core.sampling_counts import allocate_counts
from tools.sampling.three_object_generation import CandidateFactory, GENERIC_RULES
from tools.sampling.three_object_sweeps import derive_group

CODE_ROOT = Path(__file__).resolve().parents[2]
MAX_ATTEMPTS = 64
MODE_WEIGHTS = {'sphere': 30, 'mixed': 18, 'motion': 18, 'multi_mesh': 20, 'inclined': 6,
                'exact_support': 5, 'billiards': 1, 'passive_pinball': 1, 'marble_run': 1}
SCHEMAS = {'generic': 'scenario_pybullet_rigid_metadata', 'billiards': 'scenario_billiards_three_object_scene',
           'passive_pinball': 'scenario_passive_pinball_three_object_scene', 'marble_run': 'scenario_marble_run_three_object_scene'}


def simulation(metadata_path: Path, output: Path, root: Path, resume: bool) -> dict:
    path = output/'simulation_record.json'
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        result = read_json(path)
    else:
        result = dispatch_simulation(metadata_path, output, root)
    if not result['audit_passed']:
        raise ValueError(f'physics audit failed: {result["scene_id"]} {result["failed_checks"]}')
    return result


def solve_camera(root, metadata, arrays):
    schema = schema_value(metadata['schema_version'])
    solvers = {'scenario_billiards_three_object_scene': solve_billiards_camera,
               'scenario_passive_pinball_three_object_scene': solve_pinball_camera,
               'scenario_marble_run_three_object_scene': solve_marble_camera}
    if schema in solvers:
        return solvers[schema](root, metadata, arrays)
    return solve_three_object_camera(metadata, object_trajectory_view(metadata, arrays), root=root)


def initialize_candidates(factory_args):
    global FACTORY
    FACTORY = CandidateFactory(*factory_args)


def admit_slot(job):
    root, base_dir, mode, ordinal, attempts, resume = job
    result_path = base_dir/'groups'/f'{mode}_{ordinal:06d}.json'
    if result_path.exists():
        if not resume:
            raise FileExistsError(result_path)
        return read_json(result_path)
    if mode in GENERIC_RULES:
        FACTORY.generic_context(mode)
    else:
        FACTORY.special_context(mode)
    errors = []
    for attempt in range(attempts):
        try:
            metadata = FACTORY.build(mode, ordinal, attempt)
            path = base_dir/'scenes'/metadata['scene_id']/'metadata.json'
            frozen_json(path, metadata)
            physical = simulation(path, base_dir/'physics'/metadata['scene_id'], root, resume)
            with np.load(physical['trajectory_path']) as arrays:
                camera = solve_camera(root, metadata, {key: arrays[key] for key in arrays.files})
            record = {'scene_id': metadata['scene_id'], 'metadata_path': path.relative_to(root).as_posix(),
                      'source_schema_version': schema_value(metadata['schema_version']),
                      'family': 'generic' if mode in GENERIC_RULES else mode, 'mode': mode,
                      'physics': physical, 'camera': camera, 'physics_fingerprint': physics_fingerprint(metadata, root=root)}
            frozen_json(result_path, record)
            return record
        except ValueError as error:
            errors.append(str(error))
    raise ValueError(f'{mode} slot {ordinal} found no valid scene in {attempts} attempts: {errors[-3:]}')


def simulate_member(job):
    root, path, output, resume, kind = job
    return {**simulation(path, output, root, resume), 'ok': True, 'kind': kind}


def execute(args):
    root = CODE_ROOT
    counts = allocate_counts(args.count, MODE_WEIGHTS, minimum=1)
    layout = generation_layout(root, args.work_id, args.release_root, object_count=3)
    factory_args = (root, root/SOURCE_ROOT, root/SOURCE_MANIFEST, root/RELEASED_BASE_MANIFEST, args.work_id, args.seed)
    jobs = [(root, layout.base_dataset, mode, index, MAX_ATTEMPTS, args.resume)
            for mode, count in counts.items() for index in range(count)]
    groups = []
    adapter_jobs = defaultdict(list)
    for job in jobs:
        adapter_jobs['generic' if job[2] in GENERIC_RULES else job[2]].append(job)
    for batch in adapter_jobs.values():
        with ProcessPoolExecutor(max_workers=min(args.physics_workers, len(batch)), mp_context=worker_context(),
                                 initializer=initialize_candidates, initargs=(factory_args,)) as executor:
            groups.extend(executor.map(admit_slot, batch))
    fingerprints = [group['physics_fingerprint'] for group in groups]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError('duplicate admitted physical groups; use another seed')
    frozen_json(layout.base_manifest, {'schema_version': 'scenario_three_object_base_manifest',
                                      'sample_count': len(groups), 'records': groups})
    metadata_records = []
    jobs = []
    parent_by_scene = {}
    configs = {}
    for group in groups:
        family = group['family']
        config_name = {'generic': 'three_object_physics_sweep', 'billiards': 'three_object_billiards_physics_sweep',
                       'passive_pinball': 'three_object_pinball_physics_sweep', 'marble_run': 'three_object_marble_physics_sweep'}[family]
        config_path = CODE_ROOT/'configs'/f'{config_name}.json'
        if family not in configs:
            config = load_sweep_config(config_path)
            configs[family] = (config, *_load_prior_indexes(root, config))
        config, profiles, registry = configs[family]
        path = root/group['metadata_path']
        for member in derive_group(read_json(path), path, root, config, config_path, profiles, registry):
            member_path = layout.sweep_metadata/member['scene_id']/'metadata.json'
            frozen_json(member_path, member)
            sweep = member['sweep']
            metadata_records.append({'path': member_path.relative_to(root).as_posix(),
                                     'scene_id': member['scene_id'], 'parent': sweep['parent_metadata_path'],
                                     'source_schema_version': schema_value(member['schema_version']),
                                     **{key: sweep.get(key) for key in ('kind', 'axis', 'level_index', 'value', 'target_object_id', 'target_object_index')}})
            parent_by_scene[member['scene_id']] = group['scene_id']
            jobs.append((root, member_path, layout.sweep_physics/member['scene_id'], args.resume, sweep['kind']))
    frozen_json(layout.sweep_metadata/'manifest.json', {'schema_version': 'scenario_physics_sweep_metadata_manifest',
                                                       'sample_count': len(metadata_records), 'records': metadata_records})
    adapter_jobs = defaultdict(list)
    for record, job in zip(metadata_records, jobs):
        adapter_jobs[schema_value(record['source_schema_version'])].append(job)
    physical = []
    for batch in adapter_jobs.values():
        with ProcessPoolExecutor(max_workers=min(args.physics_workers, len(batch)), mp_context=worker_context()) as executor:
            physical.extend(executor.map(simulate_member, batch))
    frozen_json(layout.sweep_physics/'manifest.json', {'schema_version': 'scenario_dispatched_physics_manifest',
                                                     'sample_count': len(physical), 'records': physical})
    if not (layout.source_release/'manifest.json').exists():
        publish_source_release(root=root, base_manifest_path=layout.base_manifest,
                               sweep_metadata_manifest_path=layout.sweep_metadata/'manifest.json',
                               sweep_physics_manifest_path=layout.sweep_physics/'manifest.json', output=layout.source_release,
                               object_count=3, target_object_indices=(0,), dataset_id='scenario_three_object')
    by_parent = defaultdict(list)
    for record in physical:
        by_parent[parent_by_scene[record['scene_id']]].append(record)
    bound = defaultdict(list)
    for group in groups:
        family, records = prepare_group(root, layout.sweep_render, group, by_parent[group['scene_id']])
        bound[family].extend(records)
    specs = []
    for family, records in bound.items():
        manifest = write_manifest(root, layout.sweep_render, family, records)
        generic = family == 'generic'
        result_path = layout.sweep_render/family/'render_manifest.json'
        command = [sys.executable, '-m', 'tools.rendering.render_pybullet_manifest' if generic else 'tools.rendering.render_asset_proxy_manifest',
                   '--manifest', str(manifest), '--result-manifest', str(result_path),
                   '--workers', str(args.render_workers), '--gpus', args.gpus]
        if not generic:
            command.extend(('--renderer', RENDERERS[family]))
        if args.resume:
            command.append('--resume')
        run(command)
        specs.append(PipelineSpec(family, SCHEMAS[family], root, layout.sweep_render/family))
    return publish_dataset(expected_object_count=3, release_project_root=root, release_manifest=layout.source_release/'manifest.json',
                           release_root=layout.canonical_release, pipeline_specs=specs,
                           workers=args.render_workers, resume=args.resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-id', required=True)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--seed', type=int, default=20260912)
    parser.add_argument('--release-root', type=Path, default=Path('outputs/three_object'))
    parser.add_argument('--physics-workers', type=int, default=4)
    parser.add_argument('--render-workers', type=int, default=4)
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--resume', action='store_true')
    print(json.dumps(execute(parser.parse_args()), indent=2))


if __name__ == '__main__':
    main()
