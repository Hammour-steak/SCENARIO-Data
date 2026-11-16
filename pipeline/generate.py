#!/usr/bin/env python3
"""Install resources and generate SCENARIO-Data datasets with one command."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
NAMES = {1: 'one_object', 2: 'two_object', 3: 'three_object'}


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--objects', choices=('1', '2', '3', 'all'), default='1')
    result.add_argument('--count', type=int, default=100, help='Number of bases per selected object count; each produces 13 samples')
    result.add_argument('--seed', type=int, default=20260912)
    result.add_argument('--run-id', default='generation', help='Run name; repeat it with --resume to continue a run')
    result.add_argument('--output', type=Path, default=Path('outputs'), help='Parent of one_object, two_object and three_object')
    result.add_argument('--gpus', default='0')
    result.add_argument('--physics-workers', type=int, default=4)
    result.add_argument('--render-workers', type=int, default=4)
    result.add_argument('--resume', action='store_true')
    result.add_argument('--setup', action='store_true', help='Create the Python environment and download Blender and the assets')
    result.add_argument('--setup-only', action='store_true', help='Install the resources without generating')
    result.add_argument('--plan-only', action='store_true', help='Print the plan without installing or generating')
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if min(args.count, args.physics_workers, args.render_workers) < 1:
        raise ValueError('Counts and workers must be positive')
    from tools.core.paths import safe_scene_id
    safe_scene_id(args.run_id)
    if not args.gpus or any(not value.strip().isdigit() for value in args.gpus.split(',')):
        raise ValueError('--gpus must contain comma-separated GPU numbers')
    objects = list(NAMES) if args.objects == 'all' else [int(args.objects)]
    if not args.setup_only and ((1 in objects and args.count < 24) or (2 in objects and args.count < 10) or (3 in objects and args.count < 9)):
        raise ValueError('Use at least 24 bases for one object, 10 for two and 9 for three')
    if not args.setup_only:
        from tools.cli.dataset_generation import generation_layout
        for count in objects:
            generation_layout(ROOT, args.run_id+'_'+NAMES[count], args.output/NAMES[count], object_count=count)
    if args.plan_only:
        print(json.dumps({'objects': objects, 'bases_per_object_count': args.count,
            'samples_per_object_count': args.count*13, 'seed': args.seed,
            'outputs': [str(args.output/NAMES[n]) for n in objects],
            'setup': args.setup or args.setup_only, 'resume': args.resume}, indent=2))
        return
    os.environ['PATH'] = str(ROOT/'.venv/bin')+os.pathsep+os.environ.get('PATH', '')
    if args.setup or args.setup_only:
        from tools.assets.prepare_runtime import setup_environment, prepare_assets
        executable = setup_environment(ROOT)
        if Path(sys.executable).absolute() != executable.absolute():
            os.execv(str(executable), [str(executable), str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)])
        prepare_assets(ROOT)
        if args.setup_only:
            return
    for count in objects:
        name = NAMES[count]
        work_id = args.run_id+'_'+name
        command = [sys.executable, '-m', 'tools.cli.generate_'+name+'_dataset', '--work-id', work_id,
            '--release-root', str(args.output/name), '--physics-workers', str(args.physics_workers),
            '--render-workers', str(args.render_workers), '--gpus', args.gpus, '--count', str(args.count), '--seed', str(args.seed)]
        if args.resume:
            command += ['--resume']
        print('+ '+ ' '.join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
