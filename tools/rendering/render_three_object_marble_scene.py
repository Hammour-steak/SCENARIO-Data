#!/usr/bin/env python3
"""Render a three-marble scene with the shared sphere renderer."""
from pathlib import Path
import sys
CODE_ROOT=Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:sys.path.insert(0,str(CODE_ROOT))
from tools.rendering import specialized_sphere_rendering as shared
from tools.rendering.blender_scene import parse_scene_render_args


def render(metadata_path,video_path_override=None,frame_dir_override=None):
    return shared.render_specialized(metadata_path,video_path_override,frame_dir_override,
        object_count=3,schema_map={'scenario_marble_run_three_object_scene':'marble_run'})


if __name__=='__main__':
    args=parse_scene_render_args(__doc__)
    render(args.metadata,args.video_path,args.inspection_frame_dir)
