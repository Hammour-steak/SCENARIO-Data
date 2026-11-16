#!/usr/bin/env python3
"""Render a three-ball billiards scene with the table's ball materials."""
from pathlib import Path
import sys
CODE_ROOT=Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:sys.path.insert(0,str(CODE_ROOT))
from tools.rendering import specialized_sphere_rendering as shared
from tools.rendering.blender_scene import parse_scene_render_args

def render(metadata_path, video_path_override=None, frame_dir_override=None):
    return shared.render_specialized(metadata_path, video_path_override, frame_dir_override,
        object_count=3, schema_map={'scenario_billiards_three_object_scene':'billiards'})

if __name__=='__main__':
    args=parse_scene_render_args(__doc__)
    render(args.metadata,args.video_path,args.inspection_frame_dir)
