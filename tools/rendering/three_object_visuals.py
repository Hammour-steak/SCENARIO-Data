"""Inspection frames and fixed lighting of three-object scenes."""
import math



def event_inspection_frames(evidence: dict, time: dict) -> list[int]:
    count=int(time['frame_count']);fps=float(time['output_fps'])
    hz=float(evidence['simulation_hz'])
    frames={1,(count+1)//2,count}
    # Inspect the frames around the first contact of each pair.
    seen=set()
    for event in evidence['events']:
        pair=tuple(event['object_ids'])
        if pair in seen:continue
        seen.add(pair)
        time_s=event['start_substep']/hz
        before=math.floor(time_s*fps)+1
        after=math.ceil(time_s*fps)+1
        frames.update(max(1,min(count,f)) for f in (before-1,before,after,after+1))
    return sorted(frames)


def frozen_lighting_report(render: dict) -> dict:
    exposure=float(render['color_management']['exposure'])
    return {'result_exposure_ev':exposure,'world_strength_scale':1.0,'fill_light_scale':1.0}
