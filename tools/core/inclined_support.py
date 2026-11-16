"""Resolve the declared shallow Y-ramp's actual collision top plane."""
from __future__ import annotations
import numpy as np
from tools.core.rigid_geometry import quaternion_wxyz_from_euler_degrees, quaternion_matrix_wxyz


def inclined_frame(support: dict) -> dict:
    if support.get('support_shape')!='inclined_ramp':raise ValueError('inclined scope requires a ramp')
    primary=[c for c in support['colliders'] if c.get('role')=='primary_support' and c.get('collision_enabled',True)]
    if len(primary)!=1 or primary[0]['primitive']!='box':raise ValueError('inclined scope requires one analytic primary box')
    box=primary[0];angles=np.asarray(box['rotation_euler_degrees'],dtype=float)
    size=np.asarray(box['size_m'],dtype=float);origin=np.asarray(box['position_m'],dtype=float)
    if not 8<=angles[0]<=12 or not np.allclose(angles[1:],0,rtol=0,atol=1e-9) or not np.allclose(origin[:2],0,rtol=0,atol=1e-9):
        raise ValueError('inclined scope requires a centered shallow Y ramp')
    rotation=np.asarray(quaternion_matrix_wxyz(quaternion_wxyz_from_euler_degrees(angles)))
    normal=rotation[:,2];top=origin+normal*size[2]/2;offset=float(normal@top)
    return {'normal':normal,'rotation':rotation,'origin':origin,'size':size,'plane_offset':offset}


def supported_sphere_state(frame: dict, xy, radius: float):
    normal=frame['normal'];x,y=xy
    center=np.array([x,y,(frame['plane_offset']+radius-normal[0]*x-normal[1]*y)/normal[2]])
    return center,center-radius*normal


def validate_sphere_on_ramp(frame: dict, position, radius: float, margin_factor: float):
    position=np.asarray(position,dtype=float);normal=frame['normal']
    contact=position-radius*normal;local=frame['rotation'].T@(contact-frame['origin'])
    if np.any(np.abs(local[:2])+margin_factor*radius>frame['size'][:2]/2):
        raise ValueError('three-object initial contact exceeds finite ramp surface')
