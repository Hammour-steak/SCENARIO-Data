"""Initial arrangement of three marbles on the track."""
import numpy as np

SCHEMA='scenario_marble_run_three_object_scene'
IDS=('object_a','object_b','object_c');ROLES=('P','Q','R')

def initial_states(radius,limits,parameters):
    origin=np.asarray(limits['reference_position_m']);direction=np.asarray(limits['longitudinal_direction'])
    direction=direction/np.linalg.norm(direction)
    p=parameters;distances=[p['P_shift_m'],p['P_shift_m']+2*radius+p['PQ_gap_m'],p['P_shift_m']+4*radius+p['PQ_gap_m']+p['QR_gap_m']]
    if max(distances)>limits['maximum_initial_longitudinal_offset_m']:raise ValueError('marble layout exceeds initial channel domain')
    states={role:{'position_m':(origin+d*direction).tolist(),'orientation_quaternion_wxyz':[1.,0.,0.,0.],
        'linear_velocity_m_s':(p['P_speed_m_s']*direction if role=='P' else np.zeros(3)).tolist(),'angular_velocity_rad_s':[0.,0.,0.]}
        for role,d in zip(ROLES,distances)}
    points=np.asarray([states[r]['position_m'] for r in ROLES])
    if min(np.linalg.norm(points[i]-points[j])-2*radius for i in range(3) for j in range(i))<limits['minimum_initial_surface_gap_m']:
        raise ValueError('marble initial balls overlap or lack separation')
    return states
