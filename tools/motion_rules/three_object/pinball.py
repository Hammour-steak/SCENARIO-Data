"""Initial layout of three balls on the pinball board."""
import numpy as np

SCHEMA='scenario_passive_pinball_three_object_scene'
IDS=('object_a','object_b','object_c')
ROLES=('P','Q','R')


def initial_states(radius,fixture_source,frame,limits,parameters):
    top=np.asarray(fixture_source['top_center_m']);right=np.asarray(frame['right']);down=np.asarray(frame['down']);normal=np.asarray(frame['normal'])
    side=parameters['side'];qx=parameters['Q_x_abs_m']
    xs=[side*(qx+2*radius+parameters['gap_m']),side*qx,-side*limits['R_x_abs_m']]
    velocities=[-side*parameters['speed_m_s']*right,np.zeros(3),limits['R_initial_down_speed_m_s']*down]
    height=fixture_source['board_thickness_m']/2+radius+limits['normal_surface_gap_m']
    states={}
    for role,x,velocity in zip(ROLES,xs,velocities):
        if abs(x)+radius+limits['edge_margin_m']>fixture_source['board_width_m']/2:
            raise ValueError('pinball initial state exceeds board width')
        states[role]={'position_m':(top+x*right+limits['initial_down_m']*down+height*normal).tolist(),
            'orientation_quaternion_wxyz':[1.,0.,0.,0.],'linear_velocity_m_s':velocity.tolist(),'angular_velocity_rad_s':[0.,0.,0.]}
    positions=np.asarray([states[r]['position_m'] for r in ROLES])
    if min(np.linalg.norm(positions[i]-positions[j])-2*radius for i in range(3) for j in range(i))<limits['minimum_initial_surface_gap_m']:
        raise ValueError('pinball initial balls overlap or lack separation')
    return states
