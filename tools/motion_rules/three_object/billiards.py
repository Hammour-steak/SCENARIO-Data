"""Initial layout of three billiard balls."""
from __future__ import annotations
import copy

SCHEMA = 'scenario_billiards_three_object_scene'
IDS = ('object_a', 'object_b', 'object_c')
ROLES = ('P', 'Q', 'R')


def initial_states(radius: float, bed: dict, limits: dict, parameters: dict) -> dict:
    heading = parameters['heading']
    center = bed['center_xy_m']; size = bed['size_xy_m']; z = float(bed['z_m'])
    xq = limits['Q_reference_x_m']
    xs = {'P': xq - 2 * radius - parameters['PQ_surface_gap_m'], 'Q': xq,
          'R': xq + 2 * radius + parameters['QR_surface_gap_m']}
    states = {}
    for role in ROLES:
        position = [center[0] + heading * xs[role], center[1] + parameters['lane_y_m'], z + radius]
        if any(abs(position[i] - center[i]) + radius + limits['support_edge_margin_m'] > size[i] / 2 for i in range(2)):
            raise ValueError('three-sphere initial layout exceeds billiards bed')
        states[role] = {'position_m': position, 'orientation_quaternion_wxyz': [1., 0., 0., 0.],
                        'linear_velocity_m_s': [heading * parameters['speed_m_s'] if role == 'P' else 0., 0., 0.],
                        'angular_velocity_rad_s': copy.deepcopy(limits['angular_velocity_rad_s'])}
    return states
